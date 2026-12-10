# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A module for building Newton models."""

from __future__ import annotations

import copy
import ctypes
import functools
import gc
import hashlib
import logging
import math
import operator
import warnings
import weakref
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from os import PathLike
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import warp as wp

from ... import config
from ..core._warnings import _external_warning_stacklevel
from ..core.host_transform import (
    join_warp_values,
    pack_transforms,
    pack_warp_values,
    quat_multiply_rows,
    quat_rotate_rows,
    store_transform_rows,
    transform_inverse,
    transform_inverse_rows,
    transform_multiply,
    transform_multiply_rows,
    warp_array_from_values,
)
from ..core.types import (
    MAXVAL,
    Axis,
    AxisType,
    Devicelike,
    Mat22,
    Mat33,
    Quat,
    Transform,
    Vec2,
    Vec3,
    Vec4,
    Vec6,
    axis_to_vec3,
    flag_to_int,
)
from ..exceptions import NewtonDeprecationWarning, NewtonWarning
from ..geometry import (
    Gaussian,
    GeoType,
    Mesh,
    ParticleFlags,
    ShapeFlags,
    _convex_cache,
    compute_inertia_shape,
    compute_shape_radius,
    transform_inertia,
)
from ..geometry.deformable_visual import DeformableVisualMesh, _DeformableVisualSkinBatches
from ..geometry.flags import MeshProperties
from ..geometry.inertia import (
    _INERTIA_ABS_ADJUSTMENT,
    _INERTIA_ABS_FLOOR,
    _INERTIA_REL_TOL,
    _inverse_inertia,
    _validate_hollow_thickness,
    compute_body_inverses_kernel,
    validate_and_correct_inertia_kernel,
    verify_and_correct_inertia,
)
from ..geometry.materials import MaterialPairProperties, material_pair_key
from ..geometry.rest_shape import _dihedral_angles, _tet_rest_geometry, _triangle_rest_geometry
from ..geometry.sdf_utils import _resolve_paired_samples_flag
from ..geometry.support_function import _CONVEX_HULL_VALID
from ..geometry.types import Heightfield, _ConvexSupportData, _normalize_texture_input
from ..geometry.utils import RemeshingMethod, compute_inertia_obb, remesh_convex_hull, remesh_mesh
from ..math import quat_between_vectors_robust
from ..usd.schema_resolver import SchemaResolver
from ..utils import compute_world_offsets, tree_joint_mask
from ..utils.deprecation import deprecate_nonkeyword_arguments, warn_deprecation
from ..utils.mesh import MeshAdjacency, split_mesh_components
from .body_variants import (
    _BodyVariants,
    _plan_variant_rows,
    _snapshot_variants,
    _validate_variant_builder,
    _VariantShape,
    _VariantShapeRows,
)
from .camera import CAMERA_DEFAULT_VERTICAL_APERTURE, CameraLensType
from .enums import (
    BodyFlags,
    JointTargetMode,
    JointType,
    ShapeFrictionMode,
)
from .graph_coloring import (
    ColoringAlgorithm,
    color_graph,
    color_rigid_bodies,
    combine_independent_coloring_plan,
    construct_particle_graph,
)
from .joint_mimic import _SUPPORTED_JOINT_TYPES
from .light import LightType
from .model import Model, _pack_shape_pair_codes
from .rod import Rod
from .shape_contact_pairs import _ShapeContactPairs
from .tendon import TendonGuide, TendonGuideFlags, TendonGuideType

if TYPE_CHECKING:
    from pxr import Usd

    from ..actuators.clamping.base import ClampingBase
    from ..actuators.command_interfaces.base import CommandInterfaceBase
    from ..actuators.controls.base import ActuatorControlBase
    from ..actuators.motor_dc import MotorDC
    from ..actuators.power_supplies.base import PowerSupplyBase
    from ..actuators.sensors.base import ActuatorSensorBase
    from ..actuators.transmissions.base import TransmissionBase
    from ..geometry.types import TetMesh

    UsdStage = Usd.Stage
else:
    UsdStage = Any

logger = logging.getLogger(__name__)


class _BodyFrameOriginUnset:
    """Mark an omitted deprecated ``add_rod`` body-frame origin."""

    def __repr__(self) -> str:
        return "_DEPRECATED_BODY_FRAME_ORIGIN_UNSET"


_DEPRECATED_BODY_FRAME_ORIGIN_UNSET: Any = _BodyFrameOriginUnset()


def _convex_hull_interior_point(vertices: np.ndarray, indices: np.ndarray | None) -> np.ndarray:
    """Return the volume centroid of a convex hull mesh [m], in its unscaled local frame.

    The faces are fanned into tetrahedra from the vertex mean, which is interior, so
    the result lies inside the hull and does not depend on how densely each region
    is tessellated. Degenerate hulls fall back to the vertex mean.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    mean = vertices.mean(axis=0)
    if indices is None or len(indices) < 3:
        return mean
    tris = vertices[np.asarray(indices, dtype=np.int64).reshape(-1, 3)] - mean
    volumes = np.abs(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])))
    total = volumes.sum()
    if not np.isfinite(total) or total <= 0.0:
        return mean
    return mean + (volumes[:, None] * tris.sum(axis=1)).sum(axis=0) / (4.0 * total)


def _as_vec3(value: Vec3) -> wp.vec3:
    """Return ``value`` as a ``wp.vec3``, skipping the conversion if it already is one."""
    return value if isinstance(value, wp.vec3) else wp.vec3(*value)


def _as_quat(value: Quat) -> wp.quat:
    """Return ``value`` as a ``wp.quat``, skipping the conversion if it already is one."""
    return value if isinstance(value, wp.quat) else wp.quat(*value)


def _group_rows(*columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group the rows that hold equal values in every column.

    Args:
        *columns: One-dimensional arrays of equal length, one entry per row.

    Returns:
        The index of the first row of each group, shape [group_count], and the
        group of each row, shape [row_count].
    """
    order = np.lexsort(columns)
    starts_group = np.zeros(len(order), dtype=bool)
    starts_group[:1] = True
    for column in columns:
        sorted_column = column[order]
        starts_group[1:] |= sorted_column[1:] != sorted_column[:-1]
    groups = np.empty(len(order), dtype=np.intp)
    groups[order] = np.cumsum(starts_group) - 1
    return order[starts_group], groups


def _validate_opacity(value: Any, value_name: str) -> float:
    """Return a finite display opacity in [0, 1]."""
    opacity = float(value)
    if not np.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
        raise ValueError(f"{value_name} must be a finite value in [0, 1], got {opacity!r}.")
    return opacity


def _validate_color(value: Any, value_name: str) -> tuple[float, float, float]:
    """Return a finite RGB display color with components in [0, 1]."""
    color = np.asarray(value, dtype=np.float32)
    if color.shape != (3,):
        raise ValueError(f"{value_name} must contain exactly 3 values, got shape {color.shape}.")
    if np.any(~np.isfinite(color)) or np.any(color < 0.0) or np.any(color > 1.0):
        raise ValueError(f"{value_name} must contain finite values in [0, 1], got {color.tolist()!r}.")
    return (float(color[0]), float(color[1]), float(color[2]))


def _broadcast_triangle_colors(value: Any, triangle_count: int, default_color: Vec3) -> np.ndarray:
    """Return one validated RGB display color per triangle."""
    colors = np.asarray(default_color if value is None else value, dtype=np.float32)
    if colors.shape == (3,):
        colors = np.broadcast_to(colors, (triangle_count, 3))
    elif colors.shape != (triangle_count, 3):
        raise ValueError(
            f"Triangle color arrays must contain one RGB value or exactly {triangle_count} RGB values, "
            f"got shape {colors.shape}."
        )
    invalid_color = (~np.isfinite(colors)) | (colors < 0.0) | (colors > 1.0)
    if np.any(invalid_color):
        invalid_row = colors[np.flatnonzero(np.any(invalid_color, axis=1))[0]]
        raise ValueError(f"Triangle color must contain finite values in [0, 1], got {invalid_row.tolist()!r}.")
    return colors


def _broadcast_triangle_opacities(value: Any, triangle_count: int) -> np.ndarray:
    """Return one validated display opacity per triangle."""
    opacities = np.asarray(1.0 if value is None else value, dtype=np.float32).reshape(-1)
    if opacities.size == 1:
        opacities = np.full(triangle_count, float(opacities[0]), dtype=np.float32)
    elif opacities.size != triangle_count:
        raise ValueError(
            f"Triangle opacity arrays must contain one value or exactly {triangle_count} values, got {opacities.size}."
        )
    invalid_opacity = (~np.isfinite(opacities)) | (opacities < 0.0) | (opacities > 1.0)
    if np.any(invalid_opacity):
        invalid_value = float(opacities[np.flatnonzero(invalid_opacity)[0]])
        raise ValueError(f"Triangle opacity must contain finite values in [0, 1], got {invalid_value!r}.")
    return opacities


_ACTUATOR_DELAY_STEPS_DEPRECATION_MSG = (
    "ModelBuilder.add_actuator(delay_steps=...) is deprecated in Newton 1.9; "
    "use command_interface=(CommandInterfaceDelay, {'delay_steps': ...}) instead."
)
_ACTUATOR_DRIVE_CLASS_DEPRECATION_MSG = (
    "ModelBuilder.add_actuator(drive_class=...) is deprecated in Newton 1.9; use control_class=... instead."
)
_ACTUATOR_ENTRY_DELAY_ARGS_UNSET = object()
_ACTUATOR_ENTRY_DELAY_ARGS_DEPRECATION_MSG = (
    "ModelBuilder.ActuatorEntry.delay_args is deprecated in Newton 1.9; "
    "use ModelBuilder.add_actuator(command_interface=(CommandInterfaceDelay, {'delay_steps': ...})) instead."
)
_ACTUATOR_ENTRY_DEPRECATION_MSG = (
    "ModelBuilder.ActuatorEntry is deprecated in Newton 1.9; it is internal bookkeeping of the builder. "
    "Add actuators with ModelBuilder.add_actuator() and read them from Model.actuators instead."
)
_ACTUATOR_ENTRIES_DEPRECATION_MSG = (
    "ModelBuilder.actuator_entries is deprecated in Newton 1.9; it is internal bookkeeping of the builder. "
    "Add actuators with ModelBuilder.add_actuator() and read them from Model.actuators instead."
)


def _joint_tuple(index: Any) -> tuple[int, ...]:
    """Return an actuator's joint indices as a tuple: one index, or one per driven joint."""
    if isinstance(index, (int, np.integer)):
        return (int(index),)
    return (int(index),) if np.ndim(index) == 0 else tuple(int(i) for i in index)


def _entry_index(indices: tuple[int, ...]) -> int | tuple[int, ...]:
    """Return an actuator's joint indices as stored in an ActuatorEntry: an int for a single joint."""
    return indices[0] if len(indices) == 1 else indices


def _all_int(values: list[Any]) -> bool:
    """Return whether every entry is a Python int, i.e. each actuator drives one joint."""
    return set(map(type, values)) <= {int}


def _offset_entry_indices(values: list[Any], offset: int) -> list[int | tuple[int, ...]]:
    """Return the joint indices of an ActuatorEntry shifted by *offset*."""
    if _all_int(values):
        return [value + offset for value in values]
    return [_entry_index(tuple(i + offset for i in _joint_tuple(value))) for value in values]


def _check_actuator_index_range(
    name: str, values: list[Any], count: int, kind: str, actuator_indices: list[int]
) -> None:
    """Raise ValueError when an index of an ActuatorEntry lies outside ``[0, count)``."""
    if not values:
        return
    flat = values if _all_int(values) else [i for value in values for i in _joint_tuple(value)]
    if min(flat) >= 0 and max(flat) < count:
        return
    for k, row in enumerate(values):
        for value in _joint_tuple(row):
            if not 0 <= value < count:
                actuator = actuator_indices[k] if k < len(actuator_indices) else k
                raise ValueError(f"Actuator {actuator}: {name} {value} is out of range, the model has {count} {kind}")


_ADD_MUSCLE_DEPRECATION_MSG = (
    "ModelBuilder.add_muscle() is deprecated in Newton 1.9 and will be removed in a future release. "
    "Legacy muscles ignore their parameters and are only evaluated by SolverSemiImplicit. "
    "Use SolverMuJoCo muscle actuators instead: import MJCF <muscle> actuators, or build "
    "them with newton.solvers.mujoco.add_tendon_spatial() and "
    'add_actuator_general(..., dyntype="muscle", gaintype="muscle", biastype="muscle") '
    "with explicit muscle dynprm, gainprm, and biasprm values."
)
_REPLICATE_WORLD_COUNT_DEPRECATION_MSG = (
    "ModelBuilder.replicate(world_count=...) is deprecated in Newton 1.8; use copy_count=... instead."
)

# Plain constructors, not wp.transform_identity()/wp.quat_identity(): builtins
# dispatch through overload resolution and would initialize the Warp runtime at import.
_IDENTITY_TRANSFORM = np.asarray(wp.transformf((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), dtype=np.float32)
_IDENTITY_ROTATION = np.asarray(wp.quatf(0.0, 0.0, 0.0, 1.0), dtype=np.float32)


_MERGE_VALIDATION_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
"""Memoizes :meth:`ModelBuilder._validate_builder_merge` as ``dest -> {source: schema epochs}``.

Kept out of the builders themselves: this is a memoization table, not model state, and it must
not show up in builder-state comparisons or survive past either builder's lifetime.
"""


def _deduplicate_convex_collision_mesh(source: Mesh) -> Mesh:
    """Build a collision-only mesh containing each exact vertex position once."""
    vertices = source.vertices
    _, first_indices, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    if len(first_indices) == len(vertices):
        return source

    # Retain first-occurrence order so support-map tie breaking stays unchanged.
    first_order = np.argsort(first_indices)
    unique_remap = np.empty(len(first_indices), dtype=np.int32)
    unique_remap[first_order] = np.arange(len(first_indices), dtype=np.int32)
    vertex_remap = unique_remap[inverse]
    collision_mesh = Mesh(
        vertices=vertices[first_indices[first_order]],
        indices=vertex_remap[source.indices],
        compute_inertia=False,
        is_solid=source.is_solid,
        maxhullvert=source.maxhullvert,
        sdf=source.sdf,
    )
    collision_mesh.mass = source.mass
    collision_mesh.com = source.com
    collision_mesh.inertia = source.inertia
    collision_mesh.has_inertia = source.has_inertia

    if source._collision_edges is not None:
        collision_edges = vertex_remap[source._collision_edges]
        collision_edges = collision_edges[collision_edges[:, 0] != collision_edges[:, 1]]
        if len(collision_edges) > 0:
            _, first_edges = np.unique(collision_edges, axis=0, return_index=True)
            collision_edges = collision_edges[np.sort(first_edges)]
        collision_mesh._collision_edges = collision_edges

    return collision_mesh


_CONVEX_SUPPORT_MIN_VERTICES = 256
_CONVEX_SUPPORT_LUT_RESOLUTION = 32


def _convex_hull_adjacency(source: Mesh, *, certify: bool = True) -> tuple[list[set[int]], np.ndarray] | None:
    """Validate hull adjacency, using strict geometry checks for depth certification.

    Returns the vertex adjacency and one ``(a, b, c1, c2)`` row per hull edge.
    ``c1`` and ``c2`` complete the edge's two faces such that
    ``cross(b - a, c1 - a)`` and ``cross(c2 - a, b - a)`` point outward.
    """
    vertices = np.asarray(source.vertices, dtype=np.float32).reshape(-1, 3)
    vertex_count = len(vertices)
    if vertex_count < 4:
        return None

    triangles = np.asarray(source.indices, dtype=np.int32).reshape(-1, 3)
    geometry_scale = max(float(np.max(np.ptp(vertices, axis=0))), 1.0e-6)
    vertices64 = vertices.astype(np.float64)
    if certify and np.linalg.matrix_rank(vertices64 - vertices64.mean(axis=0), tol=geometry_scale * 1.0e-10) < 3:
        return None
    triangle_points = vertices64[triangles]
    face_normals = np.cross(
        triangle_points[:, 1] - triangle_points[:, 0], triangle_points[:, 2] - triangle_points[:, 0]
    )
    normal_lengths = np.linalg.norm(face_normals, axis=1)
    nondegenerate = normal_lengths > geometry_scale * geometry_scale * 1.0e-12
    face_normals = face_normals[nondegenerate]
    if len(face_normals) == 0:
        return None
    face_normals /= normal_lengths[nondegenerate, None]
    face_offsets = np.einsum("ij,ij->i", face_normals, triangle_points[nondegenerate, 0])

    # The input indices are not automatically rebuilt as a convex hull. Only
    # use their edges when every non-degenerate triangle lies on a supporting
    # plane of the point set; otherwise a local edge maximum need not be the
    # global support point and the exhaustive path must remain active.
    # Certification must also survive per-instance scale. Allow only float64
    # construction error, not the looser tolerance of a support-map edge walk.
    plane_tolerance = geometry_scale * (1.0e-12 if certify else 2.0e-6)
    for start in range(0, len(face_normals), 64):
        stop = min(start + 64, len(face_normals))
        projections = face_normals[start:stop] @ vertices64.T
        offsets = face_offsets[start:stop]
        supported_positive = np.max(projections, axis=1) <= offsets + plane_tolerance
        supported_negative = np.min(projections, axis=1) >= offsets - plane_tolerance
        if not np.all(supported_positive | supported_negative):
            return None

    # A connected subset of supporting faces is not necessarily a complete
    # hull. Walking its edges can stop at a local maximum because an omitted
    # face also omits the edge needed to reach the global support vertex.
    # Validate a closed two-manifold after welding numerically split seams.
    coordinate_scale = geometry_scale if certify else max(float(np.max(np.abs(vertices))), 1.0)
    weld_groups: dict[tuple[float, float, float], list[int]] = {}
    welded_vertex = np.empty(vertex_count, dtype=np.int32)
    for vertex, position in enumerate(vertices):
        normalized = (position - vertices64[0]) / coordinate_scale if certify else position / coordinate_scale
        key = tuple(np.round(normalized, decimals=12 if certify else 6))
        group = weld_groups.setdefault(key, [])
        if group:
            welded_vertex[vertex] = group[0]
        else:
            welded_vertex[vertex] = vertex
        group.append(vertex)

    edge_incidence: Counter[tuple[int, int]] = Counter()
    edge_faces: dict[tuple[int, int], list[int]] = {}
    faces = set()
    # Face windings vary; orient each face away from the interior vertex mean.
    center = vertices64.mean(axis=0)
    for triangle in triangles[nondegenerate]:
        welded = tuple(int(welded_vertex[int(vertex)]) for vertex in triangle)
        if len(set(welded)) < 3:
            continue
        face = tuple(sorted(welded))
        if certify and face in faces:
            return None
        faces.add(face)
        a, b, c = (int(vertex) for vertex in triangle)
        if np.dot(np.cross(vertices64[b] - vertices64[a], vertices64[c] - vertices64[a]), vertices64[a] - center) < 0.0:
            b, c = c, b
        for first, second, third in ((a, b, c), (b, c, a), (c, a, b)):
            key = (int(welded_vertex[first]), int(welded_vertex[second]))
            edge = (min(key), max(key))
            edge_incidence[edge] += 1
            record = edge_faces.setdefault(edge, [first, second, third, -1])
            if record[2] != third:
                record[3] = third
    if not edge_incidence or any(count != 2 for count in edge_incidence.values()):
        if not certify and vertex_count >= _CONVEX_SUPPORT_MIN_VERTICES:
            logger.warning(
                "Convex support acceleration requires complete closed hull topology; "
                "falling back to exhaustive support mapping."
            )
        return None

    adjacent = [set() for _ in range(vertex_count)]
    for triangle in triangles[nondegenerate]:
        a, b, c = (int(value) for value in triangle)
        if a != b:
            adjacent[a].add(b)
            adjacent[b].add(a)
        if a != c:
            adjacent[a].add(c)
            adjacent[c].add(a)
        if b != c:
            adjacent[b].add(c)
            adjacent[c].add(b)

    # Procedural and imported meshes can have numerically split seam vertices.
    # Share their neighborhoods without changing the mesh points or support values.
    for group in weld_groups.values():
        if len(group) <= 1:
            continue
        merged = set(group)
        for vertex in group:
            merged.update(adjacent[vertex])
        for vertex in group:
            adjacent[vertex].update(merged)
            adjacent[vertex].discard(vertex)

    surface = {vertex for vertex, neighbors in enumerate(adjacent) if neighbors}
    if not surface:
        return None
    first = min(surface)
    visited = {first}
    stack = [first]
    while stack:
        vertex = stack.pop()
        for neighbor in adjacent[vertex]:
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)
    if visited != surface:
        return None
    return adjacent, np.asarray(list(edge_faces.values()), dtype=np.int32).reshape(-1, 4)


def _build_convex_support_acceleration(
    source: Mesh, *, adjacency: list[set[int]] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build a directional seed table and welded vertex adjacency for a convex collision mesh."""
    vertices = np.asarray(source.vertices, dtype=np.float32).reshape(-1, 3)
    vertex_count = len(vertices)
    if vertex_count < _CONVEX_SUPPORT_MIN_VERTICES:
        return None
    adjacent = adjacency
    if adjacent is None:
        topology = _convex_hull_adjacency(source, certify=False)
        adjacent = topology[0] if topology is not None else None
    if adjacent is None or any(not neighbors for neighbors in adjacent):
        return None

    resolution = _CONVEX_SUPPORT_LUT_RESOLUTION
    coordinates = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    xx, yy = np.meshgrid(coordinates, coordinates, indexing="xy")
    zz = 1.0 - np.abs(xx) - np.abs(yy)
    folded = zz < 0.0
    old_x = xx.copy()
    old_y = yy.copy()
    xx[folded] = (1.0 - np.abs(old_y[folded])) * np.where(old_x[folded] >= 0.0, 1.0, -1.0)
    yy[folded] = (1.0 - np.abs(old_x[folded])) * np.where(old_y[folded] >= 0.0, 1.0, -1.0)
    directions = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    directions /= np.linalg.norm(directions, axis=1)[:, None]

    lut = np.empty(resolution * resolution, dtype=np.int32)
    for start in range(0, len(directions), 64):
        stop = min(start + 64, len(directions))
        lut[start:stop] = np.argmax(directions[start:stop] @ vertices.T, axis=1)

    offsets = np.zeros(vertex_count + 1, dtype=np.int32)
    neighbors = []
    for vertex, values in enumerate(adjacent):
        neighbors.extend(sorted(values))
        offsets[vertex + 1] = len(neighbors)
    return lut, offsets, np.asarray(neighbors, dtype=np.int32)


def _build_convex_support_data(source: Mesh) -> _ConvexSupportData | None:
    """Pack hull certificates and acceleration tables using mesh-local offsets."""
    topology = _convex_hull_adjacency(source)
    adjacent = None
    flags = 0
    if topology is not None:
        adjacent, edges = topology
        flags = _CONVEX_HULL_VALID
        # Verified hulls lead the neighbor block with their edge count and faces.
        edge_block = np.empty(1 + edges.size, dtype=np.int32)
        edge_block[0] = len(edges)
        edge_block[1:] = edges.ravel()

    acceleration = _build_convex_support_acceleration(source, adjacency=adjacent)
    if acceleration is None:
        if topology is None:
            return None
        empty = np.empty(0, dtype=np.int32)
        return _ConvexSupportData(flags, empty, empty, edge_block)

    lut, offsets, neighbors = acceleration
    if topology is not None:
        offsets += len(edge_block)
        neighbors = np.concatenate((edge_block, neighbors))
    return _ConvexSupportData(flags | _CONVEX_SUPPORT_LUT_RESOLUTION, lut, offsets, neighbors)


def _build_joint_ancestor(
    joint_parent: Sequence[int], joint_child: Sequence[int], joint_articulation: Sequence[int]
) -> np.ndarray:
    joint_parents = np.asarray(joint_parent, dtype=np.int32)
    joint_children = np.asarray(joint_child, dtype=np.int32)
    joint_articulations = np.asarray(joint_articulation, dtype=np.int32)
    joint_indices = np.arange(len(joint_parents), dtype=np.int32)
    max_child = int(np.max(joint_children, initial=-1))

    body_joint = np.full(max_child + 1, -1, dtype=np.int32)
    valid_child = joint_children >= 0
    body_joint[joint_children[valid_child]] = joint_indices[valid_child]
    # Prefer articulation tree joints over loop closures, regardless of creation order.
    tree_joint = valid_child & (joint_articulations >= 0)
    body_joint[joint_children[tree_joint]] = joint_indices[tree_joint]

    parent_joint = np.full(len(joint_parents), -1, dtype=np.int32)
    has_parent = (joint_parents >= 0) & (joint_parents <= max_child)
    parent_joint[has_parent] = body_joint[joint_parents[has_parent]]

    # Articulated ancestry must stay within its own tree and stop at external roots.
    # Include articulation IDs because a body may be a child in multiple articulations.
    articulated = joint_articulations >= 0
    parent_joint[articulated] = -1
    tree_indices = joint_indices[tree_joint]
    if len(tree_indices):
        body_stride = max_child + 1
        child_keys = joint_articulations[tree_indices].astype(np.int64) * body_stride + joint_children[tree_indices]
        order = np.argsort(child_keys, kind="stable")
        sorted_keys = child_keys[order]
        candidates = joint_indices[articulated & has_parent]
        parent_keys = joint_articulations[candidates].astype(np.int64) * body_stride + joint_parents[candidates]
        positions = np.searchsorted(sorted_keys, parent_keys, side="right") - 1
        found = (positions >= 0) & (sorted_keys[np.maximum(positions, 0)] == parent_keys)
        parent_joint[candidates[found]] = tree_indices[order[positions[found]]]
    return parent_joint


def _build_fk_joint_order(
    joint_parent: Sequence[int],
    joint_child: Sequence[int],
    joint_articulation: Sequence[int],
    joint_ancestor: Sequence[int],
    articulation_start: Sequence[int],
    articulation_end: Sequence[int],
) -> np.ndarray | None:
    """Build a parent-first serial traversal, returning None for the identity order."""
    joint_articulations = np.asarray(joint_articulation, dtype=np.int32)
    joint_ancestors = np.asarray(joint_ancestor, dtype=np.int32)
    joint_indices = np.arange(len(joint_articulations), dtype=np.int32)
    unordered_articulations = np.unique(
        joint_articulations[(joint_articulations >= 0) & (joint_ancestors > joint_indices)]
    )
    if not len(unordered_articulations):
        return None

    from ..utils import topological_sort  # noqa: PLC0415

    fk_joint_order = joint_indices.copy()
    for art_idx in unordered_articulations:
        start, end = articulation_start[art_idx], articulation_end[art_idx]
        joints = [(int(joint_parent[i]), int(joint_child[i])) for i in range(start, end)]
        try:
            order = topological_sort(joints, custom_indices=range(start, end), use_dfs=False)
        except ValueError:
            # Preserve the legacy order for non-tree articulations.
            continue
        if len(order) == end - start:
            fk_joint_order[start:end] = order
    return None if np.array_equal(fk_joint_order, joint_indices) else fk_joint_order


def _build_fk_level_topology(
    articulation_count: int,
    joint_articulation: Sequence[int],
    joint_parent: Sequence[int],
    joint_child: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if articulation_count == 0:
        return None

    joint_articulations = np.asarray(joint_articulation, dtype=np.int32)
    joint_parents = np.asarray(joint_parent, dtype=np.int32)
    joint_children = np.asarray(joint_child, dtype=np.int32)
    articulation_joints = np.flatnonzero(joint_articulations >= 0).astype(np.int32)
    articulation_ids = joint_articulations[articulation_joints]
    if np.any(articulation_ids >= articulation_count):
        raise ValueError("Joint references an invalid articulation")

    articulation_children = joint_children[articulation_joints]
    max_child = int(np.max(articulation_children, initial=-1))
    body_joint = np.full(max_child + 1, -1, dtype=np.int32)
    body_joint[articulation_children] = articulation_joints
    if np.count_nonzero(body_joint >= 0) != len(articulation_children):
        return None

    parent_joint = np.full(len(joint_articulations), -1, dtype=np.int32)
    has_parent_body = (joint_parents[articulation_joints] >= 0) & (joint_parents[articulation_joints] <= max_child)
    parent_joint[articulation_joints[has_parent_body]] = body_joint[joint_parents[articulation_joints[has_parent_body]]]
    has_parent_joint = parent_joint[articulation_joints] >= 0
    parent_articulation = np.full(len(articulation_joints), -1, dtype=np.int32)
    parent_articulation[has_parent_joint] = joint_articulations[parent_joint[articulation_joints[has_parent_joint]]]
    parent_joint[articulation_joints[parent_articulation != articulation_ids]] = -1

    depth = np.full(len(joint_articulations), -1, dtype=np.int32)
    roots = articulation_joints[parent_joint[articulation_joints] < 0]
    depth[roots] = 0
    unresolved = articulation_joints[depth[articulation_joints] < 0]
    while len(unresolved):
        parents = parent_joint[unresolved]
        ready = depth[parents] >= 0
        if not np.any(ready):
            return None
        ready_joints = unresolved[ready]
        depth[ready_joints] = depth[parents[ready]] + 1
        unresolved = unresolved[~ready]

    joint_depths = depth[articulation_joints]
    depth_stride = int(np.max(joint_depths, initial=0)) + 1
    level_key = articulation_ids.astype(np.int64) * depth_stride + joint_depths
    order = np.argsort(level_key, kind="stable")
    level_joints = articulation_joints[order]
    sorted_articulations = articulation_ids[order]
    sorted_depths = joint_depths[order]

    new_level = np.ones(len(level_joints), dtype=bool)
    new_level[1:] = (sorted_articulations[1:] != sorted_articulations[:-1]) | (sorted_depths[1:] != sorted_depths[:-1])
    level_joint_start = np.append(np.flatnonzero(new_level), len(level_joints)).astype(np.int32)
    articulation_level_count = np.bincount(sorted_articulations[new_level], minlength=articulation_count)
    articulation_level_start = np.concatenate(([0], np.cumsum(articulation_level_count))).astype(np.int32)

    # Position of each scheduled joint's parent within the previous level.
    pos_in_level = np.arange(len(level_joints), dtype=np.int32) - np.repeat(
        level_joint_start[:-1], np.diff(level_joint_start)
    )
    joint_pos = np.full(len(joint_articulations), -1, dtype=np.int32)
    joint_pos[level_joints] = pos_in_level
    scheduled_parents = parent_joint[level_joints]
    level_parent_pos = np.where(scheduled_parents >= 0, joint_pos[np.maximum(scheduled_parents, 0)], -1).astype(
        np.int32
    )

    return articulation_level_start, level_joint_start, level_joints, level_parent_pos


@dataclass(frozen=True)
class _ShapeCollisionFilterBlock:
    """Compact replicated collision-filter block."""

    shape_start: int
    local_pairs: tuple[tuple[int, int], ...]
    world: int | None = None
    shape_count: int = 0


class _BuilderShapeCollisionFilterPairs:
    """Private compact storage for builder collision filters."""

    def __init__(self):
        self._entries: list[tuple[int, int] | _ShapeCollisionFilterBlock] = []
        self._pair_count = 0
        self._template_cache: tuple[tuple[int, int], ...] | None = None

    def __len__(self) -> int:
        return self._pair_count

    @property
    def explicit_pairs(self) -> tuple[tuple[int, int], ...]:
        """Pairs stored outside compact replicated blocks."""
        return tuple(entry for entry in self._entries if not isinstance(entry, _ShapeCollisionFilterBlock))

    @property
    def blocks(self) -> tuple[_ShapeCollisionFilterBlock, ...]:
        """All compact replicated blocks, regardless of world assignment."""
        return tuple(entry for entry in self._entries if isinstance(entry, _ShapeCollisionFilterBlock))

    def template_pairs(self) -> tuple[tuple[int, int], ...]:
        """Materialized filter template used when copying a source builder."""
        if self._template_cache is None:
            self._template_cache = tuple(self)
        return self._template_cache

    def __bool__(self) -> bool:
        return self._pair_count != 0

    def __iter__(self):
        for entry in self._entries:
            if isinstance(entry, _ShapeCollisionFilterBlock):
                yield from (
                    (entry.shape_start + shape_a, entry.shape_start + shape_b) for shape_a, shape_b in entry.local_pairs
                )
            else:
                yield entry

    def append(self, pair: tuple[int, int]) -> None:
        self._entries.append(pair)
        self._pair_count += 1
        self._template_cache = None

    def extend_offset(
        self,
        local_pairs: Iterable[tuple[int, int]],
        shape_offset: int,
        *,
        world: int | None = None,
        shape_count: int = 0,
    ) -> None:
        local_pairs = tuple(local_pairs)
        if not local_pairs:
            return

        # Replication repeatedly appends the same source-builder local filter
        # pairs with a different shape offset. Store that as one block instead
        # of expanding every pair immediately.
        self._entries.append(
            _ShapeCollisionFilterBlock(
                shape_start=shape_offset,
                local_pairs=local_pairs,
                world=world,
                shape_count=shape_count,
            )
        )
        self._pair_count += len(local_pairs)
        self._template_cache = None


def _resolve_joint_target_alias(value: float | None, legacy: float | None, name: str, old_name: str) -> float | None:
    """Resolve a deprecated joint target keyword without silently accepting conflicting values."""
    if legacy is not None:
        warnings.warn(f"{old_name} is deprecated; use {name} instead.", NewtonDeprecationWarning, stacklevel=3)
        if value is not None and value != legacy:
            raise ValueError(f"Conflicting {name} and deprecated {old_name} values")
        return legacy
    return value


class ModelBuilder:
    """A helper class for building simulation models at runtime.

    Use the ModelBuilder to construct a simulation scene. The ModelBuilder
    represents the scene using standard Python data structures like lists,
    which are convenient but unsuitable for efficient simulation.
    Call :meth:`finalize <ModelBuilder.finalize>` to construct a simulation-ready Model.

    Example
    -------

    .. testcode::

        import newton
        from newton.solvers import SolverXPBD

        builder = newton.ModelBuilder()

        # anchor point (zero mass)
        builder.add_particle((0, 1.0, 0.0), (0.0, 0.0, 0.0), 0.0)

        # build chain
        for i in range(1, 10):
            builder.add_particle((i, 1.0, 0.0), (0.0, 0.0, 0.0), 1.0)
            builder.add_spring(i - 1, i, 1.0e3, 0.0, 0)

        # create model
        model = builder.finalize()

        state_0, state_1 = model.state(), model.state()
        control = model.control()
        solver = SolverXPBD(model)
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()

        for i in range(10):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt=1.0 / 60.0)
            state_0, state_1 = state_1, state_0

    World Grouping
    --------------------

    ModelBuilder supports world grouping to organize entities for multi-world simulations.
    Each entity (particle, body, shape, joint, articulation) has an associated world index:

    - Index -1: Global entities shared across all worlds (e.g., ground plane)
    - Index 0, 1, 2, ...: World-specific entities

    See :doc:`Worlds </concepts/worlds>` for a full overview of world semantics,
    layout, and supported workflows.

    There are two supported workflows for assigning world indices:

    1. **Using begin_world()/end_world()**: Entities added outside any world
       context, before the first :meth:`begin_world` or after the matching
       :meth:`end_world`, are assigned to the global world (index ``-1``).
       :class:`ModelBuilder` manages :attr:`current_world` while a world context is
       active::

           builder = ModelBuilder()
           builder.add_ground_plane()  # global (world -1)

           builder.begin_world(label="robot_0")
           builder.add_body(...)  # world 0
           builder.end_world()

    2. **Using add_world()/replicate()**: All entities from the sub-builder are
       assigned to a new world::

           robot = ModelBuilder()
           robot.add_body(...)  # World assignments here will be overridden

           main = ModelBuilder()
           main.add_world(robot)  # All robot entities -> world 0
           main.replicate(robot, copy_count=2)  # Add more worlds from the same source

       With ``separate_worlds=False``, :meth:`replicate` instead adds all copies to the
       current world context in one batched pass, as repeated :meth:`add_builder` calls
       would.

    :attr:`current_world` is builder-managed, read-only state. Use
    :meth:`begin_world`, :meth:`end_world`, :meth:`add_world`, or
    :meth:`replicate` to manage world assignment.

    Note:
        It is strongly recommended to use the ModelBuilder to construct a simulation rather
        than creating your own Model object directly, however it is possible to do so if
        desired.

    """

    _DEFAULT_GROUND_PLANE_COLOR = (0.125, 0.125, 0.15)
    _DEFAULT_TRI_COLOR = (0.7, 0.5, 0.3)
    _SHAPE_COLOR_PALETTE = (
        # Paul Tol - Bright 9
        (68, 119, 170),  # blue
        (102, 204, 238),  # cyan
        (34, 136, 51),  # green
        (204, 187, 68),  # yellow
        (238, 102, 119),  # red
        (170, 51, 119),  # magenta
        (238, 153, 51),  # orange
        (0, 153, 136),  # teal
    )
    # Use one quiet default for dense cable/rod examples; callers can pass color=
    # when per-rod or per-scene coloring matters.
    _DEFAULT_ROD_COLOR = (
        _SHAPE_COLOR_PALETTE[0][0] / 255.0,
        _SHAPE_COLOR_PALETTE[0][1] / 255.0,
        _SHAPE_COLOR_PALETTE[0][2] / 255.0,
    )
    _BUILDER_ATTRIBUTE_SPECS: ClassVar[dict[str, Model.AttributeSpec]] = {
        "body_lock_inertia": Model.AttributeSpec(Model.AttributeFrequency.BODY),
        "_joint_rest_q_authored": Model.AttributeSpec(Model.AttributeFrequency.JOINT_COORD),
        "joint_collision_filter_parent": Model.AttributeSpec(Model.AttributeFrequency.JOINT),
        "joint_cts": Model.AttributeSpec(Model.AttributeFrequency.JOINT_CONSTRAINT),
        "joint_cts_start": Model.AttributeSpec(
            Model.AttributeFrequency.JOINT,
            references=Model.AttributeFrequency.JOINT_CONSTRAINT,
            compaction_policy="start",
        ),
        "shape_collision_filter_parent": Model.AttributeSpec(Model.AttributeFrequency.SHAPE),
        "shape_sdf_narrow_band_range": Model.AttributeSpec(Model.AttributeFrequency.SHAPE),
        "shape_sdf_max_resolution": Model.AttributeSpec(Model.AttributeFrequency.SHAPE),
        "shape_force_sdf": Model.AttributeSpec(Model.AttributeFrequency.SHAPE),
        "shape_sdf_target_voxel_size": Model.AttributeSpec(Model.AttributeFrequency.SHAPE),
        "shape_sdf_texture_format": Model.AttributeSpec(Model.AttributeFrequency.SHAPE),
        "shape_sdf_padding": Model.AttributeSpec(Model.AttributeFrequency.SHAPE),
        "muscle_start": Model.AttributeSpec("muscle", references="muscle_point", compaction_policy="start"),
        "muscle_params": Model.AttributeSpec("muscle"),
        "muscle_activations": Model.AttributeSpec("muscle"),
        "muscle_bodies": Model.AttributeSpec("muscle_point", references=Model.AttributeFrequency.BODY),
        "muscle_points": Model.AttributeSpec("muscle_point"),
        "world_gravity": Model.AttributeSpec(Model.AttributeFrequency.WORLD, compaction_policy="passthrough"),
        "_equality_constraint_world_start": Model.AttributeSpec(
            Model.AttributeFrequency.WORLD,
            compaction_policy="passthrough",
        ),
        "_shape_collision_filter_pairs": Model.AttributeSpec(
            Model.AttributeFrequency.ONCE,
            compaction_policy="passthrough",
        ),
        "_deformable_visual_meshes": Model.AttributeSpec(
            Model.AttributeFrequency.ONCE,
            compaction_policy="passthrough",
        ),
    }

    _BUILDER_GROUP_REFERENCES: ClassVar[dict[str, dict[str, Model.AttributeFrequency]]] = {
        "curve": {
            "body_start": Model.AttributeFrequency.BODY,
            "body_end": Model.AttributeFrequency.BODY,
            "joint_start": Model.AttributeFrequency.JOINT,
            "joint_end": Model.AttributeFrequency.JOINT,
        },
        "surface": {
            "particle_start": Model.AttributeFrequency.PARTICLE,
            "particle_end": Model.AttributeFrequency.PARTICLE,
            "tri_start": Model.AttributeFrequency.TRIANGLE,
            "tri_end": Model.AttributeFrequency.TRIANGLE,
            "edge_start": Model.AttributeFrequency.EDGE,
            "edge_end": Model.AttributeFrequency.EDGE,
        },
        "volume": {
            "particle_start": Model.AttributeFrequency.PARTICLE,
            "particle_end": Model.AttributeFrequency.PARTICLE,
            "tet_start": Model.AttributeFrequency.TETRAHEDRON,
            "tet_end": Model.AttributeFrequency.TETRAHEDRON,
        },
        "point_set": {
            "particle_start": Model.AttributeFrequency.PARTICLE,
            "particle_end": Model.AttributeFrequency.PARTICLE,
        },
    }

    # Lazy snapshots of a plain ModelBuilder's attribute names; see _base_builder_attributes().
    _BASE_ATTRIBUTES: ClassVar[frozenset[str] | None] = None
    _BASE_LIST_ATTRIBUTES: ClassVar[frozenset[str] | None] = None
    # Per-class merge schema cache; see _builder_merge_attribute_specs().
    _MERGE_ATTRIBUTE_SPEC_CACHE: ClassVar[dict[str, Model.AttributeSpec]]

    @staticmethod
    def _shape_palette_color(index: int) -> tuple[float, float, float]:
        color = ModelBuilder._SHAPE_COLOR_PALETTE[index % len(ModelBuilder._SHAPE_COLOR_PALETTE)]
        return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)

    @staticmethod
    def _coerce_shape_color(color: Vec3 | None) -> tuple[float, float, float] | None:
        if color is None:
            return None
        return (float(color[0]), float(color[1]), float(color[2]))

    @staticmethod
    def _rod_segment_direction(start: Vec3, end: Vec3) -> tuple[wp.vec3, float]:
        """Return the unit direction and length of a rod segment."""
        dx = float(end[0]) - float(start[0])
        dy = float(end[1]) - float(start[1])
        dz = float(end[2]) - float(start[2])
        length = math.hypot(dx, dy, dz)
        if not math.isfinite(length) or length == 0.0:
            return wp.vec3(), length
        inv_length = 1.0 / length
        return wp.vec3(dx * inv_length, dy * inv_length, dz * inv_length), length

    @staticmethod
    def _normalize_and_align_rod_quaternion(
        method_name: str,
        argument_name: str,
        value: Quat,
        segment_direction: wp.vec3,
    ) -> wp.quat:
        """Normalize a rod frame and align its local +Z with the segment."""
        components = tuple(float(value[i]) for i in range(4))
        norm = math.hypot(*components)
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError(f"{method_name}: {argument_name} must be a finite, nonzero quaternion")
        qx, qy, qz, qw = (component / norm for component in components)

        local_z_world = (
            2.0 * (qx * qz + qw * qy),
            2.0 * (qy * qz - qw * qx),
            1.0 - 2.0 * (qx * qx + qy * qy),
        )
        direction = tuple(float(segment_direction[i]) for i in range(3))
        alignment = sum(a * b for a, b in zip(direction, local_z_world, strict=True))
        if not math.isfinite(alignment) or alignment < 0.999:
            raise ValueError(f"{method_name}: {argument_name} must align local +Z with the segment direction")

        # Stay below the shared helper's 2e-8 identity threshold, allowing for float32 rounding.
        chord_sq = sum((a - b) ** 2 for a, b in zip(local_z_world, direction, strict=True))
        if chord_sq <= 1.0e-8:
            result = wp.quat(qx, qy, qz, qw)
        else:
            correction = quat_between_vectors_robust(wp.vec3(local_z_world), segment_direction)
            result = wp.mul(correction, wp.quat(qx, qy, qz, qw))
        result_norm = math.hypot(*result)
        return wp.quat(*(component / result_norm for component in result))

    @staticmethod
    def _rod_frame_for_direction(
        method_name: str,
        argument_name: str,
        value: Quat | None,
        direction: Vec3,
    ) -> wp.quat:
        """Validate an authored rod frame or derive one from its tangent."""
        if value is None:
            value = quat_between_vectors_robust(wp.vec3(0.0, 0.0, 1.0), wp.vec3(direction))
        return ModelBuilder._normalize_and_align_rod_quaternion(method_name, argument_name, value, direction)

    @staticmethod
    def _transport_rod_frame(
        method_name: str,
        argument_name: str,
        initial_frame: Quat,
        initial_direction: Vec3,
        rest_direction: Vec3,
    ) -> wp.quat:
        """Transport an initial material frame to a structural-rest tangent."""
        correction = quat_between_vectors_robust(wp.vec3(initial_direction), wp.vec3(rest_direction))
        rest_frame = wp.mul(correction, wp.quat(initial_frame))
        return ModelBuilder._normalize_and_align_rod_quaternion(
            method_name,
            argument_name,
            rest_frame,
            rest_direction,
        )

    @dataclass
    class _PowerSupplyEntry:
        """Stores accumulated specs for the power supplies of one power supply class."""

        power_supply_class: type  # PowerSupplyBase subclass (e.g. PowerSupplyDCSource)
        args: list[dict[str, Any]] = field(default_factory=list)  # Per-supply array params
        actuators: list[list[int]] = field(default_factory=list)  # Per-supply actuators
        world: list[int] = field(default_factory=list)  # Per-supply world

    @dataclass(init=False)
    class _ActuatorEntry:
        """Stores accumulated specs for one group of compatible composed actuators.

        Each element in ``indices`` and ``pos_indices`` is
        the DOF index of the actuator's joint, or a tuple holding one DOF index
        per driven joint when the actuator drives several.  The entry key is
        ``(control_class, command_interface_key, clamping_key, control_shared_key, motor_key,
        sensor_key, transmission_key, joint_count)``
        where shared params (e.g. ``model_path``, lookup tables) must
        be identical across all actuators in a group.  Per-actuator params
        such as delay step values may differ within a group.
        """

        drive_class: type  # ActuatorControlBase subclass (e.g. ActuatorControlPD)
        clamping_classes: tuple  # Tuple of Clamping subclass types (in order)
        clamping_shared_kwargs: tuple  # Tuple of dicts: shared kwargs per clamping class
        drive_shared_kwargs: dict  # Shared drive kwargs (e.g. model_path)
        indices: list[int | tuple[int, ...]]  # Per-actuator DOF indices (joint_qd layout)
        pos_indices: list[int | tuple[int, ...]]  # Per-actuator position indices (joint_q layout)
        drive_args: list[dict[str, Any]]  # Per-actuator drive array params
        clamping_args: list[list[dict[str, Any]]]  # Per-actuator per-clamping array params
        command_interface_class: type | None = None  # Command interface class (e.g. CommandInterfaceDelay), or None
        command_interface_shared_kwargs: dict = field(default_factory=dict)  # Shared command interface kwargs
        command_interface_args: list[dict[str, Any]] = field(
            default_factory=list
        )  # Per-actuator command interface params
        actuator_indices: list[int] = field(default_factory=list)  # Per-actuator rows of per-actuator arrays
        motor_class: type | None = None  # Motor class (e.g. MotorDC), or None
        motor_shared_kwargs: dict = field(default_factory=dict)  # Shared motor kwargs
        motor_args: list[dict[str, Any]] = field(default_factory=list)  # Per-actuator motor array params
        sensor_class: type | None = None  # Sensor class (e.g. ActuatorSensorEncoder), or None
        sensor_shared_kwargs: dict = field(default_factory=dict)  # Shared sensor kwargs
        sensor_args: list[dict[str, Any]] = field(default_factory=list)  # Per-actuator sensor params
        transmission_class: type | None = None  # Transmission class (e.g. TransmissionFixed), or None
        transmission_shared_kwargs: dict = field(default_factory=dict)  # Shared transmission kwargs
        transmission_args: list[dict[str, list]] = field(default_factory=list)  # Per-actuator per-joint params

        def __init__(
            self,
            drive_class: type,
            clamping_classes: tuple,
            clamping_shared_kwargs: tuple,
            drive_shared_kwargs: dict,
            indices: list[int | tuple[int, ...]],
            pos_indices: list[int | tuple[int, ...]],
            drive_args: list[dict[str, Any]],
            delay_args: list[dict[str, Any]] | object = _ACTUATOR_ENTRY_DELAY_ARGS_UNSET,
            clamping_args: list[list[dict[str, Any]]] | None = None,
            *,
            command_interface_class: type | None = None,
            command_interface_shared_kwargs: dict | None = None,
            command_interface_args: list[dict[str, Any]] | None = None,
            actuator_indices: list[int] | None = None,
            motor_class: type | None = None,
            motor_shared_kwargs: dict | None = None,
            motor_args: list[dict[str, Any]] | None = None,
            sensor_class: type | None = None,
            sensor_shared_kwargs: dict | None = None,
            sensor_args: list[dict[str, Any]] | None = None,
            transmission_class: type | None = None,
            transmission_shared_kwargs: dict | None = None,
            transmission_args: list[dict[str, list]] | None = None,
            _internal: bool = False,
        ):
            """Initialize an actuator entry.

            Args:
                delay_args: Deprecated in Newton 1.9; pass
                    :class:`~newton.actuators.CommandInterfaceDelay` as
                    *command_interface_class* and its per-actuator params in
                    *command_interface_args* instead.
                actuator_indices: Index of each actuator in per-actuator
                    arrays, as returned by :meth:`ModelBuilder.add_actuator`.
                    Entries built by hand without it get no per-actuator
                    arrays.
                indices: One DOF index, or a tuple of one per driven joint,
                    per actuator; *pos_indices* likewise.
                sensor_args: Per-actuator sensor params; a joint parameter
                    ``<name>`` of the sensor is stored as ``<name>_indices``
                    and ``<name>_pos_indices``.
                transmission_args: Per-actuator dicts of per-joint
                    transmission params, one list of values per param.
                _internal: Whether the builder creates the entry; any
                    other caller gets a deprecation warning.
            """
            if not _internal:
                warn_deprecation(_ACTUATOR_ENTRY_DEPRECATION_MSG)
            self.drive_class = drive_class
            self.clamping_classes = clamping_classes
            self.clamping_shared_kwargs = clamping_shared_kwargs
            self.drive_shared_kwargs = drive_shared_kwargs
            self.indices = [_entry_index(_joint_tuple(i)) for i in indices]
            self.pos_indices = [_entry_index(_joint_tuple(i)) for i in pos_indices]
            self.drive_args = drive_args
            self.clamping_args = clamping_args if clamping_args is not None else []
            self.command_interface_class = command_interface_class
            self.command_interface_shared_kwargs = (
                command_interface_shared_kwargs if command_interface_shared_kwargs is not None else {}
            )
            self.command_interface_args = command_interface_args if command_interface_args is not None else []
            self.actuator_indices = actuator_indices if actuator_indices is not None else []
            self.motor_class = motor_class
            self.motor_shared_kwargs = motor_shared_kwargs if motor_shared_kwargs is not None else {}
            self.motor_args = motor_args if motor_args is not None else []
            self.transmission_class = transmission_class
            self.transmission_shared_kwargs = (
                transmission_shared_kwargs if transmission_shared_kwargs is not None else {}
            )
            self.transmission_args = transmission_args if transmission_args is not None else []
            self.sensor_class = sensor_class
            self.sensor_shared_kwargs = sensor_shared_kwargs if sensor_shared_kwargs is not None else {}
            self.sensor_args = sensor_args if sensor_args is not None else []
            if delay_args is _ACTUATOR_ENTRY_DELAY_ARGS_UNSET:
                return
            warn_deprecation(_ACTUATOR_ENTRY_DELAY_ARGS_DEPRECATION_MSG)
            if not delay_args:
                return
            if command_interface_class is not None:
                raise TypeError("Specify only one of 'command_interface_class' and deprecated 'delay_args'.")
            from ..actuators.command_interfaces.command_interface_delay import CommandInterfaceDelay  # noqa: PLC0415

            self.command_interface_class = CommandInterfaceDelay
            self.command_interface_args = [dict(delay) for delay in delay_args]

        @property
        def delay_args(self) -> list[dict[str, Any]]:
            """Deprecated alias for :attr:`command_interface_args` when the command interface is a delay.

            The returned list is the entry's :attr:`command_interface_args`; reading
            it on an entry without a command interface makes the command interface an
            :class:`~newton.actuators.CommandInterfaceDelay`, so appending to it adds
            delays, as in Newton 1.8. A delay without entries means no delay.
            Assign a new list to replace the delay entries, or an empty list
            to remove the delay.

            .. deprecated:: 1.9
                Use :attr:`command_interface_args` instead.
            """
            from ..actuators.command_interfaces.command_interface_delay import CommandInterfaceDelay  # noqa: PLC0415

            warn_deprecation(_ACTUATOR_ENTRY_DELAY_ARGS_DEPRECATION_MSG)
            if self.command_interface_class is None:
                self.command_interface_class = CommandInterfaceDelay
            elif not issubclass(self.command_interface_class, CommandInterfaceDelay):
                return []
            return self.command_interface_args

        @delay_args.setter
        def delay_args(self, value: list[dict[str, Any]]) -> None:
            from ..actuators.command_interfaces.command_interface_delay import CommandInterfaceDelay  # noqa: PLC0415

            warn_deprecation(_ACTUATOR_ENTRY_DELAY_ARGS_DEPRECATION_MSG)
            if self.command_interface_class is not None and not issubclass(
                self.command_interface_class, CommandInterfaceDelay
            ):
                raise ValueError(
                    f"delay_args cannot replace the command interface {self.command_interface_class.__name__} of this entry"
                )
            if not value:
                self.command_interface_class = None
                self.command_interface_shared_kwargs = {}
                self.command_interface_args = []
                return
            if self.indices and len(value) != len(self.indices):
                raise ValueError(f"delay_args has {len(value)} entries for {len(self.indices)} actuators")
            if self.command_interface_class is None:
                self.command_interface_class = CommandInterfaceDelay
            self.command_interface_args = [dict(delay) for delay in value]

    ActuatorEntry = _ActuatorEntry

    @property
    def actuator_entries(self) -> dict[tuple, Any]:
        """Deprecated actuator entries of the builder.

        .. deprecated:: 1.9
            Add actuators with :meth:`add_actuator` and read them from
            :attr:`Model.actuators <newton.Model.actuators>` instead.
        """
        warn_deprecation(_ACTUATOR_ENTRIES_DEPRECATION_MSG)
        return self._actuator_entries

    @actuator_entries.setter
    def actuator_entries(self, value: dict[tuple, Any]) -> None:
        warn_deprecation(_ACTUATOR_ENTRIES_DEPRECATION_MSG)
        self._actuator_entries = value

    @dataclass
    class BvhConfig:
        """Default BVH construction settings used during model finalization."""

        mesh_constructor: str | None = None
        """Warp mesh BVH constructor backend. If ``None``, Warp's default is used."""

        gaussian_constructor: str | None = None
        """Warp Gaussian BVH constructor backend. If ``None``, Warp's default is used."""

        shape_constructor: str | None = None
        """Warp model shape BVH constructor backend. If ``None``, Warp's default is used."""

        shape_flags: ShapeFlags = ShapeFlags.VISIBLE
        """Mask of :class:`~newton.ShapeFlags`; a shape is included in the model shape BVH if any of its flags are set in the mask."""

    @dataclass
    class MeshApproximationConfig:
        """Default settings for mesh approximation.

        :attr:`ModelBuilder.default_mesh_approximation_cfg` supplies defaults for
        settings not passed to :meth:`ModelBuilder.approximate_meshes` explicitly,
        including approximation triggered by :meth:`ModelBuilder.add_usd` via the
        authored ``physics:approximation`` attribute.
        """

        coacd_threshold: float = 0.05
        """CoACD concavity threshold. Lower values produce finer convex decompositions with more parts."""

    @dataclass(kw_only=True)
    class ShapeConfig:
        """
        Represents per-shape collision, material, mass, and SDF settings.

        These fields are general model data, and not every field is respected
        or needed by every solver. Solvers and contact backends may use,
        combine, or ignore individual fields according to their formulation;
        see solver-specific documentation for behavior.
        """

        density: float = 1000.0
        """The density of the shape material."""
        ke: float = 2.5e3
        """The normal contact stiffness [N/m]."""
        kd: float = 100.0
        """The normal contact damping coefficient [N·s/m].

        With ``HydroelasticSDF.Config(generate_damping=True)``, hydroelastic
        contacts use ``kd / ke`` as a shape relaxation time;
        see :ref:`hydroelastic damping <hydroelastic-contact-damping>`.
        """
        kf: float = 1000.0
        """The contact friction gain [N·s/m].

        Slope of the viscous friction regularization in
        :class:`~newton.solvers.SolverSemiImplicit` and
        :class:`~newton.solvers.SolverFeatherstone`; also used by
        :class:`~newton.solvers.SolverMuJoCo`. See
        :ref:`Contact friction gain and adhesion`."""
        ka: float = 0.0
        """The contact adhesion distance [m].

        Distance within which the normal force attracts the shapes, used by
        :class:`~newton.solvers.SolverSemiImplicit` and
        :class:`~newton.solvers.SolverFeatherstone`. ``0`` disables adhesion. See
        :ref:`Contact friction gain and adhesion`."""
        mu: float = 1.0
        """The coefficient of friction [dimensionless]; the dynamic (kinetic) coefficient when
        :attr:`mu_static` is set."""
        mu_static: float | None = None
        """The coefficient of static friction [dimensionless], the break-away threshold for sticking
        contacts. ``None`` uses :attr:`mu` (no static/dynamic distinction); a set value must not be
        below :attr:`mu`, so code that overrides :attr:`mu` alone has to resolve this field as well.
        Built-in solvers use :attr:`mu` for per-shape friction. XPBD supports a separate
        static coefficient through :ref:`Material pair friction`."""
        restitution: float = 0.0
        """The coefficient of restitution.

        :class:`~newton.solvers.SolverXPBD` requires ``enable_restitution=True``
        on the solver constructor for this field to take effect.
        :class:`~newton.solvers.SolverSteel` uses the arithmetic mean of the
        two shapes' coefficients, each clamped to ``[0, 1]``, for contacts whose
        closing speed at the start of the step
        exceeds its ``restitution_velocity_threshold``.
        Non-finite contact material values on colliding shapes are rejected by
        :meth:`ModelBuilder.finalize` unless shape validation is disabled.
        """
        mu_torsional: float = 0.005
        """The coefficient of torsional friction [m] (resistance to spinning at contact point)."""
        mu_rolling: float = 0.0001
        """The coefficient of rolling friction [m] (resistance to rolling motion)."""
        friction_mode: ShapeFrictionMode = ShapeFrictionMode.SLIDING
        """The friction components the shape enables in rigid contacts, see :class:`~newton.ShapeFrictionMode`.

        :attr:`mu_torsional` and :attr:`mu_rolling` only act in contacts whose
        mode includes them. Solvers and the collision pipeline may read the mode
        only when they are constructed: in a finalized model, set it before
        constructing them; changing it afterwards is not supported."""
        margin: float = 0.0
        """Outward offset from the shape's surface [m] for collision detection.
        Extends the effective collision surface outward by this amount. When two shapes collide,
        their margins are summed (margin_a + margin_b) to determine the total separation [m].
        This value is also used when computing inertia for hollow shapes (``is_solid=False``)."""
        gap: float | None = None
        """Additional contact detection gap [m]. If None, uses builder.rigid_gap as default.
        Broad phase uses (margin + gap) [m] for AABB expansion and pair filtering."""
        is_solid: bool = True
        """Indicates whether the shape is solid or hollow. Defaults to True."""
        collision_group: int = 1
        """The collision group ID for the shape. Defaults to 1 (default group). Set to 0 to disable collisions for this shape."""
        collision_filter_parent: bool = True
        """Whether the shape takes part in parent-child collision filtering. A filtering joint of its body
        (``collision_filter_parent=True``) then filters the shape against the shapes of the body on the joint's
        other side and of that body's weld group, whichever of the joint and the shape is added first.
        ``False`` keeps the shape colliding with them. Defaults to True."""
        has_shape_collision: bool = True
        """Whether the shape can collide with other shapes. Defaults to True."""
        has_particle_collision: bool = True
        """Whether the shape can collide with particles. Defaults to True."""
        is_visible: bool = True
        """Indicates whether the shape is visible in the simulation. Defaults to True."""
        is_site: bool = False
        """Indicates whether the shape is a site (non-colliding reference point). Directly setting this to True will NOT enforce site invariants. Use `mark_as_site()` or set via the `flags` property to ensure invariants. Defaults to False."""
        sdf_narrow_band_range: tuple[float, float] | list[float] = (-0.1, 0.1)
        """The narrow band distance range (inner, outer) for primitive SDF computation."""
        sdf_target_voxel_size: float | None = None
        """Target voxel size [m] for primitive texture SDF generation.
        See :meth:`configure_sdf` for supported shapes and CUDA requirements."""
        sdf_max_resolution: int | None = None
        """Maximum dimension for sparse SDF grid (must be divisible by 8).
        See :meth:`configure_sdf` for supported shapes and CUDA requirements."""
        force_sdf: bool = False
        """If True, :meth:`ModelBuilder.finalize` builds a volume SDF for this mesh/convex shape even
        when neither ``sdf_max_resolution`` nor ``sdf_target_voxel_size`` is set (built at the default
        resolution). Use to provision SDFs for full-surface rigid-soft contact; see :meth:`configure_sdf`."""
        sdf_texture_format: str = "uint16"
        """Subgrid texture storage format for the SDF. ``"uint16"``
        (default) stores subgrid voxels as 16-bit normalized textures (half
        the memory of ``"float32"``). ``"float32"`` stores full-precision
        values. ``"uint8"`` uses 8-bit textures for minimum memory."""
        is_hydroelastic: bool = False
        """Whether the shape collides using SDF-based hydroelastics. For hydroelastic collisions, both participating shapes must have is_hydroelastic set to True. Defaults to False.

        .. note::
            Hydroelastic collision handling only works with volumetric shapes and in particular will not work for shapes like flat meshes or cloth.
            This flag will be automatically set to False for planes and heightfields in :meth:`ModelBuilder.add_shape`.
        """
        kh: float = 1.0e10
        """Hydroelastic contact stiffness coefficient [N/m^3].

        .. note::
            The default linear pressure law is
            ``pressure = -kh * signed_depth``. Effective contact force scales
            with contact area, so ``kh`` sets a pressure-to-penetration ratio,
            not a direct force-to-penetration ratio. Solvers and contact
            backends may scale or otherwise interpret this coefficient
            according to their formulation.

            For :class:`~newton.solvers.SolverMuJoCo`, stiffness values are
            internally scaled by masses when Newton-generated contacts are
            passed through the MuJoCo contact path. Tune ``kh`` with that
            scaling in mind.
        """
        sdf_padding: float | None = None
        """SDF AABB padding [m] for primitive texture SDFs. Falls back to
        :attr:`gap`, plus :attr:`margin` for hydroelastic shapes, when
        ``None``. Hydroelastic padding must cover ``margin + gap``. Rejected
        on ``MESH`` / ``CONVEX_MESH`` shapes — pass ``margin`` to
        :meth:`~newton.Mesh.build_sdf` instead."""

        material_id: int | None = field(default=None, kw_only=True)
        """Optional ID returned by :meth:`ModelBuilder.add_material` for contact pair overrides."""

        def configure_sdf(
            self,
            *,
            max_resolution: int | None = None,
            target_voxel_size: float | None = None,
            is_hydroelastic: bool = False,
            kh: float = 1.0e10,
            texture_format: str | None = None,
            force_sdf: bool = False,
        ) -> None:
            """Configure texture SDF generation and hydroelastic contact.

            Primitive texture SDFs require CUDA and are generated for hydroelastic
            shape contacts on spheres, boxes, capsules, cylinders, cones, and ellipsoids.
            Outside hydroelastic mode, only boxes honor explicit resolution requests,
            with either shape or particle collisions enabled.

            Particle and full-surface contacts with these primitives use analytic
            distances and do not need textures. Leave :attr:`sdf_max_resolution` and
            :attr:`sdf_target_voxel_size` unset for CPU particle-only models.

            Args:
                max_resolution: Maximum dimension for sparse SDF grid (must be divisible by 8).
                    If provided, clears any previous target_voxel_size setting.
                target_voxel_size: Target voxel size [m] for sparse SDF grid.
                    If provided, clears any previous max_resolution setting.
                is_hydroelastic: Whether to use SDF-based hydroelastic contacts. Both shapes
                    in a pair must have this enabled.
                kh: Hydroelastic contact stiffness coefficient.
                texture_format: Subgrid texture storage format. ``"uint16"``
                    (default) uses 16-bit normalized textures. ``"float32"``
                    uses full-precision. ``"uint8"`` uses 8-bit textures.
                force_sdf: Build the SDF even when neither ``max_resolution`` nor
                    ``target_voxel_size`` is given (uses the default resolution). Provisions the SDF
                    needed for full-surface rigid-soft contact without picking a resolution.

            Raises:
                ValueError: If both max_resolution and target_voxel_size are provided.
            """
            if max_resolution is not None and target_voxel_size is not None:
                raise ValueError("configure_sdf accepts either max_resolution or target_voxel_size, not both.")
            self.force_sdf = force_sdf
            if max_resolution is not None:
                self.sdf_max_resolution = max_resolution
                self.sdf_target_voxel_size = None
            if target_voxel_size is not None:
                self.sdf_target_voxel_size = target_voxel_size
                self.sdf_max_resolution = None
            self.is_hydroelastic = is_hydroelastic
            self.kh = kh
            if texture_format is not None:
                self.sdf_texture_format = texture_format

        def validate(self, shape_type: int | None = None) -> None:
            """Validate ShapeConfig parameters.

            Args:
                shape_type: Optional shape geometry type used for context-specific
                    validation.
            """
            _valid_tex_fmts = ("float32", "uint16", "uint8")
            if self.sdf_texture_format not in _valid_tex_fmts:
                raise ValueError(
                    f"Unknown sdf_texture_format {self.sdf_texture_format!r}. Expected one of {list(_valid_tex_fmts)}."
                )
            if not math.isfinite(self.density) or self.density < 0.0:
                raise ValueError(f"density must be finite and >= 0 (got {self.density}).")
            if self.mu_static is not None:
                if not math.isfinite(self.mu_static) or self.mu_static < 0.0:
                    raise ValueError(f"mu_static must be finite and >= 0 (got mu_static={self.mu_static}).")
                if self.mu_static < self.mu:
                    raise ValueError(
                        f"mu_static must be >= mu (got mu_static={self.mu_static}, mu={self.mu}). "
                        "Leave mu_static as None for a single friction coefficient."
                    )
            try:
                ShapeFrictionMode(self.friction_mode)
            except ValueError:
                raise ValueError(
                    f"friction_mode must be a ShapeFrictionMode value (got {self.friction_mode!r})."
                ) from None

            if self.sdf_target_voxel_size is not None and (
                not math.isfinite(self.sdf_target_voxel_size) or self.sdf_target_voxel_size <= 0.0
            ):
                raise ValueError(f"sdf_target_voxel_size must be finite and > 0 (got {self.sdf_target_voxel_size}).")

            if self.sdf_padding is not None and (not math.isfinite(self.sdf_padding) or self.sdf_padding < 0.0):
                raise ValueError(f"sdf_padding must be finite and >= 0 (got {self.sdf_padding}).")

            if not isinstance(self.sdf_narrow_band_range, (tuple, list)) or len(self.sdf_narrow_band_range) != 2:
                raise ValueError(
                    "sdf_narrow_band_range must contain two distances (inner, outer) with inner < 0 < outer."
                )
            inner, outer = self.sdf_narrow_band_range
            if not math.isfinite(inner) or not math.isfinite(outer) or not inner < 0.0 < outer:
                raise ValueError(
                    f"sdf_narrow_band_range must contain finite values satisfying inner < 0 < outer "
                    f"(got {self.sdf_narrow_band_range})."
                )

            if self.sdf_max_resolution is not None and self.sdf_target_voxel_size is not None:
                raise ValueError("Set only one of sdf_max_resolution or sdf_target_voxel_size, not both.")
            if self.sdf_max_resolution is not None:
                if self.sdf_max_resolution <= 0:
                    raise ValueError(f"sdf_max_resolution must be > 0 (got {self.sdf_max_resolution}).")
                if self.sdf_max_resolution >= (1 << 16):
                    raise ValueError(f"sdf_max_resolution must be less than {1 << 16}.")
                if self.sdf_max_resolution % 8 != 0:
                    raise ValueError(
                        f"sdf_max_resolution must be divisible by 8 (got {self.sdf_max_resolution}). "
                        "This is required because SDF volumes are allocated in 8x8x8 tiles."
                    )
            hydroelastic_supported = shape_type not in (GeoType.PLANE, GeoType.HFIELD)
            hydroelastic_requires_configured_sdf = shape_type in (
                GeoType.SPHERE,
                GeoType.BOX,
                GeoType.CAPSULE,
                GeoType.CYLINDER,
                GeoType.ELLIPSOID,
                GeoType.CONE,
            )
            if (
                self.is_hydroelastic
                and hydroelastic_supported
                and hydroelastic_requires_configured_sdf
                and self.has_shape_collision
                and self.sdf_max_resolution is None
                and self.sdf_target_voxel_size is None
            ):
                raise ValueError(
                    "Hydroelastic shapes require an SDF. Set either sdf_max_resolution or sdf_target_voxel_size."
                )

        def _validate_site(self, shape_label: str) -> None:
            """Validate collision, density, and group settings for a site."""
            if self.has_shape_collision or self.has_particle_collision:
                raise ValueError(
                    f"Site shape '{shape_label}' cannot have collision enabled. "
                    f"Sites must be non-colliding reference points. "
                    f"has_shape_collision={self.has_shape_collision}, "
                    f"has_particle_collision={self.has_particle_collision}"
                )

            if self.density != 0.0:
                raise ValueError(
                    f"Site shape '{shape_label}' must have zero density. "
                    f"Sites do not contribute to body mass. "
                    f"Got density={self.density}"
                )

            if self.collision_group != 0:
                raise ValueError(
                    f"Site shape '{shape_label}' must have collision_group=0. "
                    f"Sites do not participate in collision detection. "
                    f"Got collision_group={self.collision_group}"
                )

        def mark_as_site(self) -> None:
            """Marks this shape as a site and enforces all site invariants.

            Sets:
            - is_site = True
            - has_shape_collision = False
            - has_particle_collision = False
            - density = 0.0
            - collision_group = 0
            """
            self.is_site = True
            self.has_shape_collision = False
            self.has_particle_collision = False
            self.density = 0.0
            self.collision_group = 0

        @property
        def flags(self) -> int:
            """Returns the flags for the shape."""

            shape_flags = ShapeFlags.VISIBLE if self.is_visible else 0
            shape_flags |= ShapeFlags.COLLIDE_SHAPES if self.has_shape_collision else 0
            shape_flags |= ShapeFlags.COLLIDE_PARTICLES if self.has_particle_collision else 0
            shape_flags |= ShapeFlags.SITE if self.is_site else 0
            shape_flags |= ShapeFlags.HYDROELASTIC if self.is_hydroelastic else 0
            return shape_flags

        @flags.setter
        def flags(self, value: int):
            """Sets the flags for the shape."""

            self.is_visible = bool(value & ShapeFlags.VISIBLE)
            self.is_hydroelastic = bool(value & ShapeFlags.HYDROELASTIC)

            # Check if SITE flag is being set
            is_site_flag = bool(value & ShapeFlags.SITE)

            if is_site_flag:
                # Use mark_as_site() to enforce invariants
                self.mark_as_site()
                # Collision flags will be cleared by mark_as_site()
            else:
                # SITE flag is being cleared - restore non-site defaults
                defaults = self.__class__()
                self.is_site = False
                self.density = defaults.density
                self.collision_group = defaults.collision_group
                self.has_shape_collision = bool(value & ShapeFlags.COLLIDE_SHAPES)
                self.has_particle_collision = bool(value & ShapeFlags.COLLIDE_PARTICLES)

        def copy(self) -> ModelBuilder.ShapeConfig:
            return copy.copy(self)

    class JointDofConfig:
        """
        Describes a joint axis (a single degree of freedom) that can have limits and be driven towards a target.
        """

        def __init__(
            self,
            *,
            axis: AxisType | Vec3 = Axis.X,
            limit_lower: float = -MAXVAL,
            limit_upper: float = MAXVAL,
            limit_ke: float = 1e4,
            limit_kd: float = 1e1,
            target_q: float | None = None,
            target_qd: float | None = None,
            target_ke: float = 0.0,
            target_kd: float = 0.0,
            damping: float = 0.0,
            stiffness: float = 0.0,
            rest_q: float | None = None,
            armature: float = 0.0,
            effort_limit: float = 1e6,
            velocity_limit: float = 1e6,
            friction: float = 0.0,
            actuator_mode: JointTargetMode | None = None,
            target_pos: float | None = None,
            target_vel: float | None = None,
        ):
            target_q = _resolve_joint_target_alias(target_q, target_pos, "target_q", "target_pos")
            target_qd = _resolve_joint_target_alias(target_qd, target_vel, "target_qd", "target_vel")
            self.axis = wp.normalize(axis_to_vec3(axis))
            """The 3D joint axis in the joint parent anchor frame."""
            self.limit_lower = limit_lower
            """The lower position limit of the joint axis. Defaults to -MAXVAL (unlimited)."""
            self.limit_upper = limit_upper
            """The upper position limit of the joint axis. Defaults to MAXVAL (unlimited)."""
            self.limit_ke = limit_ke
            """The elastic stiffness of the joint axis limits. Defaults to 1e4."""
            self.limit_kd = limit_kd
            """The damping coefficient of the joint axis limits
            [N·s/m or N·m·s/rad, depending on joint type]. Defaults to 1e1."""
            self.target_q = 0.0 if target_q is None else target_q
            """The target position of the joint axis.
            If the initial `target_q` is outside the limits,
            it defaults to the midpoint of `limit_lower` and `limit_upper`. Otherwise, defaults to 0.0."""
            self.target_qd = 0.0 if target_qd is None else target_qd
            """The target velocity of the joint axis."""
            self.target_ke = target_ke
            """The proportional gain of the target drive PD controller. Defaults to 0.0."""
            self.target_kd = target_kd
            """The derivative gain of the target drive PD controller. Defaults to 0.0."""
            self.damping = damping
            """Passive velocity damping [N·s/m or N·m·s/rad, depending on joint type] that is always active. Defaults to 0.0."""
            self.stiffness = stiffness
            """Passive spring stiffness [N/m or N·m/rad]. Defaults to zero."""
            self.rest_q = rest_q
            """Passive spring rest coordinate [m or rad], independent of joint limits.
            None leaves the coordinate unspecified (effectively zero unless a legacy spring input supplies it).
            An explicit zero takes precedence over legacy defaults.
            """
            self.armature = armature
            """Artificial inertia added around the joint axis [kg·m² or kg]. Defaults to 0."""
            self.effort_limit = effort_limit
            """Maximum effort (force or torque) the joint axis can exert. Defaults to 1e6."""
            self.velocity_limit = velocity_limit
            """Maximum velocity the joint axis can achieve. Defaults to 1e6."""
            self.friction = friction
            """Friction coefficient for the joint axis. Defaults to 0.0."""
            self.actuator_mode = actuator_mode
            """Actuator mode for this DOF. Determines which actuators are installed (see :class:`JointTargetMode`).
            If None, the mode is inferred from gains and targets."""

            if self.target_q > self.limit_upper or self.target_q < self.limit_lower:
                self.target_q = 0.5 * (self.limit_lower + self.limit_upper)

        @property
        def target_pos(self) -> float:
            """Deprecated position target.

            .. deprecated:: 1.8
                Use :attr:`target_q` instead.
            """
            warnings.warn("target_pos is deprecated; use target_q instead.", NewtonDeprecationWarning, stacklevel=2)
            return self.target_q

        @target_pos.setter
        def target_pos(self, value: float) -> None:
            warnings.warn("target_pos is deprecated; use target_q instead.", NewtonDeprecationWarning, stacklevel=2)
            self.target_q = value

        @property
        def target_vel(self) -> float:
            """Deprecated velocity target.

            .. deprecated:: 1.8
                Use :attr:`target_qd` instead.
            """
            warnings.warn("target_vel is deprecated; use target_qd instead.", NewtonDeprecationWarning, stacklevel=2)
            return self.target_qd

        @target_vel.setter
        def target_vel(self, value: float) -> None:
            warnings.warn("target_vel is deprecated; use target_qd instead.", NewtonDeprecationWarning, stacklevel=2)
            self.target_qd = value

        @classmethod
        def create_unlimited(cls, axis: AxisType | Vec3) -> ModelBuilder.JointDofConfig:
            """Creates a JointDofConfig with no limits."""
            return ModelBuilder.JointDofConfig(
                axis=axis,
                limit_lower=-MAXVAL,
                limit_upper=MAXVAL,
                target_q=0.0,
                target_qd=0.0,
                target_ke=0.0,
                target_kd=0.0,
                damping=0.0,
                armature=0.0,
                limit_ke=0.0,
                limit_kd=0.0,
            )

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
          ``"tendon"``, ``"tendon_guide"``, ``"tendon_segment"``, and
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

        def __post_init__(self):
            """Initialize default values and validate dtype compatibility."""
            if self.references is not None and self.reference_value_transformer is not None:
                raise ValueError("references and reference_value_transformer cannot both be specified.")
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
            if self.values is None:
                self.values = self._create_empty_values_container()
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
            if self.values is None or len(self.values) == 0:
                return self._build_default_array(count, device=device, requires_grad=requires_grad)

            if self.dtype is not str:
                warp_dtype = {int: wp.int32, float: wp.float32, bool: wp.bool}.get(self.dtype, self.dtype)
                if not wp.types.type_is_struct(warp_dtype):
                    try:
                        elem_shape = tuple(getattr(warp_dtype, "_shape_", ()) or ())
                        scalar_type = getattr(warp_dtype, "_wp_scalar_type_", None) or warp_dtype
                        # wp.dtype_to_numpy(wp.bfloat16) returns np.uint16 (raw bits), so
                        # NumPy would cast floats to integers instead of bfloat16 values.
                        scalar_np_dtype = None if scalar_type is wp.bfloat16 else wp.dtype_to_numpy(scalar_type)
                    except TypeError:
                        scalar_np_dtype = None
                        elem_shape = ()
                    if scalar_np_dtype is not None:
                        if count <= 0:
                            return wp.zeros(0, dtype=self.dtype, requires_grad=requires_grad, device=device)

                        def _pack_items(items: Sequence[Any]) -> np.ndarray:
                            packed = join_warp_values(items, warp_dtype) if elem_shape else None
                            if packed is None:
                                packed = np.asarray(items, dtype=scalar_np_dtype)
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
                                src = self.values if len(self.values) <= count else self.values[:count]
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
                                has_world_global = (
                                    self.frequency == Model.AttributeFrequency.WORLD and -1 in self.values
                                )
                                global_np = None
                                upper = count
                                if has_world_global:
                                    if elem_shape:
                                        global_np = _pack_items([self.values[-1]])[0]
                                    else:
                                        global_np = np.asarray(self.values[-1], dtype=scalar_np_dtype)
                                        if global_np.ndim != 0:
                                            raise ValueError("Scalar attribute global value has trailing dimensions")
                                    if self.references is None and self.reference_value_transformer is None:
                                        fill_default = global_np
                                        upper = count - 1
                                out = np.empty((count, *elem_shape), dtype=scalar_np_dtype)
                                out[:] = fill_default
                                keys = np.fromiter(
                                    map(operator.index, self.values), dtype=np.int64, count=len(self.values)
                                )
                                valid_mask = (keys >= 0) & (keys < upper)
                                if np.any(valid_mask):
                                    vals_list = list(self.values.values())
                                    if bool(np.all(valid_mask)):
                                        out[keys] = _pack_items(vals_list)
                                    else:
                                        valid_pos = np.flatnonzero(valid_mask)
                                        out[keys[valid_pos]] = _pack_items([vals_list[p] for p in valid_pos.tolist()])
                                if has_world_global:
                                    out[-1] = global_np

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
            ):
                if attribute_key is not None and attribute_key != expected_key:
                    raise ValueError(
                        f"{field_name} for custom frequency '{self.key}' must be '{expected_key}', "
                        f"got '{attribute_key}'"
                    )

        @property
        def key(self) -> str:
            """The key of the custom frequency (e.g., ``"mujoco:actuator"`` or ``"pair"``)."""
            return f"{self.namespace}:{self.name}" if self.namespace else self.name

    def __init__(
        self,
        up_axis: AxisType = Axis.Z,
        gravity: Vec3 | None = None,
        sdf_texture_paired_samples: bool = True,
    ):
        """
        Initializes a new ModelBuilder instance for constructing simulation models.

        Args:
            up_axis: The axis to use as the "up" direction in the simulation.
                Defaults to Axis.Z.
            gravity: Default gravity vector [m/s^2]. If omitted, gravity
                defaults to -9.81 along ``up_axis``.
            sdf_texture_paired_samples: Store adjacent X samples together in
                SDF textures for faster software interpolation. Disable to
                halve SDF texture memory at the cost of slower hydroelastic
                sampling. This optimization is automatically disabled on CUDA
                devices with architectures older than SM90 when Warp was built
                with CUDA Toolkit 13.0 or earlier. Every prebuilt mesh SDF
                added to this builder must use the same effective layout,
                selected by the ``paired_samples`` argument to
                :meth:`Mesh.build_sdf` and the target device.
        """
        self.world_count: int = 0
        """Number of worlds accumulated for :attr:`Model.world_count`."""

        self.sdf_texture_paired_samples = bool(sdf_texture_paired_samples)
        """Whether generated SDF textures should store adjacent X samples together."""

        # region defaults
        self.default_bvh_cfg = ModelBuilder.BvhConfig()
        """Default BVH construction configuration used during model finalization."""

        self.default_mesh_approximation_cfg = ModelBuilder.MeshApproximationConfig()
        """Default mesh approximation settings used by :meth:`approximate_meshes` when not
        passed explicitly, including USD-triggered approximation in :meth:`add_usd`."""

        self.default_shape_cfg = ModelBuilder.ShapeConfig()
        """Default shape configuration used when shape-creation methods are called with ``cfg=None``.
        Update this object before adding shapes to set default contact/material properties."""

        self.default_joint_cfg = ModelBuilder.JointDofConfig()
        """Default joint DoF configuration used when joint DoF configuration is omitted."""

        self.default_particle_radius = 0.1
        """Default particle radius used when particle radius is not provided explicitly."""

        self.default_tri_ke = 100.0
        """Default triangle elastic stiffness for cloth/soft-triangle constraints."""

        self.default_tri_ka = 100.0
        """Default triangle area stiffness for cloth/soft-triangle constraints."""

        self.default_tri_kd = 10.0
        """Default triangle damping for cloth/soft-triangle constraints."""

        self.default_tri_drag = 0.0
        """Default aerodynamic drag coefficient for triangle elements."""

        self.default_tri_lift = 0.0
        """Default aerodynamic lift coefficient for triangle elements."""

        self.default_spring_ke = 100.0
        """Default spring elastic stiffness for distance constraints."""

        self.default_spring_kd = 0.0
        """Default spring damping for distance constraints."""

        self.default_edge_ke = 100.0
        """Default edge-bending elastic stiffness."""

        self.default_edge_kd = 0.0
        """Default edge-bending damping."""

        self.default_tet_k_mu = 1.0e3
        """Default first Lame parameter [Pa] for tetrahedral elements."""

        self.default_tet_k_lambda = 1.0e3
        """Default second Lame parameter [Pa] for tetrahedral elements."""

        self.default_tet_k_damp = 0.0
        """Default viscous damping coefficient [Pa·s] for tetrahedral elements."""

        self.default_tet_density = 1.0
        """Default density [kg/m^3] for tetrahedral soft bodies."""

        # endregion

        # region compiler settings (similar to MuJoCo)
        self.balance_inertia: bool = True
        """Whether to automatically correct rigid body inertia tensors that violate the triangle inequality.
        When True, adds a scalar multiple of the identity matrix to preserve rotation structure while
        ensuring physical validity (I1 + I2 >= I3 for principal moments). Default: True."""

        self.bound_mass: float | None = None
        """Minimum allowed mass value for rigid bodies [kg]. If set, any body mass below this
        value will be clamped to this minimum. Set to None to disable mass clamping.
        Default: None."""

        self.bound_inertia: float | None = None
        """Minimum allowed eigenvalue for rigid body inertia tensors [kg*m^2]. If set, ensures
        all principal moments of inertia are at least this value. Set to None to disable inertia
        eigenvalue clamping. Default: None."""

        self.inertia_relative_tolerance: float = _INERTIA_REL_TOL
        """Non-negative relative eigenvalue tolerance (dimensionless).
        A principal moment below ``max(inertia_relative_tolerance * largest_moment,
        inertia_absolute_tolerance)`` triggers correction. Must be finite. Default: 1.0e-6."""

        self.inertia_absolute_tolerance: float = _INERTIA_ABS_FLOOR
        """Positive absolute floor for eigenvalue and triangle-inequality tolerances [kg*m^2].
        Lower this to preserve physically valid small tensors. Must be finite and positive
        in float32. Default: 1.0e-10."""

        self.inertia_correction: float = _INERTIA_ABS_ADJUSTMENT
        """Non-negative extra diagonal shift when repairing inertia [kg*m^2].
        Added to the shift needed to meet the eigenvalue threshold or triangle inequality;
        does not affect tensors that pass validation. Zero disables the extra shift, not
        validation. Must be finite. Default: 1.0e-6."""

        self.validate_inertia_detailed: bool = False
        """Whether to use detailed (slower) inertia validation that provides per-body warnings.
        When False, uses a fast GPU kernel that reports only the total number of corrected bodies.
        When True, uses a CPU implementation that reports specific issues for each body.
        Both modes produce semantically identical corrected values on the returned
        :class:`Model`. Neither mode modifies the builder's internal state — corrected
        values live only on the Model.
        Default: False."""

        # endregion

        # particles
        self.particle_q: list[Vec3] = []
        """Particle positions [m] accumulated for :attr:`Model.particle_q`."""
        self.particle_qd: list[Vec3] = []
        """Particle velocities [m/s] accumulated for :attr:`Model.particle_qd`."""
        self.particle_mass: list[float] = []
        """Particle masses [kg] accumulated for :attr:`Model.particle_mass`."""
        self.particle_radius: list[float] = []
        """Particle radii [m] accumulated for :attr:`Model.particle_radius`."""
        self.particle_flags: list[int | ParticleFlags] = []
        """Particle flags accumulated for :attr:`Model.particle_flags`."""
        self.particle_max_velocity: float = 1e5
        """Maximum particle velocity [m/s] propagated to :attr:`Model.particle_max_velocity`."""
        self.particle_color_groups: list[Any] = []
        """Particle color groups accumulated for :attr:`Model.particle_color_groups`."""
        self.particle_world: list[int] = []
        """World indices accumulated for :attr:`Model.particle_world`."""

        # shapes (each shape has an entry in these arrays)
        self.shape_label: list[str] = []
        """Shape labels accumulated for :attr:`Model.shape_label`."""
        self.shape_transform: list[Transform] = []
        """Shape-to-body transforms accumulated for :attr:`Model.shape_transform`."""
        self.shape_body: list[int] = []
        """Body indices accumulated for :attr:`Model.shape_body`."""
        self.shape_flags: list[int] = []
        """Shape flags accumulated for :attr:`Model.shape_flags`."""
        self.shape_type: list[int] = []
        """Geometry type ids accumulated for :attr:`Model.shape_type`."""
        self.shape_scale: list[Vec3] = []
        """Shape scales accumulated for :attr:`Model.shape_scale`."""
        self.shape_source: list[Any] = []
        """Source geometry objects accumulated for :attr:`Model.shape_source`."""
        self.shape_color: list[Vec3] = []
        """Resolved display colors accumulated for :attr:`Model.shape_color`."""
        self.shape_opacity: list[float] = []
        """Resolved display opacities accumulated for :attr:`Model.shape_opacity`."""
        self.shape_is_solid: list[bool] = []
        """Solid-vs-hollow flags accumulated for :attr:`Model.shape_is_solid`."""
        self.shape_margin: list[float] = []
        """Shape margins [m] accumulated for :attr:`Model.shape_margin`."""
        self.shape_material_ke: list[float] = []
        """Contact stiffness values [N/m] accumulated for :attr:`Model.shape_material_ke`."""
        self.shape_material_kd: list[float] = []
        """Contact damping values accumulated for :attr:`Model.shape_material_kd`."""
        self.shape_material_kf: list[float] = []
        """Contact friction gains [N·s/m] accumulated for :attr:`Model.shape_material_kf`."""
        self.shape_material_ka: list[float] = []
        """Adhesion distances [m] accumulated for :attr:`Model.shape_material_ka`."""
        self._material_names: dict[int, str] = {}
        self._material_ids: dict[str, int] = {}
        self._material_pairs: dict[int, dict[str, float]] = {}
        self._shape_material_id: list[int] | None = None
        self.shape_material_mu: list[float] = []
        """Friction coefficients accumulated for :attr:`Model.shape_material_mu`."""
        self.shape_material_restitution: list[float] = []
        """Restitution coefficients accumulated for :attr:`Model.shape_material_restitution`."""
        self.shape_material_mu_static: list[float | None] = []
        """Static friction coefficients accumulated for :attr:`Model.shape_material_mu_static`. ``None`` means
        "same as ``mu``" and is resolved in :meth:`finalize`, so a direct edit of :attr:`shape_material_mu` keeps a
        single coefficient for such shapes; an explicit value is checked against the final ``mu`` there."""
        self.shape_material_mu_torsional: list[float] = []
        """Torsional friction coefficients accumulated for :attr:`Model.shape_material_mu_torsional`."""
        self.shape_material_mu_rolling: list[float] = []
        """Rolling friction coefficients accumulated for :attr:`Model.shape_material_mu_rolling`."""
        self.shape_material_friction_mode: list[int] = []
        """Friction modes accumulated for :attr:`Model.shape_material_friction_mode`."""
        self.shape_material_kh: list[float] = []
        """Hydroelastic stiffness values accumulated for :attr:`Model.shape_material_kh`."""
        self.shape_gap: list[float] = []
        """Contact gaps [m] accumulated for :attr:`Model.shape_gap`."""
        self.shape_collision_group: list[int] = []
        """Collision groups accumulated for :attr:`Model.shape_collision_group`."""
        self.shape_collision_radius: list[float] = []
        """Broadphase collision radii [m] accumulated for :attr:`Model.shape_collision_radius`."""
        self.shape_world: list[int] = []
        """World indices accumulated for :attr:`Model.shape_world`."""
        self.shape_sdf_narrow_band_range: list[tuple[float, float]] = []
        """Per-shape SDF narrow-band ranges retained until :meth:`finalize <ModelBuilder.finalize>` generates
        SDF data."""
        self.shape_sdf_target_voxel_size: list[float | None] = []
        """Per-shape target SDF voxel sizes retained until :meth:`finalize <ModelBuilder.finalize>`."""
        self.shape_sdf_max_resolution: list[int | None] = []
        """Per-shape SDF maximum resolutions retained until :meth:`finalize <ModelBuilder.finalize>`."""
        self.shape_force_sdf: list[bool] = []
        """Per-shape :attr:`ShapeConfig.force_sdf` flags retained until :meth:`finalize <ModelBuilder.finalize>`."""
        self.shape_sdf_texture_format: list[str] = []
        """Per-shape SDF texture format retained until :meth:`finalize <ModelBuilder.finalize>`."""
        self.shape_sdf_padding: list[float | None] = []
        """Per-shape SDF generation margins [m] retained until :meth:`finalize <ModelBuilder.finalize>`.
        When ``None``, :attr:`shape_gap` is used for primitive texture SDF generation."""
        self.shape_collision_filter_parent: list[bool] = []
        """Per-shape :attr:`ShapeConfig.collision_filter_parent` flags. Builder-only: a shape that opted out
        takes no part in parent-child collision filtering."""
        # Mesh SDF storage (texture SDF arrays created at finalize)

        # filtering to ignore certain collision pairs
        self._shape_collision_filter_pairs: _BuilderShapeCollisionFilterPairs | list[tuple[int, int]] = (
            _BuilderShapeCollisionFilterPairs()
        )
        self._merge_filter_template: tuple[list[tuple[int, int]], int, tuple[tuple[int, int], ...]] | None = None
        """Cache backing :meth:`_materialized_filter_template`, as ``(source, length, template)``."""
        self._custom_schema_epoch: int = 0
        """Bumped whenever the custom attribute/frequency registry changes; keys the merge-validation cache."""

        # particle-body attachments
        self.attachment_particle_body_body: list[int] = []
        """Rigid body indices accumulated for :attr:`Model.attachment_particle_body_body`."""
        self.attachment_particle_body_particle: list[int] = []
        """Particle indices accumulated for :attr:`Model.attachment_particle_body_particle`."""
        self.attachment_particle_body_body_point: list[Vec3] = []
        """Body-local attachment points [m] accumulated for :attr:`Model.attachment_particle_body_body_point`."""
        self.attachment_particle_body_stiffness: list[float] = []
        """Attachment stiffness values [N/m] accumulated for :attr:`Model.attachment_particle_body_stiffness`."""
        self.attachment_particle_body_damping: list[float] = []
        """Attachment damping values [N·s/m] accumulated for :attr:`Model.attachment_particle_body_damping`."""
        self.attachment_particle_body_enabled: list[bool] = []
        """Attachment enabled states accumulated for :attr:`Model.attachment_particle_body_enabled`."""
        self.attachment_particle_body_world: list[int] = []
        """World indices accumulated for :attr:`Model.attachment_particle_body_world`."""

        # springs
        self.spring_indices: list[int] = []
        """Spring particle index pairs accumulated for :attr:`Model.spring_indices`."""
        self.spring_rest_length: list[float] = []
        """Spring rest lengths [m] accumulated for :attr:`Model.spring_rest_length`."""
        self.spring_stiffness: list[float] = []
        """Spring stiffness values [N/m] accumulated for :attr:`Model.spring_stiffness`."""
        self.spring_damping: list[float] = []
        """Spring damping values accumulated for :attr:`Model.spring_damping`."""
        self.spring_control: list[float] = []
        """Spring control activations accumulated for :attr:`Model.spring_control`."""

        # cameras
        self.camera_label: list[str] = []
        """Labels accumulated for :attr:`Model.camera_label`."""
        self.camera_world: list[int] = []
        """World indices accumulated for :attr:`Model.camera_world`."""
        self.camera_body: list[int] = []
        """Parent body indices accumulated for :attr:`Model.camera_body`."""
        self.camera_transform: list[Transform] = []
        """Camera mount transforms accumulated for :attr:`Model.camera_transform`."""
        self.camera_lens_type: list[CameraLensType] = []
        """Lens types accumulated for :attr:`Model.camera_lens_type`."""
        self.camera_focal_length: list[float] = []
        """Focal lengths [m] accumulated for :attr:`Model.camera_focal_length`."""
        self.camera_aperture: list[tuple[float, float]] = []
        """Apertures [m] accumulated for :attr:`Model.camera_aperture`."""
        self.camera_aperture_offset: list[tuple[float, float]] = []
        """Aperture offsets [m] accumulated for :attr:`Model.camera_aperture_offset`."""
        self.camera_clipping_range: list[tuple[float, float]] = []
        """Clip ranges [m] accumulated for :attr:`Model.camera_clipping_range`."""
        self.camera_pixel_aspect_ratio: list[float] = []
        """Pixel aspect ratios accumulated for :attr:`Model.camera_pixel_aspect_ratio`."""
        # lights
        self.light_label: list[str] = []
        """Labels accumulated for :attr:`Model.light_label`."""
        self.light_world: list[int] = []
        """World indices accumulated for :attr:`Model.light_world`."""
        self.light_body: list[int] = []
        """Parent body indices accumulated for :attr:`Model.light_body`."""
        self.light_transform: list[Transform] = []
        """Light mount transforms accumulated for :attr:`Model.light_transform`."""
        self.light_type: list[LightType] = []
        """Light types accumulated for :attr:`Model.light_type`."""
        self.light_color: list[tuple[float, float, float]] = []
        """Linear RGB colors accumulated for :attr:`Model.light_color`."""
        self.light_intensity: list[float] = []
        """Intensities accumulated for :attr:`Model.light_intensity`."""
        self.light_attenuation: list[tuple[float, float, float]] = []
        """Distance falloff coefficients accumulated for :attr:`Model.light_attenuation`."""
        self.light_cone_angle: list[float] = []
        """Spot cone half-angles [rad] accumulated for :attr:`Model.light_cone_angle`."""
        self.light_cone_softness: list[float] = []
        """Spot cone softness values accumulated for :attr:`Model.light_cone_softness`."""
        self.light_focus: list[float] = []
        """Spot focus exponents accumulated for :attr:`Model.light_focus`."""
        self.light_cast_shadow: list[bool] = []
        """Shadow flags accumulated for :attr:`Model.light_cast_shadow`."""
        self.light_enabled: list[bool] = []
        """Enabled flags accumulated for :attr:`Model.light_enabled`."""

        # tendons (cable-driven mechanisms)
        self.tendon_label: list[str] = []
        """Names of authored tendon routes."""
        self.tendon_world: list[int] = []
        """Owning world of each tendon route."""
        self.tendon_start: list[int] = []
        """Start index into guide arrays for each tendon."""
        self.tendon_guide_body: list[int] = []
        """Body index for each tendon guide."""
        self.tendon_guide_type: list[int] = []
        """Guide type (TendonGuideType enum) for each tendon guide."""
        self.tendon_guide_radius: list[float] = []
        """Contact radius [m] for each tendon guide."""
        self.tendon_guide_orientation: list[int] = []
        """Winding direction (+1/-1) for each tendon guide."""
        self.tendon_guide_mu: list[float] = []
        """Friction coefficient at each tendon guide."""
        self.tendon_guide_flags: list[int] = []
        """Routing flags for each tendon guide."""
        self.tendon_guide_offset: list[tuple[float, float, float]] = []
        """Local-frame offset of the cable plane center on each body [m]."""
        self.tendon_guide_axis: list[tuple[float, float, float]] = []
        """Local-frame normal of the cable plane on each body."""
        self.tendon_segment_compliance: list[float] = []
        """Compliance [m/N] for each tendon segment."""
        self.tendon_segment_damping: list[float] = []
        """Damping coefficient [N·s/m] for each tendon segment."""
        self.tendon_segment_rest_length: list[float] = []
        """Initial rest length [m] for each tendon segment."""

        # triangles
        self.tri_indices: list[tuple[int, int, int]] = []
        """Triangle connectivity accumulated for :attr:`Model.tri_indices`."""
        self.tri_poses: list[Mat22] = []
        """Triangle rest-pose 2x2 matrices accumulated for :attr:`Model.tri_poses`."""
        self.tri_activations: list[float] = []
        """Triangle activations accumulated for :attr:`Model.tri_activations`."""
        self.tri_materials: list[tuple[float, float, float, float, float]] = []
        """Triangle material rows accumulated for :attr:`Model.tri_materials`."""
        self.tri_areas: list[float] = []
        """Triangle rest areas [m^2] accumulated for :attr:`Model.tri_areas`."""
        self.tri_color: list[Vec3] = []
        """Triangle surface display colors accumulated for :attr:`Model.tri_color`."""
        self.tri_opacity: list[float] = []
        """Triangle surface display opacities accumulated for :attr:`Model.tri_opacity`."""

        # edges (bending)
        self.edge_indices: list[tuple[int, int, int, int]] = []
        """Bending-edge connectivity accumulated for :attr:`Model.edge_indices`."""
        self.edge_rest_angle: list[float] = []
        """Edge rest angles [rad] accumulated for :attr:`Model.edge_rest_angle`."""
        self.edge_rest_length: list[float] = []
        """Edge rest lengths [m] accumulated for :attr:`Model.edge_rest_length`."""
        self.edge_bending_properties: list[tuple[float, float]] = []
        """Bending stiffness/damping rows accumulated for :attr:`Model.edge_bending_properties`."""

        # tetrahedra
        self.tet_indices: list[tuple[int, int, int, int]] = []
        """Tetrahedral connectivity accumulated for :attr:`Model.tet_indices`."""
        self.tet_poses: list[Mat33] = []
        """Tetrahedral rest-pose 3x3 matrices accumulated for :attr:`Model.tet_poses`."""
        self.tet_activations: list[float] = []
        """Tetrahedral activations accumulated for :attr:`Model.tet_activations`."""
        self.tet_materials: list[tuple[float, float, float]] = []
        """Tetrahedral material rows accumulated for :attr:`Model.tet_materials`."""

        self._deformable_visual_meshes: list[dict] = []

        # muscles
        self.muscle_start: list[int] = []
        """Muscle waypoint start indices accumulated for :attr:`Model.muscle_start`.

        .. deprecated:: 1.9
            Legacy muscles are deprecated; see :meth:`add_muscle`.
        """
        self.muscle_params: list[tuple[float, float, float, float, float]] = []
        """Muscle parameter rows accumulated for :attr:`Model.muscle_params`.

        .. deprecated:: 1.9
            Legacy muscles are deprecated; see :meth:`add_muscle`.
        """
        self.muscle_activations: list[float] = []
        """Muscle activations accumulated for :attr:`Model.muscle_activations`.

        .. deprecated:: 1.9
            Legacy muscles are deprecated; see :meth:`add_muscle`.
        """
        self.muscle_bodies: list[int] = []
        """Muscle waypoint body indices accumulated for :attr:`Model.muscle_bodies`.

        .. deprecated:: 1.9
            Legacy muscles are deprecated; see :meth:`add_muscle`.
        """
        self.muscle_points: list[Vec3] = []
        """Muscle waypoint local offsets accumulated for :attr:`Model.muscle_points`.

        .. deprecated:: 1.9
            Legacy muscles are deprecated; see :meth:`add_muscle`.
        """

        # rigid bodies
        self.body_mass: list[float] = []
        """Body masses [kg] accumulated for :attr:`Model.body_mass`."""
        self.body_inertia: list[Mat33] = []
        """Body inertia tensors accumulated for :attr:`Model.body_inertia`."""
        self.body_inv_mass: list[float] = []
        """Inverse body masses accumulated for :attr:`Model.body_inv_mass`."""
        self.body_inv_inertia: list[Mat33] = []
        """Inverse body inertia tensors accumulated for :attr:`Model.body_inv_inertia`."""
        self.body_com: list[Vec3] = []
        """Body centers of mass [m] accumulated for :attr:`Model.body_com`."""
        self.body_q: list[Transform] = []
        """Body poses accumulated for :attr:`Model.body_q`."""
        self.body_qd: list[Vec6] = []
        """Body spatial velocities accumulated for :attr:`Model.body_qd`."""
        self.body_label: list[str] = []
        """Body labels accumulated for :attr:`Model.body_label`."""
        self.body_lock_inertia: list[bool] = []
        """Per-body inertia-lock flags retained while composing bodies in the builder."""
        self.body_flags: list[int] = []
        """Body flags accumulated for :attr:`Model.body_flags`."""
        self.body_shapes: dict[int, list[int]] = {-1: []}
        """Mapping from body index to attached shape indices, finalized into :attr:`Model.body_shapes`."""
        self._body_variants: dict[int, _BodyVariants] = {}
        """Shape variants by body index, declared with :meth:`add_body_variants`."""
        self.body_world: list[int] = []
        """World indices accumulated for :attr:`Model.body_world`."""
        self.body_color_groups: list[Any] = []
        """Rigid-body color groups accumulated for :attr:`Model.body_color_groups`."""

        # rigid joints
        self.joint_parent: list[int] = []
        """Parent body indices accumulated for :attr:`Model.joint_parent`."""
        self.joint_parents: dict[int, list[tuple[int, int]]] = {}
        """Mapping from child body index to ``(parent_body, joint_idx)`` pairs (one per joint, no dedup)."""
        self.joint_children: dict[int, list[tuple[int, int]]] = {}
        """Mapping from parent body index to ``(child_body, joint_idx)`` pairs (one per joint, no dedup)."""
        self.joint_child: list[int] = []
        """Child body indices accumulated for :attr:`Model.joint_child`."""
        self.joint_axis: list[Vec3] = []
        """Joint axes accumulated for :attr:`Model.joint_axis`."""
        self.joint_X_p: list[Transform] = []
        """Parent-frame joint transforms accumulated for :attr:`Model.joint_X_p`."""
        self.joint_X_c: list[Transform] = []
        """Child-frame joint transforms accumulated for :attr:`Model.joint_X_c`."""
        self.joint_q: list[float] = []
        """Joint coordinates accumulated for :attr:`Model.joint_q`."""
        self.joint_qd: list[float] = []
        """Joint velocities accumulated for :attr:`Model.joint_qd`."""
        self.joint_cts: list[float] = []
        """Per-joint constraint placeholders used to derive finalized joint-constraint counts."""
        self.joint_f: list[float] = []
        """Joint forces accumulated for :attr:`Model.joint_f`."""
        self.joint_act: list[float] = []
        """Joint actuation inputs accumulated for :attr:`Model.joint_act`."""

        self.joint_type: list[int] = []
        """Joint type ids accumulated for :attr:`Model.joint_type`."""
        self.joint_label: list[str] = []
        """Joint labels accumulated for :attr:`Model.joint_label`."""
        self.joint_armature: list[float] = []
        """Joint armature values accumulated for :attr:`Model.joint_armature`."""
        self.joint_target_mode: list[int] = []
        """Joint target modes accumulated for :attr:`Model.joint_target_mode`."""
        self.joint_target_ke: list[float] = []
        """Joint target stiffness values accumulated for :attr:`Model.joint_target_ke`."""
        self.joint_target_kd: list[float] = []
        """Joint target damping values accumulated for :attr:`Model.joint_target_kd`."""
        self.joint_stiffness: list[float] = []
        """Passive spring stiffness accumulated for :attr:`Model.joint_stiffness`."""
        # Builder-only authorship distinguishes explicit zero from legacy defaults.
        self._joint_rest_q_authored: list[bool] = []
        self.joint_rest_q: list[float] = []
        """Spring rest configurations in joint coordinate layout, for :attr:`Model.joint_rest_q`."""
        self.joint_damping: list[float] = []
        """Passive velocity damping values accumulated for :attr:`Model.joint_damping`."""
        self.joint_limit_lower: list[float] = []
        """Lower joint limits accumulated for :attr:`Model.joint_limit_lower`."""
        self.joint_limit_upper: list[float] = []
        """Upper joint limits accumulated for :attr:`Model.joint_limit_upper`."""
        self.joint_limit_ke: list[float] = []
        """Joint limit stiffness values accumulated for :attr:`Model.joint_limit_ke`."""
        self.joint_limit_kd: list[float] = []
        """Joint limit damping values accumulated for :attr:`Model.joint_limit_kd`."""
        self.joint_target_q: list[float] = []
        """Joint position targets in :attr:`joint_q` (coord) layout, accumulated for :attr:`Model.joint_target_q`."""
        self.joint_target_qd: list[float] = []
        """Joint velocity targets per DOF, accumulated for :attr:`Model.joint_target_qd`."""
        self.joint_effort_limit: list[float] = []
        """Joint effort limits accumulated for :attr:`Model.joint_effort_limit`."""
        self.joint_velocity_limit: list[float] = []
        """Joint velocity limits accumulated for :attr:`Model.joint_velocity_limit`."""
        self.joint_friction: list[float] = []
        """Joint friction values accumulated for :attr:`Model.joint_friction`."""

        self.joint_enabled: list[bool] = []
        """Joint enabled flags accumulated for :attr:`Model.joint_enabled`."""

        self.joint_collision_filter_parent: list[bool] = []
        """Per-joint resolved ``collision_filter_parent`` flag. Builder-only."""

        self.joint_q_start: list[int] = []
        """Joint coordinate start indices accumulated for :attr:`Model.joint_q_start`."""
        self.joint_qd_start: list[int] = []
        """Joint DoF start indices accumulated for :attr:`Model.joint_qd_start`."""
        self.joint_cts_start: list[int] = []
        """Joint-constraint start indices retained while building per-joint constraint data."""
        self.joint_dof_dim: list[tuple[int, int]] = []
        """Per-joint linear/angular DoF dimensions accumulated for :attr:`Model.joint_dof_dim`."""
        self.joint_world: list[int] = []
        """World indices accumulated for :attr:`Model.joint_world`."""
        self.joint_articulation: list[int] = []
        """Articulation indices accumulated for :attr:`Model.joint_articulation`."""
        self.joint_mimic_joint: list[int] = []
        """Reference joint indices accumulated for :attr:`Model.joint_mimic_joint`."""
        self.joint_mimic_coeffs: list[Vec2] = []
        """Mimic offset and multiplier pairs accumulated for :attr:`Model.joint_mimic_coeffs`."""

        self.articulation_start: list[int] = []
        """Articulation start indices accumulated for :attr:`Model.articulation_start`."""
        self.articulation_end: list[int] = []
        """Exclusive end indices of regular tree joints accumulated for :attr:`Model.articulation_end`."""
        self.articulation_label: list[str] = []
        """Articulation labels accumulated for :attr:`Model.articulation_label`."""
        self.articulation_world: list[int] = []
        """World indices accumulated for :attr:`Model.articulation_world`."""

        # Public labels and worlds mirror articulation_label/articulation_world.
        # Applications may edit labels; the builder assigns worlds during construction
        # and cloning. Private [start, end) ranges locate simulation data in builder
        # arrays: rod-backed curves use bodies/joints, triangle surfaces use
        # particles/triangles/edges, tetrahedral volumes use particles/tets, and
        # point sets use particles only.
        self.curve_label: list[str] = []
        """Labels of rod-backed deformable objects, aligned with :attr:`curve_world`.

        Native :meth:`add_rod` calls each append one entry.
        USD cable imports record one entry per simulation prim, except that curves
        welded into a graph share one entry for the complete graph. A prim containing
        several disconnected curves also has one entry. See :ref:`deformable-objects`
        for graph labels and builder-time identity updates.

        .. experimental::

           Builder-time deformable object identities may change without notice.
        """
        self.curve_world: list[int] = []
        """World index corresponding to each entry in :attr:`curve_label`.

        Assigned by the builder during construction and cloning. Do not edit this list;
        use the world-assignment methods described in :ref:`deformable-objects`.

        .. experimental::

           Builder-time deformable object identities may change without notice.
        """
        self._curve_body_start: list[int] = []
        """Inclusive body-range start of each deformable curve."""
        self._curve_body_end: list[int] = []
        """Exclusive body-range end of each deformable curve."""
        self._curve_joint_start: list[int] = []
        """Inclusive joint-range start of each deformable curve."""
        self._curve_joint_end: list[int] = []
        """Exclusive joint-range end of each deformable curve."""
        self._curve_object_recording_suppressed: int = 0
        """Nesting depth for private deformable-curve recording suppression."""

        self.surface_label: list[str] = []
        """Labels of deformable objects represented by triangle surfaces, aligned with :attr:`surface_world`.

        :meth:`add_cloth_mesh` and :meth:`add_cloth_grid` each record one cloth.
        USD cloth imports record one entry per simulation prim.
        See :ref:`deformable-objects` for builder-time identity updates.

        .. experimental::

           Builder-time deformable object identities may change without notice.
        """
        self.surface_world: list[int] = []
        """World index corresponding to each entry in :attr:`surface_label`.

        Assigned by the builder during construction and cloning. Do not edit this list;
        use the world-assignment methods described in :ref:`deformable-objects`.

        .. experimental::

           Builder-time deformable object identities may change without notice.
        """
        self._surface_particle_start: list[int] = []
        """Inclusive particle-range start of each deformable surface."""
        self._surface_particle_end: list[int] = []
        """Exclusive particle-range end of each deformable surface."""
        self._surface_tri_start: list[int] = []
        """Inclusive triangle-range start of each deformable surface."""
        self._surface_tri_end: list[int] = []
        """Exclusive triangle-range end of each deformable surface."""
        self._surface_edge_start: list[int] = []
        """Inclusive edge-range start of each deformable surface."""
        self._surface_edge_end: list[int] = []
        """Exclusive edge-range end of each deformable surface."""

        self.volume_label: list[str] = []
        """Labels of deformable objects represented by tetrahedral volumes, aligned with :attr:`volume_world`.

        :meth:`add_soft_mesh` and :meth:`add_soft_grid` each record one soft body.
        USD volume imports record one entry per simulation prim.
        See :ref:`deformable-objects` for builder-time identity updates.

        .. experimental::

           Builder-time deformable object identities may change without notice.
        """
        self.volume_world: list[int] = []
        """World index corresponding to each entry in :attr:`volume_label`.

        Assigned by the builder during construction and cloning. Do not edit this list;
        use the world-assignment methods described in :ref:`deformable-objects`.

        .. experimental::

           Builder-time deformable object identities may change without notice.
        """
        self._volume_particle_start: list[int] = []
        """Inclusive particle-range start of each deformable volume."""
        self._volume_particle_end: list[int] = []
        """Exclusive particle-range end of each deformable volume."""
        self._volume_tet_start: list[int] = []
        """Inclusive tetrahedron-range start of each deformable volume."""
        self._volume_tet_end: list[int] = []
        """Exclusive tetrahedron-range end of each deformable volume."""

        self.point_set_label: list[str] = []
        """Labels of particle-only deformable objects, aligned with :attr:`point_set_world`.

        :meth:`add_particle_grid` records one point set per call, and
        :meth:`add_particles` records one when it receives a ``label``.
        USD imports record one entry per simulation ``Points`` prim.
        See :ref:`deformable-objects` for builder-time identity updates.

        .. experimental::

           Builder-time deformable object identities may change without notice.
        """
        self.point_set_world: list[int] = []
        """World index corresponding to each entry in :attr:`point_set_label`.

        Assigned by the builder during construction and cloning. Do not edit this list;
        use the world-assignment methods described in :ref:`deformable-objects`.

        .. experimental::

           Builder-time deformable object identities may change without notice.
        """
        self._point_set_particle_start: list[int] = []
        """Inclusive particle-range start of each deformable point set."""
        self._point_set_particle_end: list[int] = []
        """Exclusive particle-range end of each deformable point set."""

        self.joint_dof_count: int = 0
        """Total joint DoF count propagated to :attr:`Model.joint_dof_count`."""
        self.joint_coord_count: int = 0
        """Total joint coordinate count propagated to :attr:`Model.joint_coord_count`."""
        self.joint_constraint_count: int = 0
        """Total joint constraint count propagated to :attr:`Model.joint_constraint_count`."""
        self.actuator_count: int = 0
        """Total actuator count propagated to :attr:`Model.actuator_count`."""

        self._current_world: int = -1
        """Internal world context backing the read-only :attr:`current_world` property."""

        self.up_axis: Axis = Axis.from_any(up_axis)
        """Up axis used by geometry helpers and for resolving default gravity."""
        self._gravity: wp.vec3 | None = None
        """Explicit global/default gravity; ``None`` means -9.81 along the current :attr:`up_axis`."""
        if gravity is not None:
            self._set_gravity(gravity)

        self.world_gravity: list[Vec3] = []
        """Per-world gravity vectors [m/s^2] retained until :meth:`finalize <ModelBuilder.finalize>` populates
        :attr:`Model.gravity`."""

        self.rigid_gap: float = 0.1
        """Default rigid contact gap [m] applied when adding a shape whose
        ``ModelBuilder.ShapeConfig.gap`` is ``None``. The resolved per-shape values are later
        propagated to :attr:`Model.shape_gap`."""

        self.num_rigid_contacts_per_world: int | None = None
        """Optional per-world rigid-contact allocation budget used to set :attr:`Model.rigid_contact_max`."""

        # per-world entity start indices
        self.particle_world_start: list[int] = []
        """Per-world particle starts accumulated for :attr:`Model.particle_world_start`."""
        self.body_world_start: list[int] = []
        """Per-world body starts accumulated for :attr:`Model.body_world_start`."""
        self.shape_world_start: list[int] = []
        """Per-world shape starts accumulated for :attr:`Model.shape_world_start`."""
        self.joint_world_start: list[int] = []
        """Per-world joint starts accumulated for :attr:`Model.joint_world_start`."""
        self.articulation_world_start: list[int] = []
        """Per-world articulation starts accumulated for :attr:`Model.articulation_world_start`."""
        self._equality_constraint_world_start: list[int] = []
        """Per-world equality-constraint starts accumulated for ``model.mujoco.equality_constraint_world_start``."""
        self.joint_dof_world_start: list[int] = []
        """Per-world joint DoF starts accumulated for :attr:`Model.joint_dof_world_start`."""
        self.joint_coord_world_start: list[int] = []
        """Per-world joint-coordinate starts accumulated for :attr:`Model.joint_coord_world_start`."""
        self.joint_constraint_world_start: list[int] = []
        """Per-world joint-constraint starts accumulated for :attr:`Model.joint_constraint_world_start`."""

        # Custom attributes (user-defined per-frequency arrays)
        self.custom_attributes: dict[str, ModelBuilder.CustomAttribute] = {}
        """Registered custom attributes to materialize during :meth:`finalize <ModelBuilder.finalize>`."""
        self._custom_world_reference_attribute_keys: dict[str, list[str]] = {}
        """Custom-frequency world-reference attribute keys grouped by frequency."""
        self._custom_attribute_model_finalizers: dict[
            str, Callable[[ModelBuilder, Model, ModelBuilder.CustomAttribute], None]
        ] = {}
        # Registered custom frequencies (must be registered before adding attributes with that frequency)
        self.custom_frequencies: dict[str, ModelBuilder.CustomFrequency] = {}
        """Registered custom string frequencies keyed by ``namespace:name`` or bare name."""
        # Incrementally maintained counts for custom string frequencies
        self._custom_frequency_counts: dict[str, int] = {}
        """Running counts for custom string frequencies used to size custom attribute arrays."""
        self._custom_frequency_owner_resolved_counts: dict[str, int] = {}
        """Row counts covered by the latest custom-frequency owner resolution."""
        self._placement_filled_attribute_keys: set[str] = set()
        """Custom attributes a placed copy extended past their authored rows; :meth:`finalize` accepts them short."""

        self._actuator_entries: dict[tuple, ModelBuilder._ActuatorEntry] = {}
        """Actuator entry groups accumulated from :meth:`add_actuator`, keyed by control class and shared params."""
        self._power_supply_entries: dict[type, ModelBuilder._PowerSupplyEntry] = {}
        """Power supply entry groups accumulated from :meth:`add_power_supply`, keyed by power supply class."""

        # Equality constraints are canonical MuJoCo custom attributes and must be available
        # independently of SolverMuJoCo. Lazy import avoids a module-level solver dependency.
        from ..solvers.mujoco.equality import _register_equality_constraint_attributes  # noqa: PLC0415

        _register_equality_constraint_attributes(self)

        self._array_backed_attributes: dict[str, _ArrayBackedAttribute] = {}
        """Array-backed attributes and their list-materialization descriptors."""

        self._raw_array_access_active = False
        """Whether an internal operation is consuming raw array-backed attributes."""

    def __setattr__(self, name: str, value: Any) -> None:
        # assign an attribute, invalidating any array-backed attribute
        if name in _ARRAY_BACKED_ATTRIBUTE_DTYPES:
            attributes = object.__getattribute__(self, "__dict__").get("_array_backed_attributes")
            if attributes is not None:
                attributes.pop(name, None)
        object.__setattr__(self, name, value)

    def _set_array_backed_attribute(self, name: str, value: np.ndarray, descriptor: _ArrayBackedListDescriptor) -> None:
        """Store an attribute as an array that materializes as a list on ordinary access."""
        self._array_backed_attributes[name] = (value, descriptor)
        self.__dict__.pop(name, None)

    @contextmanager
    def _raw_array_access(self):
        """Temporarily expose array-backed attributes as raw arrays."""
        previous_value = self._raw_array_access_active
        self._raw_array_access_active = True
        try:
            yield
        finally:
            self._raw_array_access_active = previous_value

    def _eq_attr(self, name: str) -> ModelBuilder.CustomAttribute:
        """Return the per-equality-constraint :class:`CustomAttribute` for the bare ``name`` (no ``mujoco:`` prefix)."""
        return self.custom_attributes[f"mujoco:{name}"]

    def _eq_values_raw(self, name: str) -> list[Any]:
        """Backing values list for equality field ``name`` (no default-filling); empty list if unset.

        Internal callers (``finalize`` validation/collapse) read this instead of :meth:`_eq_list`
        to avoid materializing a dense, default-filled copy of every equality row up front.
        """
        return self._eq_attr(name).values or []

    def _eq_list(self, name: str) -> list[Any]:
        """Dense list of equality-constraint ``name`` values, default-filled to match :meth:`finalize`."""
        attr = self._eq_attr(name)
        count = self._equality_constraint_count
        if not attr.values:
            return [attr.default] * count
        return [
            (attr.values[i] if i < len(attr.values) and attr.values[i] is not None else attr.default)
            for i in range(count)
        ]

    @property
    def _equality_constraint_count(self) -> int:
        """Number of equality constraints added to this builder (from the ``mujoco:equality_constraint`` counter)."""
        return self._custom_frequency_counts.get("mujoco:equality_constraint", 0)

    @property
    def camera_count(self) -> int:
        """Number of declared cameras."""
        return len(self.camera_label)

    @property
    def light_count(self) -> int:
        """Number of declared lights."""
        return len(self.light_label)

    @property
    def tendon_count(self) -> int:
        """Number of authored tendon routes."""
        return len(self.tendon_start)

    @property
    def tendon_guide_count(self) -> int:
        """Number of guides across all tendon routes."""
        return len(self.tendon_guide_body)

    @property
    def tendon_segment_count(self) -> int:
        """Number of incoming straight spans across all tendon routes."""
        return len(self.tendon_segment_rest_length)

    @property
    def shape_collision_filter_pairs(self) -> list[tuple[int, int]]:
        """Shape collision filter pairs accumulated for :attr:`Model.shape_collision_filter_pairs`."""
        if isinstance(self._shape_collision_filter_pairs, _BuilderShapeCollisionFilterPairs):
            self._shape_collision_filter_pairs = list(self._shape_collision_filter_pairs)
        return self._shape_collision_filter_pairs

    @shape_collision_filter_pairs.setter
    def shape_collision_filter_pairs(self, pairs: list[tuple[int, int]]) -> None:
        self._shape_collision_filter_pairs = pairs

    def _materialized_filter_template(self) -> tuple[tuple[int, int], ...]:
        """This builder's filter pairs as one tuple, stable across repeated merges.

        Merging a source builder world-by-world (one :meth:`add_builder` per world) must
        hand out the *same* tuple object every time: the collision-filter and
        contact-pair template caches in :meth:`finalize` are keyed by object identity, so
        a freshly built tuple per world silently disables them and makes finalization
        scale with world count instead of with the number of distinct sources.
        """
        pairs = self._shape_collision_filter_pairs
        if isinstance(pairs, _BuilderShapeCollisionFilterPairs):
            return pairs.template_pairs()
        cached = self._merge_filter_template
        if cached is not None and cached[0] is pairs and cached[1] == len(pairs):
            return cached[2]
        template = tuple(pairs)
        self._merge_filter_template = (pairs, len(pairs), template)
        return template

    def add_shape_collision_filter_pair(self, shape_a: int, shape_b: int) -> None:
        """Add a collision filter pair in canonical order.

        Args:
            shape_a: First shape index
            shape_b: Second shape index
        """
        self._shape_collision_filter_pairs.append((min(shape_a, shape_b), max(shape_a, shape_b)))

    @staticmethod
    def _default_filter_parent(joint_type: JointType, parent: int) -> bool:
        """Default ``collision_filter_parent``: ``False`` for non-fixed joints to world; ``True`` otherwise."""
        if parent == -1:
            return joint_type == JointType.FIXED
        return True

    def _shape_filters_parent(self, shape: int, world: int = -1) -> bool:
        """Whether a colliding shape participates in parent filtering in the given world."""
        return (
            bool(self.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES)
            and self.shape_collision_filter_parent[shape]
            and (world < 0 or self.shape_world[shape] in (-1, world))
        )

    def _world_filter_shapes(self, world: int, *, static: bool) -> list[int]:
        """Return participating static or world-joint child shapes visible to an incoming copy.

        A shape is visible if its world matches the copy's world or either world is global (``-1``).
        """
        roots = self.joint_children.get(-1, ())
        candidates = self.body_shapes[-1] if static else roots
        if not candidates:
            return []
        shape_world = self.shape_world
        if world >= 0 and len(shape_world) and 0 <= shape_world[-1] < world:
            # Fresh world, no global tail: only the global prefix can pair. Avoid walking
            # roots/static shapes from every previous add_world() to find that small prefix.
            if shape_world[0] >= 0:
                return []
            stop = bisect_left(shape_world, 0)
            if stop < len(candidates):
                result = []
                for shape in range(stop):
                    body = self.shape_body[shape]
                    if (body == -1) != static or not self._shape_filters_parent(shape):
                        continue
                    if static or any(
                        p == -1 and self.joint_collision_filter_parent[j] for p, j in self.joint_parents.get(body, ())
                    ):
                        result.append(shape)
                return result
        bodies = (-1,) if static else (b for b, j in roots if self.joint_collision_filter_parent[j])
        return [s for b in bodies for s in self.body_shapes[b] if self._shape_filters_parent(s, world)]

    @staticmethod
    def _custom_attribute_specs_match(existing: CustomAttribute, incoming: CustomAttribute) -> bool:
        return (
            existing.frequency == incoming.frequency
            and existing.dtype == incoming.dtype
            and existing.assignment == incoming.assignment
            and existing.namespace == incoming.namespace
            and Model._normalize_attribute_reference(existing.references)
            == Model._normalize_attribute_reference(incoming.references)
            and existing.reference_value_transformer is incoming.reference_value_transformer
            # A declaration without notify flags is compatible with any flags.
            and (
                existing.notify_flags is None
                or incoming.notify_flags is None
                or existing.notify_flags == incoming.notify_flags
            )
        )

    def _adopt_custom_attribute_notify_flags(self, existing: CustomAttribute, incoming: CustomAttribute) -> None:
        """Keep the notify flags of a matching redeclaration when ``existing`` declares none."""
        if existing.notify_flags is None and incoming.notify_flags is not None:
            existing.notify_flags = incoming.notify_flags
            self._custom_schema_epoch += 1

    @staticmethod
    def _custom_frequency_specs_match(existing: CustomFrequency, incoming: CustomFrequency) -> bool:
        return (
            existing.usd_prim_filter is incoming.usd_prim_filter
            and existing.usd_entry_expander is incoming.usd_entry_expander
            and existing.articulation_owner_attribute == incoming.articulation_owner_attribute
            and existing.articulation_owner_resolver is incoming.articulation_owner_resolver
            and existing.label_attribute == incoming.label_attribute
        )

    def add_custom_attribute(self, attribute: CustomAttribute) -> None:
        """
        Define a custom per-entity attribute to be added to the Model.
        See :ref:`custom_attributes` for more information.

        For attributes with custom string frequencies (not enum frequencies like BODY, SHAPE, etc.),
        the frequency must be registered first via :meth:`add_custom_frequency`. This ensures
        explicit declaration of custom entity types and enables USD parsing support.

        Args:
            attribute: The custom attribute to add.

        Raises:
            ValueError: If the attribute key already exists with incompatible specification,
                if the attribute uses a custom string frequency that hasn't been registered,
                if the attribute uses a contact frequency (reserved for solver observables),
                if it declares ``notify_flags`` without being assigned to the model,
                or if ``usd_attribute_name`` is ``"*"`` without a ``usd_value_transformer``.

        Example:

            .. doctest::

                builder = newton.ModelBuilder()
                builder.add_custom_attribute(
                    newton.ModelBuilder.CustomAttribute(
                        name="my_attribute",
                        frequency=newton.Model.AttributeFrequency.BODY,
                        dtype=wp.float32,
                        default=20.0,
                        assignment=newton.Model.AttributeAssignment.MODEL,
                        namespace="my_namespace",
                    )
                )
                builder.add_body(custom_attributes={"my_namespace:my_attribute": 30.0})
                builder.add_body()  # we leave out the custom_attributes, so the attribute will use the default value 20.0
                model = builder.finalize()
                # the model has now a Model.AttributeNamespace object with the name "my_namespace"
                # and an attribute "my_attribute" that is a wp.array of shape (body_count, 1)
                # with the default value 20.0
                assert np.allclose(model.my_namespace.my_attribute.numpy(), [30.0, 20.0])
        """
        if attribute.frequency in (
            Model.AttributeFrequency.CONTACT,
            Model.AttributeFrequency.CONTACT_RIGID,
            Model.AttributeFrequency.CONTACT_SOFT,
        ):
            raise ValueError(
                "Contact frequencies are only supported by SolverBase.Observables, not builder custom attributes."
            )
        if attribute.notify_flags is not None and attribute.assignment != Model.AttributeAssignment.MODEL:
            raise ValueError(f"Custom attribute '{attribute.key}': only model-assigned attributes declare notify flags")
        key = attribute.key

        existing = self.custom_attributes.get(key)
        if existing:
            if not self._custom_attribute_specs_match(existing, attribute):
                raise ValueError(f"Custom attribute '{key}' already exists with incompatible spec")
            self._adopt_custom_attribute_notify_flags(existing, attribute)
            self._index_custom_world_reference_attribute(existing)
            return

        # Validate that custom frequencies are registered before use
        if attribute.is_custom_frequency:
            freq_key = attribute.frequency
            if freq_key not in self.custom_frequencies:
                raise ValueError(
                    f"Custom frequency '{freq_key}' is not registered. "
                    f"Please register it first using add_custom_frequency() before adding attributes with this frequency."
                )

        # Validate that wildcard USD attributes have a transformer
        if attribute.usd_attribute_name == "*" and attribute.usd_value_transformer is None:
            raise ValueError(
                f"Custom attribute '{key}' uses usd_attribute_name='*' but no usd_value_transformer is provided. "
                f"A wildcard USD attribute requires a usd_value_transformer to compute values from prim data."
            )

        self.custom_attributes[key] = attribute
        self._custom_schema_epoch += 1
        self._index_custom_world_reference_attribute(attribute)

    def _index_custom_world_reference_attribute(self, attribute: CustomAttribute) -> None:
        """Index a custom-frequency world reference for row insertion."""
        if (
            not attribute.is_custom_frequency
            or Model._normalize_attribute_reference(attribute.references) != Model.AttributeFrequency.WORLD
        ):
            return

        freq_key = attribute.frequency
        assert isinstance(freq_key, str), f"Custom frequency '{freq_key}' is not a string"
        keys = self._custom_world_reference_attribute_keys.setdefault(freq_key, [])
        if attribute.key not in keys:
            keys.append(attribute.key)

    def _add_custom_attribute_model_finalizer(
        self,
        key: str,
        finalizer: Callable[[ModelBuilder, Model, ModelBuilder.CustomAttribute], None],
    ) -> None:
        """Register a callback that finalizes a model custom attribute itself."""
        existing = self._custom_attribute_model_finalizers.get(key)
        if existing is not None and existing is not finalizer:
            raise ValueError(
                f"Custom attribute finalizer '{key}' is already registered with a different callback "
                f"({existing!r} != {finalizer!r})."
            )
        self._custom_attribute_model_finalizers[key] = finalizer

    def add_custom_frequency(self, frequency: CustomFrequency) -> None:
        """
        Register a custom frequency for the builder.

        Custom frequencies must be registered before assigning them to an attribute's
        :attr:`CustomAttribute.frequency` field.
        This enables explicit declaration of custom entity types and optionally provides USD
        parsing support via the ``usd_prim_filter`` callback.

        This method is idempotent: registering the same frequency multiple times is silently
        ignored (useful when loading multiple files that all register the same frequencies).

        Args:
            frequency: A :class:`CustomFrequency` object with full configuration.

        Example:

            .. code-block:: python

                # Full registration with USD parsing support
                builder.add_custom_frequency(
                    ModelBuilder.CustomFrequency(
                        name="actuator",
                        namespace="mujoco",
                        usd_prim_filter=is_actuator_prim,
                    )
                )
        """
        freq_obj = frequency

        freq_key = freq_obj.key
        self._custom_world_reference_attribute_keys.setdefault(freq_key, [])
        if freq_key in self.custom_frequencies:
            existing = self.custom_frequencies[freq_key]
            if not self._custom_frequency_specs_match(existing, freq_obj):
                raise ValueError(
                    f"Custom frequency '{freq_key}' is already registered with different callbacks or metadata."
                )
            # Already registered with equivalent callbacks - silently skip
            return

        self.custom_frequencies[freq_key] = freq_obj
        self._custom_schema_epoch += 1
        if freq_key not in self._custom_frequency_counts:
            self._custom_frequency_counts[freq_key] = 0

    def has_custom_attribute(self, key: str) -> bool:
        """Check if a custom attribute is defined."""
        return key in self.custom_attributes

    def get_custom_attributes_by_frequency(
        self, frequencies: Sequence[Model.AttributeFrequency | str]
    ) -> list[CustomAttribute]:
        """
        Get custom attributes by frequency.
        This is useful for processing custom attributes for different kinds of simulation objects.
        For example, you can get all the custom attributes for bodies, shapes, joints, etc.

        Args:
            frequencies: The frequencies to get custom attributes for.

        Returns:
            Custom attributes matching the requested frequencies.
        """
        return [attr for attr in self.custom_attributes.values() if attr.frequency in frequencies]

    def get_custom_frequency_keys(self) -> set[str]:
        """Return set of custom frequency keys (string frequencies) defined in this builder."""
        return set(self._custom_frequency_counts.keys())

    @staticmethod
    def _get_namespaced_attribute(source: Any, key: str) -> Any:
        """Return an attribute addressed by its colon-delimited key."""
        value = source
        for component in key.split(":"):
            value = getattr(value, component)
        return value

    def _resolve_custom_frequency_articulation_owners(self) -> None:
        """Populate declared owner attributes using frequency-local callbacks."""
        for frequency_key, frequency in self.custom_frequencies.items():
            resolver = frequency.articulation_owner_resolver
            if resolver is None:
                continue

            count = self._custom_frequency_counts.get(frequency_key, 0)
            resolved_count = self._custom_frequency_owner_resolved_counts.get(frequency_key, 0)
            if resolved_count == count:
                continue
            if resolved_count > count:
                raise RuntimeError(
                    f"Custom frequency '{frequency_key}' has {count} rows but tracks "
                    f"{resolved_count} resolved owner rows"
                )

            owner_key = frequency.articulation_owner_attribute
            assert owner_key is not None
            owner_attribute = self.custom_attributes.get(owner_key)
            if owner_attribute is None:
                raise ValueError(
                    f"Custom frequency '{frequency_key}' declares unknown articulation owner attribute '{owner_key}'"
                )

            resolved_owners = list(resolver(self))
            if len(resolved_owners) != count:
                raise ValueError(
                    f"Articulation owner resolver for custom frequency '{frequency_key}' returned "
                    f"{len(resolved_owners)} values, expected {count}"
                )
            if resolved_count > 0:
                if not isinstance(owner_attribute.values, list) or len(owner_attribute.values) < resolved_count:
                    value_count = len(owner_attribute.values) if owner_attribute.values is not None else 0
                    raise ValueError(
                        f"Articulation owner attribute '{owner_key}' has {value_count} values but "
                        f"{resolved_count} merged rows must be preserved"
                    )
                owners = list(owner_attribute.values[:resolved_count])
            else:
                owners = []
            for row in range(resolved_count, count):
                owner = resolved_owners[row]
                if not self._is_integer_scalar(owner):
                    raise ValueError(
                        f"Articulation owner resolver for custom frequency '{frequency_key}' returned "
                        f"non-integer value {owner!r} at row {row}"
                    )
                owner_index = int(owner)
                if owner_index < -1 or owner_index >= self.articulation_count:
                    raise ValueError(
                        f"Articulation owner resolver for custom frequency '{frequency_key}' returned "
                        f"invalid articulation index {owner_index} at row {row}"
                    )
                owners.append(owner_index)
            owner_attribute.values = owners
            self._custom_frequency_owner_resolved_counts[frequency_key] = count

    def _finalize_custom_frequency_metadata(self, model: Model, device: Devicelike | None) -> None:
        """Materialize articulation ownership and label metadata on a model."""
        for frequency_key, frequency in self.custom_frequencies.items():
            owner_key = frequency.articulation_owner_attribute
            if owner_key is not None:
                owner_attribute = self.custom_attributes.get(owner_key)
                if owner_attribute is None:
                    raise ValueError(
                        f"Custom frequency '{frequency_key}' declares unknown articulation owner attribute "
                        f"'{owner_key}'"
                    )
                if owner_attribute.frequency != frequency_key:
                    raise ValueError(
                        f"Articulation owner attribute '{owner_key}' uses frequency "
                        f"'{owner_attribute.frequency}', expected '{frequency_key}'"
                    )
                if owner_attribute.assignment != Model.AttributeAssignment.MODEL:
                    raise ValueError(f"Articulation owner attribute '{owner_key}' must be assigned to Model")
                if (
                    Model._normalize_attribute_reference(owner_attribute.references)
                    != Model.AttributeFrequency.ARTICULATION
                ):
                    raise ValueError(
                        f"Articulation owner attribute '{owner_key}' must declare references='articulation'"
                    )
                if not wp.types.type_is_int(owner_attribute.dtype):
                    raise ValueError(f"Articulation owner attribute '{owner_key}' must use an integer dtype")

                count = model.custom_frequency_counts.get(frequency_key, 0)
                if count == 0:
                    owners = wp.empty(0, dtype=owner_attribute.dtype, device=device)
                else:
                    owners = self._get_namespaced_attribute(model, owner_key)
                    if not isinstance(owners, wp.array) or owners.ndim != 1:
                        raise ValueError(f"Articulation owner attribute '{owner_key}' must be a 1-D Warp array")
                    if len(owners) != count:
                        raise ValueError(
                            f"Articulation owner attribute '{owner_key}' has {len(owners)} values but "
                            f"frequency '{frequency_key}' expects {count}"
                        )
                    owner_values = owners.numpy()
                    invalid = np.flatnonzero((owner_values < -1) | (owner_values >= model.articulation_count))
                    if len(invalid) > 0:
                        row = int(invalid[0])
                        raise ValueError(
                            f"Articulation owner attribute '{owner_key}' contains invalid articulation "
                            f"index {int(owner_values[row])} at row {row}"
                        )
                model.custom_frequency_articulation[frequency_key] = owners

            label_key = frequency.label_attribute
            if label_key is None:
                continue
            label_attribute = self.custom_attributes.get(label_key)
            if label_attribute is None:
                raise ValueError(f"Custom frequency '{frequency_key}' declares unknown label attribute '{label_key}'")
            if label_attribute.frequency != frequency_key:
                raise ValueError(
                    f"Label attribute '{label_key}' uses frequency '{label_attribute.frequency}', "
                    f"expected '{frequency_key}'"
                )
            if label_attribute.assignment != Model.AttributeAssignment.MODEL:
                raise ValueError(f"Label attribute '{label_key}' must be assigned to Model")
            if label_attribute.dtype is not str:
                raise ValueError(f"Label attribute '{label_key}' must use dtype=str")
            model.custom_frequency_label_attributes[frequency_key] = label_key

    def add_custom_values(self, **kwargs: Any) -> dict[str, int]:
        """Append values to custom attributes with custom string frequencies.

        Each keyword argument specifies an attribute key and the value to append. Values are
        stored in a list and appended sequentially for robust indexing. Only works with
        attributes that have a custom string frequency (not built-in enum frequencies).

        This is useful for custom entity types that aren't built into the model,
        such as user-defined groupings or solver-specific data.

        For each custom frequency touched by a call, attributes declared with
        ``references="world"`` are initialized from :attr:`current_world` when
        omitted or set to ``None``. Explicit world values, including ``-1``, are
        preserved.

        Args:
            **kwargs: Mapping of attribute keys to values. Keys should be the full
                attribute key (e.g., ``"mujoco:pair_geom1"`` or just ``"my_attr"`` if no namespace).

        Returns:
            A mapping from attribute keys to the index where each value was added.
            This includes inferred world-reference attributes. If all attributes had
            the same count before the call, all indices will be equal.

        Raises:
            AttributeError: If an attribute key is not defined.
            TypeError: If an attribute has an enum frequency (must have custom frequency).

        Example:
            .. code-block:: python

                builder.add_custom_values(
                    **{
                        "mujoco:pair_geom1": 0,
                        "mujoco:pair_geom2": 1,
                    }
                )
                # Returns: {'mujoco:pair_geom1': 0, 'mujoco:pair_geom2': 0, 'mujoco:pair_world': 0}
        """
        values = dict(kwargs)
        touched_frequencies: set[str] = set()

        # Validate the supplied row before mutating any attribute storage.
        for key in kwargs:
            attr = self.custom_attributes.get(key)
            if attr is None:
                raise AttributeError(
                    f"Custom attribute '{key}' is not defined. Please declare it first using add_custom_attribute()."
                )
            if not attr.is_custom_frequency:
                raise TypeError(
                    f"Custom attribute '{key}' has frequency={attr.frequency}, "
                    f"but add_custom_values() only works with custom frequency attributes."
                )
            assert isinstance(attr.frequency, str), f"Custom frequency '{attr.frequency}' is not a string"
            touched_frequencies.add(attr.frequency)

        for freq_key in touched_frequencies:
            for attr_key in self._custom_world_reference_attribute_keys.get(freq_key, ()):
                if values.get(attr_key) is None:
                    values[attr_key] = self.current_world

        indices: dict[str, int] = {}
        frequency_indices: dict[str, int] = {}  # Track indices assigned per frequency in this call

        for key, value in values.items():
            attr = self.custom_attributes[key]

            # Ensure attr.values is initialized
            if attr.values is None:
                attr.values = []

            freq_key = attr.frequency
            assert isinstance(freq_key, str), f"Custom frequency '{freq_key}' is not a string"

            # Determine index for this frequency (same index for all attrs with same frequency in this call)
            if freq_key not in frequency_indices:
                # First attribute with this frequency - use authoritative counter
                current_count = self._custom_frequency_counts.get(freq_key, 0)
                frequency_indices[freq_key] = current_count

                # Update authoritative counter for this frequency
                self._custom_frequency_counts[freq_key] = current_count + 1

            idx = frequency_indices[freq_key]

            # Ensure attr.values has length at least idx+1, padding with None as needed
            while len(attr.values) <= idx:
                attr.values.append(None)

            # Assign value at the correct index
            attr.values[idx] = value
            indices[key] = idx
        return indices

    def add_custom_values_batch(self, entries: Sequence[dict[str, Any]]) -> list[dict[str, int]]:
        """Append multiple custom-frequency rows in a single call.

        Each row uses :meth:`add_custom_values`, including automatic initialization
        of omitted world-reference attributes.

        Args:
            entries: Sequence of rows where each row maps custom attribute keys to values.
                Each row is forwarded to :meth:`add_custom_values`.

        Returns:
            Index maps returned by :meth:`add_custom_values` for each row.
        """
        out: list[dict[str, int]] = []
        for row in entries:
            out.append(self.add_custom_values(**row))
        return out

    def _process_custom_attributes(
        self,
        entity_index: int | list[int],
        custom_attrs: dict[str, Any],
        expected_frequency: Model.AttributeFrequency,
    ) -> None:
        """Process custom attributes from kwargs and assign them to an entity.

        This method validates that custom attributes exist with the correct frequency,
        then assigns values to the specific entity. The assignment is inferred from the
        attribute definition.

        Attribute names can optionally include a namespace prefix in the format "namespace:attr_name".
        If no namespace prefix is provided, the attribute is assumed to be in the default namespace (None).

        Args:
            entity_index: Index of the entity (body, shape, joint, etc.). Can be a single index or a list of indices.
            custom_attrs: Dictionary of custom attribute names to values.
                Keys can be "attr_name" or "namespace:attr_name". Values can be a single value or a list of values.
            expected_frequency: Expected frequency for these attributes.
        """
        for attr_key, value in custom_attrs.items():
            # Parse namespace prefix if present (format: "namespace:attr_name" or "attr_name")
            full_key = attr_key

            # Ensure the custom attribute is defined
            custom_attr = self.custom_attributes.get(full_key)
            if custom_attr is None:
                raise AttributeError(
                    f"Custom attribute '{full_key}' is not defined. "
                    f"Please declare it first using add_custom_attribute()."
                )

            # Validate frequency matches
            if custom_attr.frequency != expected_frequency:
                raise ValueError(
                    f"Custom attribute '{full_key}' has frequency {custom_attr.frequency}, "
                    f"but expected {expected_frequency} for this entity type"
                )

            # Set the value for this specific entity. The values container shape depends on
            # the attribute's frequency: string-frequency attributes use a dense ``list``
            # (sequential indices, ``None``-padded), enum-frequency attributes use a sparse
            # ``dict``.
            is_string_freq = custom_attr.is_custom_frequency
            if custom_attr.values is None:
                custom_attr.values = [] if is_string_freq else {}

            def _assign_one(idx: int, val: Any, _attr=custom_attr, _list=is_string_freq) -> None:
                if _list:
                    while len(_attr.values) <= idx:
                        _attr.values.append(None)
                _attr.values[idx] = val

            # Fill in the value(s)
            if isinstance(entity_index, list):
                value_is_sequence = isinstance(value, (list, tuple))
                if isinstance(value, np.ndarray):
                    value_is_sequence = value.ndim != 0
                if value_is_sequence:
                    if len(value) != len(entity_index):
                        raise ValueError(f"Expected {len(entity_index)} values, got {len(value)}")
                    for idx, val in zip(entity_index, value, strict=False):
                        _assign_one(idx, val)
                else:
                    for idx in entity_index:
                        _assign_one(idx, value)
            else:
                _assign_one(entity_index, value)

    def _process_joint_custom_attributes(
        self,
        joint_index: int,
        custom_attrs: dict[str, Any],
    ) -> None:
        """Process custom attributes from kwargs for joints, supporting multiple frequencies.

        Joint attributes are processed based on their declared frequency:
        - JOINT frequency: Single value per joint
        - JOINT_DOF frequency: List or dict of values for each DOF
        - JOINT_COORD frequency: List or dict of values for each coordinate

        For DOF and COORD attributes, values can be:
        - A list with length matching the joint's DOF/coordinate count (all DOFs get values)
        - A dict mapping DOF/coord indices to values (only specified indices get values, rest use defaults)
        - A single scalar value, which is broadcast (replicated) to all DOFs/coordinates of the joint

        For joints with zero DOFs (e.g., fixed joints), JOINT_DOF attributes are silently skipped
        regardless of the value passed.

        When using dict format, unspecified indices will be filled with the attribute's default value by
        :meth:`finalize <ModelBuilder.finalize>`.

        Args:
            joint_index: Index of the joint
            custom_attrs: Dictionary of custom attribute names to values
        """

        def apply_indexed_values(
            *,
            value: Any,
            attr_key: str,
            expected_frequency: Model.AttributeFrequency,
            index_start: int,
            index_count: int,
            index_label: str,
            count_label: str,
            length_error_template: str,
        ) -> None:
            # For joints with zero DOFs/coords (e.g., fixed joints), there is nothing to assign.
            if index_count == 0:
                return

            if isinstance(value, dict):
                for offset, offset_value in value.items():
                    if not isinstance(offset, int):
                        raise TypeError(
                            f"{expected_frequency.name} attribute '{attr_key}' dict keys must be integers "
                            f"({index_label} indices), got {type(offset)}"
                        )
                    if offset < 0 or offset >= index_count:
                        raise ValueError(
                            f"{expected_frequency.name} attribute '{attr_key}' has invalid {index_label} index "
                            f"{offset} (joint has {index_count} {count_label})"
                        )
                    self._process_custom_attributes(
                        entity_index=index_start + offset,
                        custom_attrs={attr_key: offset_value},
                        expected_frequency=expected_frequency,
                    )
                return

            value_sanitized = value
            if isinstance(value_sanitized, np.ndarray):
                if value_sanitized.ndim == 0:
                    value_sanitized = value_sanitized.item()
                else:
                    value_sanitized = value_sanitized.tolist()
            if not isinstance(value_sanitized, (list, tuple)):
                # Broadcast a single scalar value to all DOFs/coords of the joint.
                value_sanitized = [value_sanitized] * index_count

            actual = len(value_sanitized)
            if actual != index_count:
                raise ValueError(length_error_template.format(attr_key=attr_key, actual=actual, expected=index_count))

            for i, indexed_value in enumerate(value_sanitized):
                self._process_custom_attributes(
                    entity_index=index_start + i,
                    custom_attrs={attr_key: indexed_value},
                    expected_frequency=expected_frequency,
                )

        for attr_key, value in custom_attrs.items():
            # Look up the attribute to determine its frequency
            custom_attr = self.custom_attributes.get(attr_key)
            if custom_attr is None:
                raise AttributeError(
                    f"Custom attribute '{attr_key}' is not defined. "
                    f"Please declare it first using add_custom_attribute()."
                )

            # Process based on declared frequency
            if custom_attr.frequency == Model.AttributeFrequency.JOINT:
                # Single value per joint
                self._process_custom_attributes(
                    entity_index=joint_index,
                    custom_attrs={attr_key: value},
                    expected_frequency=Model.AttributeFrequency.JOINT,
                )

            elif custom_attr.frequency in (
                Model.AttributeFrequency.JOINT_DOF,
                Model.AttributeFrequency.JOINT_COORD,
                Model.AttributeFrequency.JOINT_CONSTRAINT,
            ):
                freq = custom_attr.frequency
                freq_config = {
                    Model.AttributeFrequency.JOINT_DOF: (
                        self.joint_qd_start,
                        self.joint_dof_count,
                        "DOF",
                        "DOFs",
                    ),
                    Model.AttributeFrequency.JOINT_COORD: (
                        self.joint_q_start,
                        self.joint_coord_count,
                        "coord",
                        "coordinates",
                    ),
                    Model.AttributeFrequency.JOINT_CONSTRAINT: (
                        self.joint_cts_start,
                        self.joint_constraint_count,
                        "constraint",
                        "constraints",
                    ),
                }
                start_array, total_count, index_label, count_label = freq_config[freq]

                index_start = start_array[joint_index]
                if joint_index + 1 < len(start_array):
                    index_end = start_array[joint_index + 1]
                else:
                    index_end = total_count

                apply_indexed_values(
                    value=value,
                    attr_key=attr_key,
                    expected_frequency=freq,
                    index_start=index_start,
                    index_count=index_end - index_start,
                    index_label=index_label,
                    count_label=count_label,
                    length_error_template=(
                        f"{freq.name} attribute '{{attr_key}}' has {{actual}} values "
                        f"but joint has {{expected}} {count_label}"
                    ),
                )

            else:
                raise ValueError(
                    f"Custom attribute '{attr_key}' has unsupported frequency {custom_attr.frequency} for joints"
                )

    def add_actuator(
        self,
        control_class: type[ActuatorControlBase] | None = None,
        index: int | Sequence[int] | None = None,
        clamping: list[tuple[type[ClampingBase], dict[str, Any]]] | None = None,
        delay_steps: int | None = None,
        pos_index: int | Sequence[int] | None = None,
        *,
        command_interface: tuple[type[CommandInterfaceBase], dict[str, Any]] | None = None,
        motor: tuple[type[MotorDC], dict[str, Any]] | None = None,
        sensor: tuple[type[ActuatorSensorBase], dict[str, Any]] | None = None,
        transmission: tuple[type[TransmissionBase], dict[str, Any]] | None = None,
        drive_class: type[ActuatorControlBase] | None = None,
        **kwargs: Any,
    ) -> int:
        """Add an external actuator.

        External actuators apply forces computed outside the physics engine.
        Multiple calls with the same *control_class*, *clamping*, *command_interface*,
        *motor*, *sensor* and *transmission* types, the same number of driven
        joints, and identical shared parameters are
        accumulated into one
        :class:`~newton.actuators.Actuator` instance during
        :meth:`finalize <ModelBuilder.finalize>`.  Per-actuator parameters,
        such as delay step values, may differ within the same group.

        Args:
            control_class: Control class (e.g. :class:`~newton.actuators.ActuatorControlPD`).
            index: DOF index of the driven joint into ``joint_qd``-shaped
                arrays (velocities; also velocity targets and feedforward with
                the default transmission, and forces), or a sequence with one DOF per driven joint. With more
                than one, a *transmission* other than
                :class:`~newton.actuators.TransmissionDirect` must map them
                onto one actuator coordinate.
            clamping: Optional list of ``(ClampingClass, kwargs)`` tuples applied
                post-control. E.g. ``[(ClampingMaxEffort, {'max_effort': 50.0})]``.
                Clamps must accept the control output space. DUTY clamps run
                before the motor; EFFORT clamps require an actuator without a motor.
            delay_steps: Deprecated in Newton 1.9; use
                ``command_interface=(CommandInterfaceDelay, {"delay_steps": ...})`` instead.
            pos_index: DOF index into ``joint_q``-shaped arrays (positions;
                also position targets with the default transmission). Defaults
                to *index*. Differs from
                *index* for floating-base or ball-joint articulations
                where ``joint_q`` and ``joint_qd`` have different layouts. Takes
                one index per driven joint, like *index*.
            command_interface: Optional ``(CommandInterfaceClass, kwargs)`` tuple that
                transforms the targets and feedforward before the control.
                E.g. ``(CommandInterfaceDelay, {"delay_steps": 3})``.
            motor: Optional ``(MotorClass, kwargs)`` tuple applied after DUTY
                clamping and duty-to-voltage conversion. E.g. ``(MotorDC, {"kt": 1.0, "resistance": 2.0, "supply_voltage": 12.0})``.
            sensor: Optional ``(ActuatorSensorClass, kwargs)`` tuple that measures
                the joint positions before the *transmission* maps them, e.g.
                ``(ActuatorSensorEncoder, {"output_joint": "backlash"})`` behind a
                backlash joint. Parameters listed in the class's
                :attr:`~newton.actuators.ActuatorSensorBase.JOINT_PARAMS` take a joint
                index or a joint label.
            transmission: Optional ``(TransmissionClass, kwargs)`` tuple that
                maps the joints of *index* onto one actuator coordinate, and
                the actuator effort back onto them. Its
                parameters, except its ``SHARED_PARAMS``, take one value per
                driven joint or one for all of them. E.g.
                ``(TransmissionFixed, {"gear": [0.5, 0.5]})`` for a gripper.
                With a transmission other than
                :class:`~newton.actuators.TransmissionDirect`, the targets and
                feedforward are per actuator, in
                ``Control.actuator_target_pos``, ``actuator_target_vel`` and
                ``actuator_feedforward``, which :meth:`finalize` registers;
                control gains, targets and clamp limits are then in actuator
                units.
            drive_class: Deprecated in Newton 1.9; use *control_class* instead.
            **kwargs: Per-actuator control parameters (e.g. ``kp``, ``kd``).

        Returns:
            The index of the actuator in per-actuator arrays, e.g. for
            :meth:`add_power_supply`.

        Raises:
            ValueError: *index* is empty; a DOF of *index*, or a coordinate of *pos_index*, belongs to another world than
                the current one; the sensor or transmission gets an unknown
                parameter; *index* names
                several joints without a transmission other than
                :class:`~newton.actuators.TransmissionDirect`; *pos_index*
                or a transmission parameter does not have one
                value per driven joint; a joint parameter of the sensor
                does not name a single-DOF joint of the current
                world or a global joint, of the type of the first joint of
                *index*; or the control and clamps do not match the modeling
                path: DUTY with a motor, EFFORT without one.
        """
        if drive_class is not None:
            if control_class is not None:
                raise TypeError("add_actuator: specify only one of 'control_class' and deprecated 'drive_class'")
            warnings.warn(_ACTUATOR_DRIVE_CLASS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            control_class = drive_class
        if control_class is None:
            raise TypeError("add_actuator() requires 'control_class'")

        if index is None:
            raise TypeError("add_actuator() missing required argument: 'index'")
        input_dofs = _joint_tuple(index)
        if not input_dofs:
            raise ValueError("add_actuator: index needs at least one DOF")
        if pos_index is None:
            input_pos = input_dofs
        else:
            input_pos = _joint_tuple(pos_index)
            if len(input_pos) != len(input_dofs):
                raise ValueError(
                    f"add_actuator: pos_index has {len(input_pos)} indices for {len(input_dofs)} joint(s) of index"
                )
        for dof in input_dofs:
            if 0 <= dof < self.joint_dof_count:
                dof_world = self.joint_world[bisect_right(self.joint_qd_start, dof) - 1]
                if dof_world not in (-1, self.current_world):
                    raise ValueError(
                        f"add_actuator: DOF index {dof} belongs to world {dof_world}, "
                        f"but the actuator is added to world {self.current_world}"
                    )
        for coord in input_pos if pos_index is not None else ():
            if 0 <= coord < self.joint_coord_count:
                coord_world = self.joint_world[bisect_right(self.joint_q_start, coord) - 1]
                if coord_world not in (-1, self.current_world):
                    raise ValueError(
                        f"add_actuator: position index {coord} belongs to world {coord_world}, "
                        f"but the actuator is added to world {self.current_world}"
                    )
        from ..actuators.transmissions.transmission_direct import TransmissionDirect  # noqa: PLC0415

        if len(input_dofs) > 1 and (transmission is None or issubclass(transmission[0], TransmissionDirect)):
            raise ValueError(
                f"add_actuator: index has {len(input_dofs)} joints; add a transmission that maps them onto one "
                "actuator coordinate, e.g. TransmissionFixed"
            )

        def _resolve_transmission(component: tuple[type, dict[str, Any]] | None, count: int):
            """Split a transmission spec into its class, shared params and per-joint params."""
            if component is None:
                return None, {}, {}
            component_class, component_kwargs = component
            resolved = component_class.resolve_arguments(component_kwargs)
            unrecognized = set(component_kwargs) - set(resolved)
            if unrecognized:
                raise ValueError(
                    f"add_actuator: {component_class.__name__} got unknown parameter(s): "
                    f"{', '.join(sorted(unrecognized))}"
                )
            shared_names = getattr(component_class, "SHARED_PARAMS", set())
            shared, per_joint = {}, {}
            for name, value in resolved.items():
                if name in shared_names:
                    shared[name] = value
                    continue
                values = [value] * count if np.ndim(value) == 0 else list(value)
                if len(values) != count:
                    raise ValueError(
                        f"add_actuator: {component_class.__name__} '{name}' has {len(values)} value(s) "
                        f"for {count} joint(s)"
                    )
                per_joint[name] = values
            return component_class, shared, per_joint

        clamping = clamping or []
        if delay_steps is not None:
            from ..actuators.command_interfaces.command_interface_delay import CommandInterfaceDelay  # noqa: PLC0415

            if command_interface is not None:
                raise TypeError("add_actuator: specify only one of 'command_interface' and deprecated 'delay_steps'")
            warnings.warn(_ACTUATOR_DELAY_STEPS_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)
            command_interface = (CommandInterfaceDelay, {"delay_steps": delay_steps})

        # --- Resolve control kwargs and separate shared from per-DOF ---
        resolved_control = control_class.resolve_arguments(kwargs)
        unrecognized = set(kwargs) - set(resolved_control)
        from ..actuators.controls.control_pd import ActuatorControlPD  # noqa: PLC0415
        from ..actuators.controls.control_pid import ActuatorControlPID  # noqa: PLC0415

        if issubclass(control_class, (ActuatorControlPD, ActuatorControlPID)):
            unrecognized.discard("const_effort")
        if unrecognized:
            warnings.warn(
                f"add_actuator: {control_class.__name__} ignoring "
                f"unrecognized parameter(s): {', '.join(sorted(unrecognized))}",
                NewtonWarning,
                stacklevel=2,
            )
        control_shared_names = getattr(control_class, "SHARED_PARAMS", set())
        control_shared = {k: resolved_control[k] for k in control_shared_names if k in resolved_control}
        control_array_params = {k: v for k, v in resolved_control.items() if k not in control_shared_names}

        # --- Resolve per-clamping kwargs and separate shared from per-DOF ---
        clamping_classes = tuple(cc for cc, _ in clamping)
        clamping_shared_list = []
        clamping_array_params_list = []
        for comp_class, comp_kwargs in clamping:
            resolved_comp = comp_class.resolve_arguments(comp_kwargs)
            comp_shared_names = getattr(comp_class, "SHARED_PARAMS", set())
            comp_shared = {k: resolved_comp[k] for k in comp_shared_names if k in resolved_comp}
            comp_array = {k: v for k, v in resolved_comp.items() if k not in comp_shared_names}
            clamping_shared_list.append(comp_shared)
            clamping_array_params_list.append(comp_array)

        clamping_shared_kwargs = tuple(clamping_shared_list)

        # --- Resolve command interface kwargs and separate shared from per-DOF ---
        command_interface_class = None
        command_interface_shared = {}
        command_interface_array_params = {}
        if command_interface is not None:
            command_interface_class, command_interface_kwargs = command_interface
            resolved_command_interface = command_interface_class.resolve_arguments(command_interface_kwargs)
            command_interface_shared_names = getattr(command_interface_class, "SHARED_PARAMS", set())
            command_interface_shared = {
                k: resolved_command_interface[k]
                for k in command_interface_shared_names
                if k in resolved_command_interface
            }
            command_interface_array_params = {
                k: v for k, v in resolved_command_interface.items() if k not in command_interface_shared_names
            }

        # --- Resolve motor kwargs and separate shared from per-DOF ---
        motor_class = None
        motor_shared = {}
        motor_array_params = {}
        if motor is not None:
            motor_class, motor_kwargs = motor
            resolved_motor = motor_class.resolve_arguments(motor_kwargs)
            unrecognized = set(motor_kwargs) - set(resolved_motor)
            if unrecognized:
                warnings.warn(
                    f"add_actuator: {motor_class.__name__} ignoring "
                    f"unrecognized parameter(s): {', '.join(sorted(unrecognized))}",
                    NewtonWarning,
                    stacklevel=2,
                )
            motor_shared_names = getattr(motor_class, "SHARED_PARAMS", set())
            motor_shared = {k: resolved_motor[k] for k in motor_shared_names if k in resolved_motor}
            motor_array_params = {k: v for k, v in resolved_motor.items() if k not in motor_shared_names}
        # --- Resolve sensor kwargs into shared and per-actuator params ---
        sensor_class = None
        sensor_shared = {}
        sensor_array_params = {}
        if sensor is not None:
            sensor_class, sensor_kwargs = sensor
            resolved_sensor = sensor_class.resolve_arguments(sensor_kwargs)
            unrecognized = set(sensor_kwargs) - set(resolved_sensor)
            if unrecognized:
                raise ValueError(
                    f"add_actuator: {sensor_class.__name__} got unknown parameter(s): {', '.join(sorted(unrecognized))}"
                )
            for name in sensor_class.JOINT_PARAMS:
                joint = resolved_sensor.pop(name, None)
                if joint is None:
                    raise ValueError(f"{sensor_class.__name__}: '{name}' requires a joint index or label")
                joint = self._resolve_actuator_joint(joint, sensor_class.__name__, name, world=self.current_world)
                if input_dofs[0] < self.joint_dof_count:
                    actuated = bisect_right(self.joint_qd_start, input_dofs[0]) - 1
                    if self.joint_type[joint] != self.joint_type[actuated]:
                        raise ValueError(
                            f"{sensor_class.__name__}: '{name}' joint '{self.joint_label[joint]}' must have the type "
                            f"of the actuated joint '{self.joint_label[actuated]}'"
                        )
                resolved_sensor[f"{name}_indices"] = self.joint_qd_start[joint]
                resolved_sensor[f"{name}_pos_indices"] = self.joint_q_start[joint]
            sensor_shared_names = getattr(sensor_class, "SHARED_PARAMS", set())
            sensor_shared = {k: resolved_sensor[k] for k in sensor_shared_names if k in resolved_sensor}
            sensor_array_params = {k: v for k, v in resolved_sensor.items() if k not in sensor_shared_names}
        # --- Resolve transmission kwargs into shared and per-joint params ---
        transmission_class, transmission_shared, transmission_joint_params = _resolve_transmission(
            transmission, len(input_dofs)
        )

        from ..actuators.space import _validate_spaces  # noqa: PLC0415

        _validate_spaces(
            resolved_control.get("output_space", control_class.output_space),
            (cc.input_space for cc in clamping_classes),
            motor is not None,
        )

        # --- Build entry key: identifies a group of compatible actuators ---
        # Groups differ when control class, command interface type/shared-params,
        # clamping types/shared-params, control shared params, motor
        # type/shared-params, sensor type/shared-params, transmission
        # type/shared-params or the number of driven joints differ.
        def _make_hashable(v: Any) -> Any:
            if isinstance(v, list):
                return tuple(v)
            return v

        control_shared_key = tuple(sorted((k, _make_hashable(v)) for k, v in control_shared.items()))
        clamping_key = tuple(
            (cc, tuple(sorted((k, _make_hashable(v)) for k, v in shared.items())))
            for cc, shared in zip(clamping_classes, clamping_shared_list, strict=True)
        )
        command_interface_key = (
            command_interface_class,
            tuple(sorted((k, _make_hashable(v)) for k, v in command_interface_shared.items())),
        )
        motor_key = (motor_class, tuple(sorted((k, _make_hashable(v)) for k, v in motor_shared.items())))
        sensor_key = (sensor_class, tuple(sorted((k, _make_hashable(v)) for k, v in sensor_shared.items())))
        transmission_key = (
            transmission_class,
            tuple(sorted((k, _make_hashable(v)) for k, v in transmission_shared.items())),
        )
        entry_key = (
            control_class,
            command_interface_key,
            clamping_key,
            control_shared_key,
            motor_key,
            sensor_key,
            transmission_key,
            len(input_dofs),
        )

        entry = self._actuator_entries.setdefault(
            entry_key,
            ModelBuilder._ActuatorEntry(
                drive_class=control_class,
                clamping_classes=clamping_classes,
                clamping_shared_kwargs=clamping_shared_kwargs,
                drive_shared_kwargs=control_shared,
                indices=[],
                pos_indices=[],
                drive_args=[],
                clamping_args=[],
                command_interface_class=command_interface_class,
                command_interface_shared_kwargs=command_interface_shared,
                motor_class=motor_class,
                motor_shared_kwargs=motor_shared,
                transmission_class=transmission_class,
                transmission_shared_kwargs=transmission_shared,
                sensor_class=sensor_class,
                sensor_shared_kwargs=sensor_shared,
                _internal=True,
            ),
        )

        actuator = self.actuator_count
        self.actuator_count += 1
        entry.indices.append(_entry_index(input_dofs))
        entry.pos_indices.append(_entry_index(input_pos))
        entry.drive_args.append(control_array_params)
        entry.clamping_args.append(clamping_array_params_list)
        if command_interface_class is not None:
            entry.command_interface_args.append(command_interface_array_params)
        entry.actuator_indices.append(actuator)
        if motor_class is not None:
            entry.motor_args.append(motor_array_params)
        if sensor_class is not None:
            entry.sensor_args.append(sensor_array_params)
        if transmission_class is not None:
            entry.transmission_args.append(transmission_joint_params)
        return actuator

    def add_power_supply(
        self, power_supply_class: type[PowerSupplyBase], actuators: Sequence[int], **kwargs: Any
    ) -> None:
        """Add a power supply shared by several actuators of the current world.

        Multiple calls with the same *power_supply_class* are accumulated into one
        :class:`~newton.actuators.PowerSupplyBase` instance during
        :meth:`finalize <ModelBuilder.finalize>`.  Per-supply parameters,
        such as the nominal voltage, may differ within the same group.
        :meth:`finalize <ModelBuilder.finalize>` stacks the parameters of the
        group with the class's
        :meth:`~newton.actuators.PowerSupplyBase.stack` class method.

        Args:
            power_supply_class: Power supply class (e.g. :class:`~newton.actuators.PowerSupplyDCSource`).
            actuators: Actuator indices returned by :meth:`add_actuator`. At
                least one is required, and each must belong to the current
                world and have a motor that draws from a power supply (e.g.
                :class:`~newton.actuators.MotorDC` with ``use_power_supply=True``).
            **kwargs: Per-supply parameters (e.g. ``nominal_voltage``, ``resistance``).

        Raises:
            ValueError: *actuators* is empty or lists an actuator twice, an
                actuator does not exist, belongs to another world, does not
                draw from a power supply or already has a power supply, or a power supply
                parameter is invalid.
        """
        args = power_supply_class.resolve_arguments(kwargs)
        actuators = [int(actuator) for actuator in actuators]
        if not actuators:
            raise ValueError("add_power_supply: at least one actuator is required")
        if len(set(actuators)) != len(actuators):
            raise ValueError("add_power_supply: an actuator is listed more than once")
        with_power_supply = self._actuators_with_power_supply()
        rows = {
            row: (dof, entry.motor_args[i] if entry.motor_args else {})
            for entry in self._actuator_entries.values()
            for i, (row, (dof, *_)) in enumerate(
                zip(entry.actuator_indices, map(_joint_tuple, entry.indices), strict=False)
            )
        }
        for actuator in actuators:
            if not 0 <= actuator < self.actuator_count:
                raise ValueError(f"add_power_supply: actuator {actuator} does not exist")
            dof, motor_args = rows.get(actuator, (None, {}))
            if dof is not None:
                world = self.joint_world[bisect_right(self.joint_qd_start, dof) - 1]
                if world != self.current_world:
                    raise ValueError(f"add_power_supply: actuator {actuator} belongs to world {world}")
            if not motor_args.get("use_power_supply"):
                raise ValueError(
                    f"add_power_supply: actuator {actuator} does not draw from a power supply; "
                    "add it with a motor with use_power_supply=True"
                )
            if actuator in with_power_supply:
                raise ValueError(f"add_power_supply: actuator {actuator} already draws from a power supply")
        entry = self._power_supply_entries.setdefault(
            power_supply_class, ModelBuilder._PowerSupplyEntry(power_supply_class=power_supply_class)
        )
        entry.args.append(args)
        entry.actuators.append(actuators)
        entry.world.append(self.current_world)

    def _actuators_with_power_supply(self) -> set[int]:
        """Return the actuators that draw from a power supply added with :meth:`add_power_supply`."""
        return {
            actuator
            for entry in self._power_supply_entries.values()
            for actuators in entry.actuators
            for actuator in actuators
        }

    def _resolve_actuator_joint(self, joint: int | str, owner: str, name: str, world: int | None = None) -> int:
        """Resolve a joint index or joint label to a single-DOF joint index.

        With *world* given, the joint must belong to that world or be global
        (world ``-1``), and a label is looked up among those joints only.
        """
        if isinstance(joint, str):
            matches = [
                i
                for i, label in enumerate(self.joint_label)
                if label == joint and (world is None or self.joint_world[i] in (-1, world))
            ]
            if len(matches) != 1:
                problem = "unknown" if not matches else f"ambiguous ({len(matches)} joints with this)"
                raise ValueError(f"{owner}: '{name}' references {problem} joint label '{joint}'")
            joint = matches[0]
        if not 0 <= joint < self.joint_count:
            raise ValueError(f"{owner}: '{name}' joint index {joint} is out of range")
        if world is not None and self.joint_world[joint] not in (-1, world):
            raise ValueError(
                f"{owner}: '{name}' joint index {joint} belongs to world {self.joint_world[joint]}, "
                f"but the actuator is added to world {world}"
            )
        next_start = self.joint_qd_start[joint + 1] if joint + 1 < self.joint_count else self.joint_dof_count
        if next_start - self.joint_qd_start[joint] != 1:
            raise ValueError(
                f"{owner}: '{name}' must reference a single-DOF joint, "
                f"but joint '{self.joint_label[joint]}' has {next_start - self.joint_qd_start[joint]} DOFs"
            )
        return joint

    def _stack_args_to_arrays(
        self,
        args_list: list[dict[str, Any]],
        device: Devicelike | None = None,
        requires_grad: bool = False,
        default_dtype: type = wp.float32,
    ) -> dict[str, wp.array]:
        """Convert list of per-index arg dicts into dict of warp arrays.

        Args:
            args_list: List of dicts, one per index. Each dict has same keys.
            device: Device for warp arrays.
            requires_grad: Whether the arrays require gradients.
            default_dtype: Warp dtype used for columns where all values are
                numeric.  Defaults to ``wp.float32`` so that Python ``int``
                gains (e.g. ``kp=100``) produce float arrays as controllers
                expect.  Pass ``wp.int32`` when integer semantics are needed
                (e.g. delay steps).

        Returns:
            Mapping from parameter names to warp arrays.
        """
        if not args_list:
            return {}

        result = {}
        for key in args_list[0].keys():
            values = [args[key] for args in args_list]
            for v in values:
                if not isinstance(v, int | float):
                    raise TypeError(
                        f"add_actuator expects scalar per-DOF params, but "
                        f"parameter '{key}' got {type(v).__name__}; pass one "
                        f"scalar per add_actuator call"
                    )
            if default_dtype == wp.int32 and all(isinstance(v, int) for v in values):
                result[key] = wp.array(values, dtype=wp.int32, device=device)
            else:
                result[key] = wp.array(values, dtype=wp.float32, device=device, requires_grad=requires_grad)

        return result

    @staticmethod
    def _stack_joint_args_to_array(
        values: list[list[float]], device: Devicelike, requires_grad: bool
    ) -> wp.array2d[float]:
        """Stack one list of per-joint values per actuator into a ``(joints, N)`` float array."""
        return wp.array(
            np.asarray(values, dtype=np.float32).T.copy(), dtype=wp.float32, device=device, requires_grad=requires_grad
        )

    @staticmethod
    def _build_joint_index_array(indices: list[int | tuple[int, ...]], device: Devicelike) -> wp.array2d[wp.uint32]:
        """Build a ``(joints, N)`` warp index array from the DOF indices of each actuator."""
        if _all_int(indices):
            return wp.array(np.asarray(indices, dtype=np.uint32).reshape(1, -1), device=device)
        rows = [_joint_tuple(i) for i in indices]
        return wp.array(np.asarray(rows, dtype=np.uint32).reshape(len(rows), -1).T.copy(), device=device)

    @staticmethod
    def _build_index_array(indices: list[int], device: Devicelike) -> wp.array[wp.uint32]:
        """Build a 1-D warp index array from a flat list of DOF indices.

        Args:
            indices: Flat list of DOF indices, one per actuator.
            device: Device for the warp array.

        Returns:
            Array with shape ``(N,)``.
        """
        if not indices:
            return wp.array([], dtype=wp.uint32, device=device)
        return wp.array(indices, dtype=wp.uint32, device=device)

    @property
    def default_site_cfg(self) -> ShapeConfig:
        """Returns a ShapeConfig configured for sites (non-colliding reference points).

        This config has all site invariants enforced:
        - is_site = True
        - has_shape_collision = False
        - has_particle_collision = False
        - density = 0.0
        - collision_group = 0

        Returns:
            A new configuration suitable for creating sites.
        """
        cfg = self.ShapeConfig()
        cfg.mark_as_site()
        return cfg

    @property
    def up_vector(self) -> tuple[float, float, float]:
        """
        Returns the 3D unit vector corresponding to the current up axis (read-only).

        This property computes the up direction as a 3D vector based on the value of :attr:`up_axis`.
        For example, if ``up_axis`` is ``Axis.Z``, this returns ``(0, 0, 1)``.

        Returns:
            The 3D up vector corresponding to the current up axis.
        """
        return self.up_axis.to_vector()

    @up_vector.setter
    def up_vector(self, _):
        raise AttributeError(
            "The 'up_vector' property is read-only and cannot be set. Instead, use 'up_axis' to set the up axis."
        )

    @property
    def gravity(self) -> wp.vec3:
        """Global/default gravity vector [m/s^2]."""
        return self._gravity_as_vector()

    @gravity.setter
    def gravity(self, value: Vec3) -> None:
        self._set_gravity(value)

    def _set_gravity(self, value: Vec3) -> None:
        gravity = np.asarray(value, dtype=np.float32)
        if gravity.shape != (3,):
            raise ValueError(f"Expected gravity with shape (3,), got {gravity.shape}")
        self._gravity = wp.vec3(*gravity)

    def _gravity_as_vector(self) -> wp.vec3:
        """Resolve gravity to a fresh vector so callers never alias builder state."""
        if self._gravity is None:
            return wp.vec3(*(-9.81 * component for component in self.up_vector))
        return wp.vec3(*self._gravity)

    @property
    def current_world(self) -> int:
        """Returns the builder-managed world context for subsequently added entities.

        A value of ``-1`` means newly added entities are global. Use
        :meth:`begin_world`, :meth:`end_world`, :meth:`add_world`, or
        :meth:`replicate` to manage world assignment.

        Returns:
            The current world index for newly added entities.
        """
        return self._current_world

    @current_world.setter
    def current_world(self, _):
        message = (
            "The 'current_world' property is read-only and cannot be set. "
            + "Use 'begin_world()', 'end_world()', 'add_world()', or "
            + "'replicate()' to manage worlds."
        )
        raise AttributeError(message)

    # region counts
    @property
    def shape_count(self):
        """
        The number of shapes in the model.
        """
        return len(self.shape_type)

    @property
    def body_count(self):
        """
        The number of rigid bodies in the model.
        """
        return len(self.body_q)

    @property
    def joint_count(self):
        """
        The number of joints in the model.
        """
        return len(self.joint_type)

    @property
    def particle_count(self):
        """
        The number of particles in the model.
        """
        return len(self.particle_q)

    @property
    def tri_count(self):
        """
        The number of triangles in the model.
        """
        return len(self.tri_poses)

    @property
    def tet_count(self):
        """
        The number of tetrahedra in the model.
        """
        return len(self.tet_poses)

    @property
    def edge_count(self):
        """
        The number of edges (for bending) in the model.
        """
        return len(self.edge_rest_angle)

    @property
    def spring_count(self):
        """
        The number of springs in the model.
        """
        return len(self.spring_rest_length)

    @property
    def attachment_particle_body_count(self) -> int:
        """The number of particle-body attachments in the model."""
        return len(self.attachment_particle_body_body)

    @property
    def muscle_count(self):
        """The number of muscles in the model.

        .. deprecated:: 1.9
            Legacy muscles are deprecated; see :meth:`add_muscle`.
        """
        return len(self.muscle_start)

    @property
    def articulation_count(self):
        """
        The number of articulations in the model.
        """
        return len(self.articulation_start)

    @staticmethod
    def _quat_from_axis_targets(t_x: float, t_y: float, t_z: float) -> tuple[float, float, float, float]:
        """Compose per-axis angles into a unit quaternion using extrinsic ZYX
        (yaw-pitch-roll) — equivalent to
        ``wp.quat_from_euler(wp.vec3(t_x, t_y, t_z), 2, 1, 0)``.

        Args:
            t_x: Rotation around X [rad].
            t_y: Rotation around Y [rad].
            t_z: Rotation around Z [rad].

        Returns:
            ``(qx, qy, qz, qw)`` in Newton/Warp's vector-first storage order.
        """
        import math  # noqa: PLC0415

        cx = math.cos(t_x * 0.5)
        sx = math.sin(t_x * 0.5)
        cy = math.cos(t_y * 0.5)
        sy = math.sin(t_y * 0.5)
        cz = math.cos(t_z * 0.5)
        sz = math.sin(t_z * 0.5)
        return (
            sx * cy * cz + cx * sy * sz,  # qx
            cx * sy * cz - sx * cy * sz,  # qy
            cx * cy * sz + sx * sy * cz,  # qz
            cx * cy * cz - sx * sy * sz,  # qw
        )

    # endregion

    def replicate(
        self,
        builder: ModelBuilder,
        copy_count: int | None = None,
        spacing: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        separate_worlds: bool = True,
        xforms: Sequence[Transform] | None = None,
        label_prefixes: Sequence[str | None] | None = None,
        world_count: int | None = None,
    ):
        """
        Replicates the given builder multiple times, offsetting each copy according to the supplied spacing.

        This method is useful for creating multiple instances of a sub-model (e.g., robots, scenes)
        arranged in a regular grid or along a line. Each copy is offset in space by a multiple of the
        specified spacing vector. By default, all entities from each copy are assigned to a new world,
        so copies do not collide with each other. With ``separate_worlds=False``, all copies are added
        to the current world context instead, as repeated :meth:`add_builder` calls would add them, and
        copies collide with each other.

        All copies are merged in a single batched pass, which is much faster than calling
        :meth:`add_world` or :meth:`add_builder` once per copy; subclass overrides of those methods are
        not invoked during replication. Merged entries may share objects with ``builder`` and across
        the copies; see :meth:`add_builder` for the supported life-cycle.

        .. deprecated:: 1.8
            ``world_count`` is deprecated. Use ``copy_count`` instead.

        Note:
            For visual separation of worlds, it is recommended to use the viewer's
            `set_world_offsets()` method instead of physical spacing. This improves numerical
            stability by keeping all worlds at the origin in the physics simulation. With
            ``separate_worlds=False``, this does not apply: copies share one world, so place them
            apart with ``spacing`` or ``xforms`` to keep them from starting in contact.

            Python's cyclic garbage collector is temporarily disabled during this operation.
            Its previous state is restored before returning or propagating an exception.

        .. important::
            Replication may replace the backing lists of attributes on this builder.
            References to list-valued attributes obtained before calling this method
            may become stale: they do not receive the replicated data, and mutations
            through them are not reflected by the builder. Reacquire attribute
            references from the builder after calling this method.

        .. important::
            To approximate mesh shapes, call
            :meth:`~newton.ModelBuilder.approximate_meshes` on ``builder`` before
            passing it here. Replication copies mesh references, so approximating
            first simplifies each mesh once and shares the result across all copies;
            approximating afterwards produces the same shared result but processes
            every replicated shape.

        .. tip::
            Add global entities (world ``-1``), such as a ground plane, before calling this method, and set attribute
            values shared by all copies on ``builder``. Adding entities or accessing per-entity attributes afterward
            converts each attribute it touches to a Python list, which slows down model building. Values that differ
            between copies must still be set on this builder after replication.

        Args:
            builder: The builder to replicate. All entities from this builder will be copied.
            copy_count: The number of copies to add.
            spacing: The spacing between each copy along each axis. Ignored when
                ``xforms`` is provided.
                For example, (5.0, 5.0, 0.0) arranges copies in a 2D grid in the XY plane.
                Defaults to (0.0, 0.0, 0.0).
            separate_worlds: Whether to assign each copy to a new world. If ``False``, add all
                copies to the current world context (see :attr:`current_world`) instead. Like
                :meth:`add_builder`, this then also replaces the current world's gravity, or this
                builder's gravity outside a world context, with the gravity of ``builder``.
            xforms: Optional sequence of transforms, one per copy, each applied as
                ``xform`` in :meth:`add_builder`. When provided, its length must equal
                ``copy_count``.
            label_prefixes: Optional prefix prepended to all labels from the source builder,
                one per copy, applied as :meth:`add_builder` applies its
                ``label_prefix``. Labels are joined with ``/``. A ``None`` entry leaves that
                copy's labels as they are in ``builder``; an empty source label remains
                unlabeled.
            world_count: Deprecated alias for ``copy_count``.

        Raises:
            TypeError: Neither or both of ``copy_count`` and ``world_count`` are supplied.
            RuntimeError: ``separate_worlds`` is ``True`` inside a world context.
            ValueError: ``xforms`` or ``label_prefixes`` does not have ``copy_count`` entries.
        """
        if world_count is not None:
            if copy_count is not None:
                raise TypeError("Specify only one of `copy_count` and `world_count`")
            warnings.warn(
                _REPLICATE_WORLD_COUNT_DEPRECATION_MSG,
                NewtonDeprecationWarning,
                stacklevel=_external_warning_stacklevel(),
            )
            copy_count = world_count
        elif copy_count is None:
            raise TypeError("ModelBuilder.replicate() missing required argument: 'copy_count'")

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            if copy_count < 0:
                return
            if xforms is not None and len(xforms) != copy_count:
                raise ValueError(f"xforms must contain {copy_count} entries, got {len(xforms)}")
            if label_prefixes is not None and len(label_prefixes) != copy_count:
                raise ValueError(f"label_prefixes must contain {copy_count} entries, got {len(label_prefixes)}")
            if copy_count == 0:
                return
            if separate_worlds and self.current_world != -1:
                raise RuntimeError(
                    f"Cannot begin a new world: already in world context (current_world={self.current_world}). "
                    "Call end_world() first, or pass separate_worlds=False to add the copies to the current world."
                )
            if xforms is None:
                if tuple(spacing) == (0, 0, 0):
                    xforms = [None] * copy_count
                else:
                    offsets = compute_world_offsets(copy_count, spacing, self.up_axis)
                    xforms = [wp.transform(offset, wp.quat_identity()) for offset in offsets]
            if label_prefixes is None:
                label_prefixes = [None] * copy_count

            if separate_worlds:
                worlds = list(range(self.world_count, self.world_count + copy_count))
            else:
                worlds = [self.current_world] * copy_count
            with self._raw_array_access():
                self._merge_builder_copies(builder, worlds, xforms, label_prefixes, array_backed=True)

            if separate_worlds:
                gravity = tuple(builder._gravity_as_vector())
                self.world_gravity.extend(wp.vec3(*gravity) for _ in range(copy_count))
                self.world_count += copy_count
            else:
                self._adopt_builder_gravity(builder)
        finally:
            if gc_was_enabled:
                gc.enable()

    def _copy_shape_filters(self, builder: ModelBuilder, worlds: np.ndarray, starts: np.ndarray) -> None:
        """Copy source exclusions and filter static shapes against world-joint child shapes across the merge."""
        template = builder._materialized_filter_template() if builder._shape_collision_filter_pairs else ()
        shared = len(worlds) > 1 and worlds[0] == worlds[-1]
        within_batch = shared or builder.world_count > 1
        with self._raw_array_access(), builder._raw_array_access():
            src_static = (
                builder._world_filter_shapes(-1, static=True) if within_batch or self.joint_children.get(-1) else []
            )
            src_children = (
                builder._world_filter_shapes(-1, static=False) if within_batch or self.body_shapes[-1] else []
            )
            world = int(worlds[0])
            static = self._world_filter_shapes(world, static=True) if src_children else []
            children = self._world_filter_shapes(world, static=False) if src_static else []
            extra = set()
            if builder.world_count > 1 and src_static and src_children:
                shape_world = builder.shape_world
                # Flattening source worlds makes previously disjoint shapes neighbors. Leave
                # previously compatible pairs alone: the caller may have removed them.
                extra = {
                    (min(a, b), max(a, b))
                    for a in src_static
                    if shape_world[a] >= 0
                    for b in src_children
                    if shape_world[b] not in (-1, shape_world[a])
                }
                if extra:
                    extra.difference_update((min(a, b), max(a, b)) for a, b in template)

        # Replay the flattening delta as a second block. The original template keeps its
        # identity across merges; every copy in this batch shares the same delta tuple.
        templates = tuple(t for t in (template, tuple(sorted(extra))) if t)
        shared = shared and bool(src_static and src_children)
        if not (templates or static or children or shared):
            return
        pairs = self._shape_collision_filter_pairs
        for world, start in zip(worlds.tolist(), starts.tolist(), strict=True):
            for local in templates:
                if isinstance(pairs, _BuilderShapeCollisionFilterPairs):
                    pairs.extend_offset(
                        local, start, world=world if world >= 0 else None, shape_count=builder.shape_count
                    )
                else:
                    pairs.extend((a + start, b + start) for a, b in local)
            for a in static:
                for b in src_children:
                    pairs.append((a, start + b))
            for a in children:
                for b in src_static:
                    pairs.append((a, start + b))
            if shared:
                static.extend(start + s for s in src_static)
                children.extend(start + s for s in src_children)

    def _merge_builder_copies(
        self,
        builder: ModelBuilder,
        worlds: Sequence[int],
        xforms: Sequence[Transform | None],
        label_prefixes: Sequence[str | None],
        array_backed: bool = False,
    ) -> None:
        if builder.up_axis != self.up_axis:
            raise ValueError("Cannot add a builder with a different up axis.")

        copy_count = len(worlds)
        if len(xforms) != copy_count or len(label_prefixes) != copy_count:
            raise ValueError("worlds, xforms, and label_prefixes must have the same length")

        worlds = np.asarray(worlds, dtype=np.int64)

        def normalize_xform(xform: Transform | None) -> wp.transform | None:
            if xform is None:
                return None
            xform = wp.transform(*xform)
            # Identity behaves as None: it is excluded from moved_copies, which keeps copies
            # bit-exact (identity transform_mul round-trips are not exact for free-root joint_q).
            return None if np.array_equal(np.asarray(xform), _IDENTITY_TRANSFORM) else xform

        xforms = [normalize_xform(xform) for xform in xforms]
        # Copies with a non-identity transform, as copy indices and (N, 7) float32 rows.
        moved_copies = np.asarray([i for i, xform in enumerate(xforms) if xform is not None], dtype=np.int64)
        moved_xforms = pack_transforms([xform for xform in xforms if xform is not None])
        # Moved copies whose rotation is not the identity; only these rotate velocities.
        rotated = ~np.all(moved_xforms[:, 3:] == _IDENTITY_ROTATION, axis=1)
        translations_only = not np.any(rotated)
        offsets = np.asarray(
            [np.zeros(3, dtype=np.float32) if xform is None else xform.p for xform in xforms], dtype=np.float32
        )

        def source_list(attr: str) -> list:
            values = getattr(builder, attr)
            # Tolerate array-valued fields assigned in place of lists (list-repeat and
            # extend would silently misbehave on ndarrays).
            return values if isinstance(values, list) else list(values)

        def rotate_vectors(rotation: np.ndarray, vectors: np.ndarray) -> None:
            # In-place SO(3) on (..., 3), with rotations (..., 4) broadcast against the
            # vectors. Translation is not applied: a pure offset must leave linear and
            # angular velocity unchanged. This keeps the cross-product form that velocity
            # copies have always used, so they stay bit-identical; poses go through
            # transform_multiply_rows(), which mirrors Warp's quat_rotate instead.
            q = np.asarray(rotation, dtype=np.float32)
            xyz = q[..., :3]
            w = q[..., 3:]
            t = 2.0 * np.cross(xyz, vectors)
            vectors += np.cross(xyz, t) + w * t

        def rotate_copies(values: np.ndarray) -> None:
            # Rotate the (..., 3) rows of each rotated copy in place, in float32 like Warp.
            rows = values.reshape((copy_count, -1, 3))
            rotated_copies = moved_copies[rotated]
            rotated_rows = rows[rotated_copies].astype(np.float32, copy=False)
            rows[rotated_copies] = quat_rotate_rows(moved_xforms[rotated, None, 3:], rotated_rows)

        counts = self._builder_merge_counts(builder)
        self._validate_builder_merge(builder, set(counts))
        # Values can change without a schema change, so check them before copying entities.
        for full_key, attr in builder.custom_attributes.items():
            if attr.frequency == Model.AttributeFrequency.WORLD:
                self._check_merged_world_values(full_key, attr.values)
        attribute_specs = self._builder_merge_attribute_specs()
        bases = self._builder_merge_counts(self)
        copy_range = np.arange(copy_count, dtype=np.int64)
        start_arrays = {kind: base + copy_range * counts[kind] for kind, base in bases.items()}
        self._copy_shape_filters(builder, worlds, start_arrays["shape"])

        array_starts = {}
        if array_backed:
            for attr, warp_dtype in _ARRAY_BACKED_ATTRIBUTE_DTYPES.items():
                spec = attribute_specs.get(attr)
                if spec is None or spec.compaction_policy != "generic":
                    continue
                prefix_values = getattr(self, attr)
                source_values = getattr(builder, attr)
                if len(prefix_values) == 0 and len(source_values) == 0:
                    continue

                prefix = np.asarray(prefix_values)
                source = np.asarray(source_values)
                populated = [values for values in (prefix, source) if len(values) > 0]
                scalar_dtype = getattr(warp_dtype, "_wp_scalar_type_", warp_dtype)
                numpy_dtype = np.result_type(wp.dtype_to_numpy(scalar_dtype), *(values.dtype for values in populated))
                shaped = source if len(source) > 0 else prefix
                element_shape = shaped.shape[1:] if shaped.ndim > 1 else ()
                existing = self._array_backed_attributes.get(attr)
                if len(source_values) > 0:
                    descriptor = _describe_array_backed_list(source_values[0])
                elif existing is not None:
                    descriptor = existing[1]
                else:
                    descriptor = _describe_array_backed_list(prefix_values[0])

                prefix = np.asarray(prefix, dtype=numpy_dtype)
                source = np.asarray(source, dtype=numpy_dtype)
                prefix = prefix.reshape((-1, *element_shape))
                source = source.reshape((-1, *element_shape))
                values = np.empty((len(prefix) + copy_count * len(source), *element_shape), dtype=numpy_dtype)
                values[: len(prefix)] = prefix
                values[len(prefix) :].reshape((copy_count, len(source), *element_shape))[:] = source
                self._set_array_backed_attribute(attr, values, descriptor)
                array_starts[attr] = len(prefix)

        muscle_point_base = array_starts.get("muscle_bodies", len(self.muscle_bodies))
        start_arrays["muscle_point"] = muscle_point_base + copy_range * len(builder.muscle_bodies)

        def starts(kind: str) -> np.ndarray:
            return start_arrays[kind]

        # Snapshot for self-composition; copied bindings use destination element IDs.
        visual_specs = tuple(builder._deformable_visual_meshes)
        visual_parent_kinds = {
            DeformableVisualMesh.Kind.PARTICLE: "particle",
            DeformableVisualMesh.Kind.TRIANGLE: "triangle",
            DeformableVisualMesh.Kind.TETRAHEDRON: "tetrahedron",
            DeformableVisualMesh.Kind.BODY: "body",
        }
        if visual_specs:
            for copy_index in range(copy_count):
                for spec in visual_specs:
                    merged = dict(spec)
                    prefix = label_prefixes[copy_index]
                    if prefix and spec["label"]:
                        merged["label"] = prefix + "/" + spec["label"]
                    parents = np.asarray(spec["parent"], dtype=np.int32)
                    parent_start = int(starts(visual_parent_kinds[spec["kind"]])[copy_index])
                    merged["parent"] = np.where(parents >= 0, parents + parent_start, parents)
                    if "_body_worlds" in spec:
                        merged["_body_worlds"] = np.full(len(parents), worlds[copy_index], dtype=np.int32)
                    if spec["kind"] == DeformableVisualMesh.Kind.BODY and np.any(parents < 0):
                        # World-fixed vertices need the same placement as static shapes.
                        local = np.array(spec["local_offsets"], dtype=np.float32, copy=True)
                        if xforms[copy_index] is not None:
                            xform = np.asarray(xforms[copy_index], dtype=np.float32)
                            fixed = parents < 0
                            local[fixed] = quat_rotate_rows(xform[3:], local[fixed]) + xform[:3]
                        merged["local_offsets"] = local
                    self._deformable_visual_meshes.append(merged)

        def extend_referenced(attr: str, dst: list | np.ndarray, values: Sequence[Any], kind: str) -> None:
            if len(values) == 0:
                return
            source = np.asarray(values, dtype=np.int64)
            if isinstance(dst, np.ndarray):
                target = dst[array_starts[attr] :].reshape((copy_count, *source.shape))
                target[:] = source
                reference_starts = np.asarray(starts(kind), dtype=dst.dtype).reshape((copy_count,) + (1,) * source.ndim)
                np.add(target, reference_starts, out=target, where=target >= 0)
                return
            if copy_count == 1:
                start = int(start_arrays[kind][0])
                dst.extend(np.where(source >= 0, source + start, source).tolist())
                return
            tiled = np.tile(source, (copy_count,) + (1,) * (source.ndim - 1))
            offset_shape = (copy_count * len(source),) + (1,) * (source.ndim - 1)
            offsets = np.repeat(starts(kind), len(source)).reshape(offset_shape)
            translated = np.where(tiled >= 0, tiled + offsets, tiled)
            dst.extend(translated.tolist())

        attribute_specs.pop("particle_q")
        if counts["particle"]:
            self.particle_max_velocity = builder.particle_max_velocity
            particle_q = np.tile(np.asarray(builder.particle_q, dtype=np.float32), (copy_count, 1))
            if not translations_only:
                rotate_copies(particle_q)
            particle_q += np.repeat(offsets, counts["particle"], axis=0)
            if "particle_q" in array_starts:
                self.particle_q[array_starts["particle_q"] :] = particle_q
            else:
                self.particle_q.extend(particle_q.tolist())

        if not translations_only:
            # tet_poses stores inverse(Dm), which becomes inverse(Dm) R^T: its rows rotate like vectors.
            for attr, warp_type in (("particle_qd", wp.vec3f), ("tet_poses", wp.mat33f)):
                source = getattr(builder, attr)
                if len(source) == 0:
                    continue
                attribute_specs.pop(attr)
                # Python floats stay float64 so copies that are not rotated keep them exact.
                packed = join_warp_values(source, warp_type)
                if packed is None:
                    packed = np.asarray(source, dtype=np.float64).reshape((-1, *warp_type._shape_))
                values = np.tile(packed, (copy_count, *(1,) * len(warp_type._shape_)))
                rotate_copies(values)
                # Keep the source element shape, e.g. Mat33 rows given as 9 flat floats.
                values = values.reshape((-1, *np.shape(source[0])))
                if attr in array_starts:
                    getattr(self, attr)[array_starts[attr] :] = values
                else:
                    descriptor = _describe_array_backed_list(source[0])
                    getattr(self, attr).extend(_materialize_array_backed_list(values, descriptor))

        shape_starts = starts("shape")
        body_starts = starts("body")

        material_ids = self._merge_material_registry(builder) if copy_count else ()
        if (
            counts["shape"]
            and copy_count
            and (builder._shape_material_id is not None or self._shape_material_id is not None)
        ):
            shape_material_ids = builder._shape_material_id
            if shape_material_ids is None:
                shape_material_ids = [-1] * counts["shape"]
            elif material_ids:
                shape_material_ids = [
                    material_ids[material] if material >= 0 else -1 for material in shape_material_ids
                ]
            self.shape_material_id.extend(shape_material_ids * copy_count)

        attribute_specs.pop("shape_transform")
        shape_transform_start = array_starts.get("shape_transform", int(bases["shape"]))
        if "shape_transform" not in array_starts:
            self.shape_transform.extend(source_list("shape_transform") * copy_count)
        if counts["shape"] and len(moved_copies):
            static_shapes = np.flatnonzero(np.asarray(builder.shape_body, dtype=np.int64) == -1)
            if len(static_shapes):
                source = pack_transforms([builder.shape_transform[shape] for shape in static_shapes.tolist()])
                transformed = transform_multiply_rows(moved_xforms[:, None], source[None])
                targets = shape_transform_start + moved_copies[:, None] * counts["shape"] + static_shapes[None]
                store_transform_rows(self.shape_transform, targets.ravel(), transformed.reshape(-1, 7))

        # Fixed cameras move with their copy, like static shapes.
        attribute_specs.pop("camera_transform")
        camera_transform_start = len(self.camera_transform)
        self.camera_transform.extend(source_list("camera_transform") * copy_count)
        if counts["camera"] and len(moved_copies):
            fixed_cameras = np.flatnonzero(np.asarray(builder.camera_body, dtype=np.int64) == -1)
            if len(fixed_cameras):
                source = pack_transforms([builder.camera_transform[camera] for camera in fixed_cameras.tolist()])
                transformed = transform_multiply_rows(moved_xforms[:, None], source[None])
                targets = camera_transform_start + moved_copies[:, None] * counts["camera"] + fixed_cameras[None]
                store_transform_rows(self.camera_transform, targets.ravel(), transformed.reshape(-1, 7))
        # Fixed lights move with their copy, like static shapes.
        attribute_specs.pop("light_transform")
        light_transform_start = len(self.light_transform)
        self.light_transform.extend(source_list("light_transform") * copy_count)
        if counts["light"] and len(moved_copies):
            fixed_lights = np.flatnonzero(np.asarray(builder.light_body, dtype=np.int64) == -1)
            if len(fixed_lights):
                source = pack_transforms([builder.light_transform[light] for light in fixed_lights.tolist()])
                transformed = transform_multiply_rows(moved_xforms[:, None], source[None])
                targets = light_transform_start + moved_copies[:, None] * counts["light"] + fixed_lights[None]
                store_transform_rows(self.light_transform, targets.ravel(), transformed.reshape(-1, 7))

        # World guides carry their own frame; body-local guides follow the placed body.
        world_guides = np.flatnonzero(np.asarray(builder.tendon_guide_body, dtype=np.int64) == -1)
        for name in ("tendon_guide_offset", "tendon_guide_axis"):
            attribute_specs.pop(name)
            start = int(bases["tendon_guide"])
            values = getattr(self, name)
            values.extend(source_list(name) * copy_count)
            is_offset = name == "tendon_guide_offset"
            if world_guides.size == 0 or (not is_offset and translations_only):
                continue
            source_vectors = np.asarray(getattr(builder, name), dtype=np.float32)[world_guides]
            for world_index, xform in enumerate(xforms):
                if xform is None:
                    continue
                transformed = source_vectors.copy()
                if not translations_only:
                    rotate_vectors(xform.q, transformed)
                if is_offset:
                    transformed += np.asarray(xform.p, dtype=np.float32)
                targets = start + world_index * counts["tendon_guide"] + world_guides
                for target, vector in zip(targets, transformed.tolist(), strict=True):
                    values[target] = tuple(vector)

        for body_start, shape_start in zip(body_starts, shape_starts, strict=True):
            for body, shapes in builder.body_shapes.items():
                translated_shapes = [shape + int(shape_start) for shape in shapes]
                if body == -1:
                    self.body_shapes[-1].extend(translated_shapes)
                else:
                    self.body_shapes[body + int(body_start)] = translated_shapes
            # Copies share the variant sets by identity.
            for body, body_variants in builder._body_variants.items():
                shifted = body_variants.shifted(int(shape_start))
                if material_ids:
                    shifted = replace(shifted, material_ids=tuple(material_ids[i] for i in shifted.material_ids))
                self._body_variants[body + int(body_start)] = shifted

        joint_starts = starts("joint")
        joint_coord_starts = starts("joint_coord")
        joint_dof_starts = starts("joint_dof")

        attribute_specs.pop("joint_X_p")
        attribute_specs.pop("joint_q")
        attribute_specs.pop("joint_qd")
        attribute_specs.pop("joint_target_q")
        attribute_specs.pop("joint_target_qd")
        joint_X_p_start = array_starts.get("joint_X_p", int(bases["joint"]))
        if "joint_X_p" not in array_starts:
            self.joint_X_p.extend(source_list("joint_X_p") * copy_count)
        joint_q_source = np.asarray(builder.joint_q, dtype=np.float32)
        joint_q = np.tile(joint_q_source, copy_count)
        # joint_qd is parent-frame. Free-root twists use the same rotation as joint_q
        # (xform conjugated by joint_X_p). Other joint velocities are unchanged.
        joint_qd_source = np.asarray(builder.joint_qd, dtype=np.float32)
        joint_qd = np.tile(joint_qd_source, copy_count)
        # float64 keeps the targets of joints that are not moved exact.
        joint_target_q_source = np.asarray(builder.joint_target_q, dtype=np.float64)
        joint_target_q = np.tile(joint_target_q_source, copy_count)
        joint_target_qd = np.tile(np.asarray(builder.joint_target_qd, dtype=np.float64), copy_count)
        if counts["joint"] and len(moved_copies):
            joint_types = np.asarray(builder.joint_type, dtype=np.int64)
            joint_parents = np.asarray(builder.joint_parent, dtype=np.int64)
            nonfree_roots = np.flatnonzero((joint_parents == -1) & (joint_types != int(JointType.FREE)))
            if len(nonfree_roots):
                source = pack_transforms([builder.joint_X_p[joint] for joint in nonfree_roots.tolist()])
                transformed = transform_multiply_rows(moved_xforms[:, None], source[None])
                targets = joint_X_p_start + moved_copies[:, None] * counts["joint"] + nonfree_roots[None]
                store_transform_rows(self.joint_X_p, targets.ravel(), transformed.reshape(-1, 7))

            free_roots = np.flatnonzero((joint_parents == -1) & (joint_types == int(JointType.FREE)))
            if len(free_roots):
                # Arrays below are shaped (moved copy, free root, ...).
                q_index = np.asarray(builder.joint_q_start, dtype=np.int64)[free_roots, None] + np.arange(7)
                qd_index = np.asarray(builder.joint_qd_start, dtype=np.int64)[free_roots, None] + np.arange(6)
                xform_prev = joint_q_source[q_index]
                X_pj = pack_transforms([builder.joint_X_p[joint] for joint in free_roots.tolist()])
                X_pj_inv = transform_inverse_rows(X_pj)
                xform_local = transform_multiply_rows(
                    transform_multiply_rows(X_pj_inv[None], moved_xforms[:, None]), X_pj[None]
                )
                coord_base = moved_copies[:, None, None] * counts["joint_coord"]
                joint_q[coord_base + q_index[None]] = transform_multiply_rows(xform_local, xform_prev[None])
                # Targets are parent-frame poses and twists, like the state.
                target_prev = joint_target_q_source[q_index].astype(np.float32)
                joint_target_q[coord_base + q_index[None]] = transform_multiply_rows(xform_local, target_prev[None])
                if np.any(rotated):
                    qd_targets = moved_copies[rotated, None, None] * len(joint_qd_source) + qd_index[None]
                    for values in (joint_qd, joint_target_qd):
                        twist = values[qd_targets].reshape((*qd_targets.shape[:2], 2, 3))
                        rotate_vectors(xform_local[rotated, :, None, 3:], twist)
                        values[qd_targets] = twist.reshape(qd_targets.shape)

        for attr, values in (
            ("joint_q", joint_q),
            ("joint_qd", joint_qd),
            ("joint_target_q", joint_target_q),
            ("joint_target_qd", joint_target_qd),
        ):
            if attr in array_starts:
                getattr(self, attr)[array_starts[attr] :] = values
            elif len(values):
                getattr(self, attr).extend(values.tolist())

        for copy_index, joint_start in enumerate(joint_starts.tolist()):
            body_start = int(body_starts[copy_index])
            for joint, (parent, child) in enumerate(
                zip(builder.joint_parent, builder.joint_child, strict=True), start=int(joint_start)
            ):
                new_parent = parent + body_start if parent != -1 else -1
                new_child = child + body_start
                self.joint_parents.setdefault(new_child, []).append((new_parent, joint))
                self.joint_children.setdefault(new_parent, []).append((new_child, joint))

        attribute_specs.pop("body_q")
        if counts["body"]:
            body_q_source = pack_transforms(builder.body_q)
            body_q = np.tile(body_q_source, (copy_count, 1))
            if translations_only:
                if np.any(offsets):
                    body_q[:, :3] += np.repeat(offsets, counts["body"], axis=0)
            elif len(moved_copies):
                body_q.reshape((copy_count, -1, 7))[moved_copies] = transform_multiply_rows(
                    moved_xforms[:, None], body_q_source[None]
                )
            if "body_q" in array_starts:
                self.body_q[array_starts["body_q"] :] = body_q
            else:
                # Own each transform without retaining per-row views into the tiled array.
                self.body_q.extend(wp.transform.from_buffer_copy(row) for row in body_q)

        # body_qd is a world-frame twist (linear, angular). Rotate both parts by the
        # copy rotation. An identity rotation, including translation-only copies, is
        # left bit-exact.
        attribute_specs.pop("body_qd")
        if counts["body"]:
            body_qd = np.tile(pack_warp_values(builder.body_qd, wp.spatial_vectorf), (copy_count, 1))
            if np.any(rotated):
                # Shaped (copy, body, linear/angular, 3); fancy indexing copies, so write back.
                twists = body_qd.reshape((copy_count, -1, 2, 3))
                rotated_twists = twists[moved_copies[rotated]]
                rotate_vectors(moved_xforms[rotated, None, None, 3:], rotated_twists)
                twists[moved_copies[rotated]] = rotated_twists
            if "body_qd" in array_starts:
                self.body_qd[array_starts["body_qd"] :] = body_qd
            else:
                self.body_qd.extend(wp.spatial_vector.from_buffer_copy(row) for row in body_qd)

        for attr, spec in attribute_specs.items():
            if spec.compaction_policy in {"world_start", "passthrough"}:
                continue
            source_values = getattr(builder, attr)
            if len(source_values) == 0:
                continue
            destination = getattr(self, attr)
            if attr in array_starts:
                if spec.references in {Model.AttributeFrequency.WORLD, "world"}:
                    source_count = counts.get(self._builder_frequency_key(spec.frequency), len(source_values))
                    destination[array_starts[attr] :] = np.repeat(worlds, source_count)
                elif spec.references is not None:
                    extend_referenced(
                        attr,
                        destination,
                        source_values,
                        self._builder_frequency_key(spec.references),
                    )
                continue

            source = source_list(attr)
            if spec.compaction_policy == "color_groups":
                kind = self._builder_frequency_key(spec.frequency)
                source_groups = [np.asarray(group, dtype=np.int64) for group in source]
                # Combine (size, chunk) plans per world and materialize once: same
                # composition as sequential add_world() merges in O(total) instead
                # of O(worlds^2). Destination chunks carry no offset (None).
                plan = [(len(group), [(group, None)]) for group in destination]
                for start in starts(kind).tolist():
                    plan = combine_independent_coloring_plan(
                        plan, [(len(group), [(group, start)]) for group in source_groups]
                    )
                merged_groups = []
                for _, chunks in plan:
                    parts = [group if offset is None else group + offset for group, offset in chunks]
                    merged_groups.append(parts[0] if len(parts) == 1 else np.concatenate(parts))
                setattr(self, attr, merged_groups)
            elif attr.endswith("_label"):
                for label_prefix in label_prefixes:
                    if label_prefix:
                        rooted = label_prefix + "/"
                        destination.extend([rooted + label if label else label for label in source])
                    else:
                        destination.extend(source)
            elif spec.references in {Model.AttributeFrequency.WORLD, "world"}:
                source_count = counts.get(self._builder_frequency_key(spec.frequency), len(source))
                destination.extend(np.repeat(worlds, source_count).tolist())
            elif spec.references is not None:
                extend_referenced(attr, destination, source, self._builder_frequency_key(spec.references))
            else:
                destination.extend(source * copy_count)

        self.joint_dof_count += copy_count * counts["joint_dof"]
        self.joint_coord_count += copy_count * counts["joint_coord"]
        self.joint_constraint_count += copy_count * counts["joint_constraint"]

        custom_attributes = self._prepare_builder_custom_attributes(builder)
        has_actuators = bool(builder._actuator_entries)
        has_power_supplies = bool(builder._power_supply_entries)
        # Transformers can observe actuators and power supplies merged by earlier copies.
        needs_ordered_merge = (has_actuators or has_power_supplies) and any(
            attr.values and attr.reference_value_transformer is not None for attr in custom_attributes.values()
        )
        if copy_count > 1 and not needs_ordered_merge:
            self._merge_builder_custom_attributes_copies(
                builder, counts, starts, worlds, label_prefixes, custom_attributes
            )
            if has_actuators or has_power_supplies:
                actuator_starts = starts("actuator").tolist()
                joint_dof_starts_list = joint_dof_starts.tolist()
                joint_coord_starts_list = joint_coord_starts.tolist()
                for copy_index, world in enumerate(worlds.tolist()):
                    act_offset = actuator_starts[copy_index]
                    if has_actuators:
                        self._merge_builder_actuators(
                            builder,
                            joint_dof_starts_list[copy_index],
                            joint_coord_starts_list[copy_index],
                            act_offset,
                        )
                    if has_power_supplies:
                        self._merge_builder_power_supplies(builder, act_offset, world)
        else:
            kinds = tuple(counts)
            offset_rows = np.stack([starts(kind) for kind in kinds], axis=1).tolist()
            for copy_index, world in enumerate(worlds.tolist()):
                entity_offsets = dict(zip(kinds, offset_rows[copy_index], strict=True))
                self._merge_builder_custom_attributes(
                    builder, entity_offsets, world, label_prefixes[copy_index], custom_attributes
                )
                if has_actuators:
                    self._merge_builder_actuators(
                        builder,
                        int(joint_dof_starts[copy_index]),
                        int(joint_coord_starts[copy_index]),
                        entity_offsets["actuator"],
                    )
                if has_power_supplies:
                    self._merge_builder_power_supplies(builder, entity_offsets["actuator"], world)
        self.actuator_count += copy_count * counts["actuator"]

        self._placement_filled_attribute_keys |= builder._placement_filled_attribute_keys
        eq_count = builder._equality_constraint_count
        if eq_count and len(moved_copies):
            eq_base = self._equality_constraint_count - copy_count * eq_count
            self._transform_world_equalities(builder, eq_base + moved_copies * eq_count, moved_xforms)

    def _transform_world_equalities(self, builder: ModelBuilder, starts: np.ndarray, xforms: np.ndarray) -> None:
        """Place the world-side equality frames of the copies of ``builder`` whose rows begin at ``starts``."""
        # Import locally to avoid a cycle while the public simulation package initializes.
        from ..solvers.mujoco.enums import EqType  # noqa: PLC0415
        from ..solvers.mujoco.equality import MJC_OBJ_BODY, MJC_OBJ_UNKNOWN  # noqa: PLC0415

        def source(name: str) -> list:
            return builder._eq_list(f"equality_constraint_{name}")

        def destination(name: str, targets: np.ndarray) -> list:
            attr = self._eq_attr(f"equality_constraint_{name}")
            if attr.values is None:
                attr.values = []
            if targets.max() >= len(attr.values):
                # Rows past the authored column get values, so one added later without this frame is no missed row.
                attr.values.extend([None] * (self._equality_constraint_count - len(attr.values)))
                self._placement_filled_attribute_keys.add(attr.key)
            return attr.values

        # Rows are selected once in the source; arrays below are shaped (moved copy, row, ...).
        kind, body1, body2 = (np.asarray(source(name)) for name in ("type", "body1", "body2"))
        on_bodies = np.isin(source("objtype"), (MJC_OBJ_UNKNOWN, MJC_OBJ_BODY))
        weld = on_bodies & (kind == EqType.WELD)
        world_first = np.flatnonzero(weld & (body1 < 0))
        world_second = np.flatnonzero(weld & (body1 >= 0) & (body2 < 0))
        anchored = np.concatenate((np.flatnonzero(on_bodies & (kind == EqType.CONNECT) & (body1 < 0)), world_second))

        if len(anchored):
            anchors = source("anchor")
            points = pack_warp_values([anchors[row] for row in anchored.tolist()], wp.vec3)
            points = quat_rotate_rows(xforms[:, None, 3:], points[None]) + xforms[:, None, :3]
            targets = starts[:, None] + anchored[None]
            values = destination("anchor", targets)
            for target, point in zip(targets.ravel().tolist(), points.reshape(-1, 3), strict=True):
                values[target] = wp.vec3.from_buffer_copy(point)
        welded = np.concatenate((world_first, world_second))
        if len(welded):
            relposes = source("relpose")
            poses = pack_transforms([relposes[row] for row in welded.tolist()])
            first = transform_multiply_rows(xforms[:, None], poses[None, : len(world_first)])
            # Match collapse_fixed_joints: body2's anchor moves, but relpose.p stays in body1.
            second = np.tile(poses[len(world_first) :], (len(xforms), 1, 1))
            second[..., 3:] = quat_multiply_rows(second[..., 3:], transform_inverse_rows(xforms)[:, None, 3:])
            targets = starts[:, None] + welded[None]
            placed = np.concatenate((first, second), axis=1)
            store_transform_rows(destination("relpose", targets), targets.ravel(), placed.reshape(-1, 7))

    def _model_value_key(self, attribute: CustomAttribute) -> int:
        """Return the value key of a ``ONCE`` or ``WORLD`` attribute in the current world context.

        ``WORLD`` keys are world indices, so outside a world context values belong to
        global world ``-1``.
        """
        return self.current_world if attribute.frequency == Model.AttributeFrequency.WORLD else 0

    def _check_merged_world_values(self, key: str, values: dict[int, Any] | None) -> None:
        """Reject different source ``WORLD`` values, which a merge into one destination world cannot keep."""
        if not values:
            return
        worlds = sorted(values)
        first = values[worlds[0]]
        if any(not self._custom_attribute_defaults_match(first, values[world]) for world in worlds[1:]):
            raise ValueError(
                f"Custom attribute '{key}' has different values for source worlds {worlds}, which merge into "
                "one destination world."
            )

    @staticmethod
    @functools.cache
    def _builder_frequency_key(frequency: Model.AttributeFrequency | str) -> str:
        return frequency.name.lower() if isinstance(frequency, Model.AttributeFrequency) else frequency

    @classmethod
    def _builder_merge_counts(cls, builder: ModelBuilder) -> dict[str, int]:
        counts = {}
        for frequency, count_attr in Model._ATTRIBUTE_FREQUENCY_COUNT_ATTRS.items():
            if frequency == Model.AttributeFrequency.WORLD:
                continue
            key = cls._builder_frequency_key(frequency)
            count = getattr(builder, count_attr, None)
            if count is not None:
                counts[key] = count
            elif key in cls._BUILDER_GROUP_REFERENCES:
                counts[key] = len(getattr(builder, f"{key}_label"))
        return counts

    @staticmethod
    def _base_builder_attributes() -> tuple[frozenset[str], frozenset[str]]:
        """(all, list-valued) attribute names of a plain ModelBuilder.

        Merge metadata is checked against this class-level snapshot so instance
        or subclass extras cannot change the merge schema.
        """
        if ModelBuilder._BASE_ATTRIBUTES is None:
            base = vars(ModelBuilder())
            ModelBuilder._BASE_ATTRIBUTES = frozenset(base)
            ModelBuilder._BASE_LIST_ATTRIBUTES = frozenset(
                name for name, value in base.items() if isinstance(value, list)
            )
        return ModelBuilder._BASE_ATTRIBUTES, ModelBuilder._BASE_LIST_ATTRIBUTES

    @classmethod
    def _builder_merge_attribute_specs(cls) -> dict[str, Model.AttributeSpec]:
        # Stored in cls.__dict__ (not functools.cache) so dynamically created
        # subclasses stay collectable.
        specs = cls.__dict__.get("_MERGE_ATTRIBUTE_SPEC_CACHE")
        if specs is None:
            specs = cls._MERGE_ATTRIBUTE_SPEC_CACHE = cls._build_builder_merge_attribute_specs()
        # Copy: the merge pops entries it handles manually.
        return dict(specs)

    @classmethod
    def _build_builder_merge_attribute_specs(cls) -> dict[str, Model.AttributeSpec]:
        """Build and validate the merge schema from class-level constants; cached
        per class by :meth:`_builder_merge_attribute_specs`."""
        base_attributes, list_attributes = cls._base_builder_attributes()
        specs = {name: spec for name, spec in Model._CORE_ATTRIBUTE_SPECS.items() if name in list_attributes}
        specs.update(cls._BUILDER_ATTRIBUTE_SPECS)
        declared_builder_attributes = set(cls._BUILDER_ATTRIBUTE_SPECS)

        for group, references in cls._BUILDER_GROUP_REFERENCES.items():
            specs[f"{group}_label"] = Model.AttributeSpec(group)
            specs[f"{group}_world"] = Model.AttributeSpec(group, references=Model.AttributeFrequency.WORLD)
            declared_builder_attributes.update((f"{group}_label", f"{group}_world"))
            for suffix, reference in references.items():
                name = f"_{group}_{suffix}"
                specs[name] = Model.AttributeSpec(
                    group,
                    references=reference,
                    compaction_policy="range_start" if suffix.endswith("_start") else "end",
                )
                declared_builder_attributes.add(name)

        stale = declared_builder_attributes.difference(base_attributes)
        if stale:
            raise RuntimeError(f"ModelBuilder merge metadata references missing attributes: {sorted(stale)}")

        non_lists = {
            name
            for name in declared_builder_attributes
            if name != "_shape_collision_filter_pairs" and name not in list_attributes
        }
        if non_lists:
            raise RuntimeError(f"ModelBuilder merge attributes must remain lists: {sorted(non_lists)}")

        missing = list_attributes.difference(specs)
        if missing:
            raise RuntimeError(f"ModelBuilder list attributes are missing merge metadata: {sorted(missing)}")
        return {name: specs[name] for name in list_attributes}

    @staticmethod
    def _is_integer_scalar(value: Any) -> bool:
        """True for Python, NumPy, and Warp integer scalars (index-like values)."""
        return isinstance(value, (int, np.integer)) or wp.types.type_is_int(type(value))

    @staticmethod
    def _custom_attribute_defaults_match(existing: Any, incoming: Any) -> bool:
        # Repeated merges of one source compare identical objects; skip the
        # slow element-wise equality of Warp value types.
        if existing is incoming:
            return True
        try:
            matches = existing == incoming
            if hasattr(matches, "__iter__") and not isinstance(matches, (str, bytes)):
                # np.all also reduces multidimensional comparisons, such as of matrices.
                matches = np.all(matches)
        except (ValueError, TypeError):
            return False
        return bool(matches)

    def _validate_builder_merge(self, builder: ModelBuilder, entity_kinds: set[str]) -> None:
        # Replication merges the same handful of source builders once per world, and this
        # check is pure schema validation: it compares custom-attribute specs and defaults,
        # which cannot change unless one of the two registries changes. Both are versioned,
        # so a repeat merge of an unchanged pair is skipped. Without this the element-wise
        # equality on Warp-typed defaults runs once per attribute per world.
        # ``valid_references`` only ever grows as merges accumulate frequency counts, so a
        # pair that validated before still validates.
        cache_key = (self._custom_schema_epoch, builder._custom_schema_epoch, frozenset(entity_kinds))
        validated = _MERGE_VALIDATION_CACHE.setdefault(self, weakref.WeakKeyDictionary())
        if validated.get(builder) == cache_key:
            return

        custom_references = set(self._custom_frequency_counts) | set(builder._custom_frequency_counts)
        valid_references = entity_kinds | custom_references
        references_resolved = True

        for freq_key, frequency in builder.custom_frequencies.items():
            existing = self.custom_frequencies.get(freq_key)
            if existing is not None and not self._custom_frequency_specs_match(existing, frequency):
                raise ValueError(
                    f"Custom frequency '{freq_key}' is already registered with different callbacks or metadata."
                )

        for full_key, attr in builder.custom_attributes.items():
            merged = self.custom_attributes.get(full_key)
            if merged is not None:
                if not self._custom_attribute_specs_match(merged, attr):
                    raise ValueError(f"Custom attribute '{full_key}' already exists with incompatible spec")
                self._adopt_custom_attribute_notify_flags(merged, attr)
                if not self._custom_attribute_defaults_match(merged.default, attr.default):
                    raise ValueError(
                        f"Custom attribute '{full_key}' default mismatch when merging builders: "
                        f"existing={merged.default}, incoming={attr.default}"
                    )

            reference = Model._normalize_attribute_reference(attr.references)
            reference_key = None if reference is None else self._builder_frequency_key(reference)
            reference_domains = entity_kinds if isinstance(reference, Model.AttributeFrequency) else custom_references
            if reference_key not in (None, "world") and reference_key not in reference_domains:
                unused_custom_reference = (
                    isinstance(reference, str)
                    and isinstance(attr.frequency, str)
                    and not attr.values
                    and builder._custom_frequency_counts.get(attr.frequency, 0) == 0
                )
                if unused_custom_reference:
                    references_resolved = False
                else:
                    raise ValueError(
                        f"Unknown references value '{attr.references}'. "
                        f"Valid values are: {sorted(entity_kinds)} or custom frequencies."
                    )

            if (
                attr.values
                and not isinstance(attr.frequency, str)
                and attr.frequency
                not in (
                    Model.AttributeFrequency.ONCE,
                    Model.AttributeFrequency.WORLD,
                )
            ):
                frequency = attr.frequency.name.lower()
                if frequency not in valid_references:
                    raise ValueError(
                        f"Unknown frequency '{frequency}'. "
                        f"Valid values are: {sorted(entity_kinds)} or custom frequencies."
                    )

        for key, finalizer in builder._custom_attribute_model_finalizers.items():
            existing = self._custom_attribute_model_finalizers.get(key)
            if existing is not None and existing is not finalizer:
                raise ValueError(
                    f"Custom attribute finalizer '{key}' is already registered with a different callback "
                    f"({existing!r} != {finalizer!r})."
                )

        # Adding rows does not change the schema epoch. Recheck deferred references
        # on the next merge so default-only rows cannot bypass validation.
        if references_resolved:
            validated[builder] = cache_key

    def add_articulation(
        self, joints: list[int], label: str | None = None, custom_attributes: dict[str, Any] | None = None
    ):
        """
        Adds an articulation to the model from a list of joint indices.

        The articulation is a set of joints that must be contiguous and monotonically increasing.
        Some functions, such as forward kinematics :func:`newton.eval_fk`, are parallelized over articulations.

        Args:
            joints: List of joint indices to include in the articulation. Must be contiguous and monotonic.
            label: The label of the articulation. If None, a default label will be created.
            custom_attributes: Dictionary of custom attribute values for ARTICULATION frequency attributes.

        Raises:
            ValueError: If joints are not contiguous, not monotonic, or belong to different worlds.

        Example:
            .. code-block:: python

                link1 = builder.add_link(...)
                link2 = builder.add_link(...)
                link3 = builder.add_link(...)

                joint1 = builder.add_joint_revolute(parent=-1, child=link1)
                joint2 = builder.add_joint_revolute(parent=link1, child=link2)
                joint3 = builder.add_joint_revolute(parent=link2, child=link3)

                # Create articulation from the joints
                builder.add_articulation([joint1, joint2, joint3])
        """
        if not joints:
            raise ValueError("Cannot create an articulation with no joints")

        # Sort joints to ensure we can validate them properly
        sorted_joints = sorted(joints)

        # Validate joints are monotonically increasing (no duplicates)
        if sorted_joints != joints:
            raise ValueError(
                f"Joints must be provided in monotonically increasing order. Got {joints}, expected {sorted_joints}"
            )

        # Validate joints are contiguous
        for i in range(1, len(sorted_joints)):
            if sorted_joints[i] != sorted_joints[i - 1] + 1:
                raise ValueError(
                    f"Joints must be contiguous. Got indices {sorted_joints}, but there is a gap between "
                    f"{sorted_joints[i - 1]} and {sorted_joints[i]}. Create all joints for an articulation "
                    f"before creating joints for another articulation."
                )

        # Validate all joints exist and don't already belong to an articulation
        for joint_idx in joints:
            if joint_idx < 0 or joint_idx >= len(self.joint_type):
                raise ValueError(
                    f"Joint index {joint_idx} is out of range. Valid range is 0 to {len(self.joint_type) - 1}"
                )
            if self.joint_articulation[joint_idx] >= 0:
                existing_art = self.joint_articulation[joint_idx]
                raise ValueError(
                    f"Joint {joint_idx} ('{self.joint_label[joint_idx]}') already belongs to articulation {existing_art} "
                    f"('{self.articulation_label[existing_art]}'). Each joint can only belong to one articulation."
                )

        # Validate all joints belong to the same world (current world)
        for joint_idx in joints:
            if joint_idx < len(self.joint_world) and self.joint_world[joint_idx] != self.current_world:
                raise ValueError(
                    f"Joint {joint_idx} belongs to world {self.joint_world[joint_idx]}, but current world is "
                    f"{self.current_world}. All joints in an articulation must belong to the same world."
                )

        # Basic tree structure validation (check for cycles, single parent)
        # Build a simple tree structure check - each child should have only one parent in this articulation
        child_to_parent = {}
        for joint_idx in joints:
            child = self.joint_child[joint_idx]
            parent = self.joint_parent[joint_idx]
            if child in child_to_parent and child_to_parent[child] != parent:
                raise ValueError(
                    f"Body {child} has multiple parents in this articulation: {child_to_parent[child]} and {parent}. "
                    f"This creates an invalid tree structure. Loop-closing joints must not be part of an articulation."
                )
            child_to_parent[child] = parent

        # Validate that only root bodies (parent == -1) can be kinematic
        self._validate_kinematic_articulation_joints(joints)

        # Store the articulation using the first joint's index as the start
        articulation_idx = self.articulation_count
        self.articulation_start.append(sorted_joints[0])
        self.articulation_end.append(sorted_joints[-1] + 1)
        self.articulation_label.append(label or f"articulation_{articulation_idx}")
        self.articulation_world.append(self.current_world)

        # Mark all joints as belonging to this articulation
        for joint_idx in joints:
            self.joint_articulation[joint_idx] = articulation_idx

        # Process custom attributes for this articulation
        if custom_attributes:
            self._process_custom_attributes(
                entity_index=articulation_idx,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.ARTICULATION,
            )

    def _record_curve_deformable_object(
        self,
        label: str | None,
        body_range: tuple[int, int],
        joint_range: tuple[int, int],
    ) -> None:
        """Register a curve as an addressable, world-tagged deformable object."""
        if self._curve_object_recording_suppressed:
            return
        label = label or f"curve_{len(self.curve_label)}"
        self.curve_label.append(label)
        self.curve_world.append(self.current_world)
        self._curve_body_start.append(body_range[0])
        self._curve_body_end.append(body_range[1])
        self._curve_joint_start.append(joint_range[0])
        self._curve_joint_end.append(joint_range[1])

    @contextmanager
    def _suppress_curve_object_recording(self) -> Iterator[None]:
        """Let internal callers record complete curves instead of their construction parts."""
        self._curve_object_recording_suppressed += 1
        try:
            yield
        finally:
            self._curve_object_recording_suppressed -= 1

    def _record_surface_deformable_object(
        self,
        label: str | None,
        particle_range: tuple[int, int],
        tri_range: tuple[int, int],
        edge_range: tuple[int, int],
    ) -> None:
        """Register a surface as an addressable, world-tagged deformable object."""
        label = label or f"surface_{len(self.surface_label)}"
        self.surface_label.append(label)
        self.surface_world.append(self.current_world)
        self._surface_particle_start.append(particle_range[0])
        self._surface_particle_end.append(particle_range[1])
        self._surface_tri_start.append(tri_range[0])
        self._surface_tri_end.append(tri_range[1])
        self._surface_edge_start.append(edge_range[0])
        self._surface_edge_end.append(edge_range[1])

    def _record_volume_deformable_object(
        self,
        label: str | None,
        particle_range: tuple[int, int],
        tet_range: tuple[int, int],
    ) -> None:
        """Register a volume as an addressable, world-tagged deformable object."""
        label = label or f"volume_{len(self.volume_label)}"
        self.volume_label.append(label)
        self.volume_world.append(self.current_world)
        self._volume_particle_start.append(particle_range[0])
        self._volume_particle_end.append(particle_range[1])
        self._volume_tet_start.append(tet_range[0])
        self._volume_tet_end.append(tet_range[1])

    def _record_point_set_deformable_object(self, label: str | None, particle_range: tuple[int, int]) -> None:
        """Register a point set as an addressable, world-tagged deformable object."""
        label = label or f"point_set_{len(self.point_set_label)}"
        self.point_set_label.append(label)
        self.point_set_world.append(self.current_world)
        self._point_set_particle_start.append(particle_range[0])
        self._point_set_particle_end.append(particle_range[1])

    # region importers
    def add_urdf(
        self,
        source: str,
        *,
        xform: Transform | None = None,
        floating: bool | None = None,
        base_joint: dict | None = None,
        parent_body: int = -1,
        scale: float = 1.0,
        hide_visuals: bool = False,
        parse_visuals_as_colliders: bool = False,
        up_axis: AxisType = Axis.Z,
        force_show_colliders: bool = False,
        enable_self_collisions: bool = True,
        ignore_inertial_definitions: bool = False,
        joint_ordering: Literal["bfs", "dfs"] | None = "dfs",
        bodies_follow_joint_ordering: bool = True,
        collapse_fixed_joints: bool = False,
        collapse_massless_fixed_root: bool = False,
        mesh_maxhullvert: int | None = None,
        force_position_velocity_actuation: bool = False,
        override_root_xform: bool = False,
        joint_damping_mode: Literal["passive", "drive"] = "passive",
        package_dirs: list[str] | None = None,
    ):
        """
        Parses a URDF file and adds the bodies and joints to the given ModelBuilder.

        Args:
            source: URDF filename, local ``file:`` URI, ``package://`` or ``model://`` URI, or XML content.
            package_dirs: Extra package roots for source and asset URIs; for ``package://robot/...``,
                supply the directory containing ``robot``. Requires ``newton[importers]``.
                Roots supplement environment paths without guaranteed precedence or restricting access.
                Plain relative paths use the URDF directory; file URIs require an absolute local path.
            xform: The transform to apply to the root body. If None, the transform is set to identity.
                If ``parent_body`` is set, ``xform`` is expressed in that body's frame
                instead of the world frame.
            override_root_xform: If ``True``, the articulation root's world-space
                transform is replaced by ``xform`` instead of being composed with it,
                preserving only the internal structure (relative body positions). Useful
                for cloning articulations at explicit positions. When a ``base_joint`` is
                specified, ``xform`` is applied as the full parent transform (including
                rotation) rather than splitting position/rotation. Not intended for
                sources containing multiple articulations, as all roots would be placed
                at the same ``xform``. Defaults to ``False``.
            floating: Controls the base joint type for the root body.

                - ``None`` (default): Uses format-specific default (creates a FIXED joint for URDF).
                - ``True``: Creates a FREE joint with 6 DOF (3 translation + 3 rotation). Only valid when
                  ``parent_body == -1`` since FREE joints must connect to world frame.
                - ``False``: Creates a FIXED joint (0 DOF).

                Cannot be specified together with ``base_joint``.
            base_joint: Custom joint specification for connecting the root body to the world
                (or to ``parent_body`` if specified). This parameter enables hierarchical composition with
                custom mobility. Dictionary with joint parameters as accepted by
                :meth:`ModelBuilder.add_joint` (e.g., joint type, axes, limits, stiffness).

                Cannot be specified together with ``floating``.
            parent_body: Parent body index for hierarchical composition. If specified, attaches the
                imported root body to this existing body, making them part of the same kinematic articulation.
                The connection type is determined by ``floating`` or ``base_joint``. If ``-1`` (default),
                the root connects to the world frame. **Restriction**: Only the most recently added
                articulation can be used as parent; attempting to attach to an older articulation will raise
                a ``ValueError``.

                .. note::
                   Valid combinations of ``floating``, ``base_joint``, and ``parent_body``:

                   .. list-table::
                      :header-rows: 1
                      :widths: 15 15 15 55

                      * - floating
                        - base_joint
                        - parent_body
                        - Result
                      * - ``None``
                        - ``None``
                        - ``-1``
                        - Format default (URDF: FIXED joint)
                      * - ``True``
                        - ``None``
                        - ``-1``
                        - FREE joint to world (6 DOF)
                      * - ``False``
                        - ``None``
                        - ``-1``
                        - FIXED joint to world (0 DOF)
                      * - ``None``
                        - ``{dict}``
                        - ``-1``
                        - Custom joint to world (e.g., D6)
                      * - ``False``
                        - ``None``
                        - ``body_idx``
                        - FIXED joint to parent body
                      * - ``None``
                        - ``{dict}``
                        - ``body_idx``
                        - Custom joint to parent body (e.g., D6)
                      * - *explicitly set*
                        - *explicitly set*
                        - *any*
                        - ❌ Error: mutually exclusive (cannot specify both)
                      * - ``True``
                        - ``None``
                        - ``body_idx``
                        - ❌ Error: FREE joints require world frame

            scale: The scaling factor to apply to the imported mechanism.
            hide_visuals: If True, hide visual shapes.
            parse_visuals_as_colliders: If True, the geometry defined under the `<visual>` tags is used for collision handling instead of the `<collision>` geometries.
            up_axis: The up axis of the URDF. This is used to transform the URDF to the builder's up axis. It also determines the up axis of capsules and cylinders in the URDF. The default is Z.
            force_show_colliders: If True, the collision shapes are always shown, even if there are visual shapes.
            enable_self_collisions: If True, self-collisions are enabled.
            ignore_inertial_definitions: If True, the inertial parameters defined in the URDF are ignored and the inertia is calculated from the shape geometry.
            joint_ordering: The ordering of the joints in the simulation. Can be either "bfs" or "dfs" for breadth-first or depth-first search, or ``None`` to keep joints in the order in which they appear in the URDF. Default is "dfs".
            bodies_follow_joint_ordering: If True, the bodies are added to the builder in the same order as the joints (parent then child body). Otherwise, bodies are added in the order they appear in the URDF. Default is True.
            collapse_fixed_joints: If True, fixed joints are removed and the respective bodies are merged.
            collapse_massless_fixed_root: If True, collapse only the massless fixed-joint chain below an imported free root body. Ignored when ``collapse_fixed_joints`` is True.
            mesh_maxhullvert: Maximum vertices for convex hull approximation of meshes.
            force_position_velocity_actuation: If True and both position (stiffness) and velocity
                (damping) gains are non-zero, joints use :attr:`~newton.JointTargetMode.POSITION_VELOCITY` actuation mode.
                If False (default), actuator modes are inferred per joint via :func:`newton.JointTargetMode.from_gains`:
                :attr:`~newton.JointTargetMode.POSITION` if stiffness > 0, :attr:`~newton.JointTargetMode.VELOCITY` if only
                damping > 0, :attr:`~newton.JointTargetMode.EFFORT` if a drive is present but both gains are zero
                (direct torque control), or :attr:`~newton.JointTargetMode.NONE` if no drive/actuation is applied.
            joint_damping_mode: How to interpret URDF ``<dynamics damping>``.
                ``"passive"`` (default) imports it into ``joint_damping`` and keeps drive
                damping at ``default_joint_cfg.target_kd``. ``"drive"`` imports it
                into ``joint_target_kd``; absent values use ``default_joint_cfg.target_kd``.
                In drive mode, passive damping uses ``default_joint_cfg.damping``
                for revolute, prismatic, and planar joints.
                XPBD/VBD do not consume passive joint damping.
        """
        from ..utils.import_urdf import parse_urdf  # noqa: PLC0415

        return parse_urdf(
            self,
            source,
            xform=xform,
            floating=floating,
            base_joint=base_joint,
            parent_body=parent_body,
            scale=scale,
            hide_visuals=hide_visuals,
            parse_visuals_as_colliders=parse_visuals_as_colliders,
            up_axis=up_axis,
            force_show_colliders=force_show_colliders,
            enable_self_collisions=enable_self_collisions,
            ignore_inertial_definitions=ignore_inertial_definitions,
            joint_ordering=joint_ordering,
            bodies_follow_joint_ordering=bodies_follow_joint_ordering,
            collapse_fixed_joints=collapse_fixed_joints,
            collapse_massless_fixed_root=collapse_massless_fixed_root,
            mesh_maxhullvert=mesh_maxhullvert,
            force_position_velocity_actuation=force_position_velocity_actuation,
            override_root_xform=override_root_xform,
            joint_damping_mode=joint_damping_mode,
            package_dirs=package_dirs,
        )

    def add_usd(
        self,
        source: str | UsdStage,
        *,
        xform: Transform | None = None,
        floating: bool | None = None,
        base_joint: dict | None = None,
        parent_body: int = -1,
        only_load_enabled_rigid_bodies: bool = False,
        only_load_enabled_joints: bool = True,
        joint_drive_gains_scaling: float = 1.0,
        verbose: bool = False,
        ignore_paths: list[str] | None = None,
        collapse_fixed_joints: bool = False,
        enable_self_collisions: bool = True,
        apply_up_axis_from_stage: bool = False,
        root_path: str = "/",
        joint_ordering: Literal["bfs", "dfs"] | None = "dfs",
        bodies_follow_joint_ordering: bool = True,
        skip_mesh_approximation: bool = False,
        load_sites: bool = True,
        load_cameras: bool = True,
        load_lights: bool = True,
        load_visual_shapes: bool = True,
        load_static_visual_shapes: bool = True,
        hide_collision_shapes: bool = False,
        force_show_colliders: bool = False,
        parse_mujoco_options: bool = True,
        mesh_maxhullvert: int | None = None,
        schema_resolvers: list[SchemaResolver] | None = None,
        force_position_velocity_actuation: bool = False,
        convert_mjc_equality_constraints: bool = True,
        override_root_xform: bool = False,
        legacy_margin_gap: bool = False,
        legacy_ignore_paths: bool = False,
        return_deformable_results: bool = False,
        allow_unsafe_torch_checkpoints: bool = False,
    ) -> dict[str, Any]:
        """Parses a Universal Scene Description (USD) stage and adds rigid bodies, particles, soft bodies, shapes, and joints to the given ModelBuilder.

        The USD description has to be either a path (file name or URL), or an existing USD stage instance that implements the `Stage <https://openusd.org/dev/api/class_usd_stage.html>`_ interface.

        See :ref:`usd_parsing` for more information.

        Args:
            source: The file path to the USD file, or an existing USD stage instance.
            xform: The transform to apply to the entire scene.
                If ``parent_body`` is set, imported bodies are placed relative to that
                body's frame; static shapes still use ``xform`` in the world frame.
            override_root_xform: If ``True``, the articulation root's world-space
                transform is replaced by ``xform`` instead of being composed with it,
                preserving only the internal structure (relative body positions). Useful
                for cloning articulations at explicit positions. Not intended for sources
                containing multiple articulations, as all roots would be placed at the
                same ``xform``. Defaults to ``False``.
            floating: Controls the base joint type for the root body (bodies not connected as
                a child to any joint).

                - ``None`` (default): Uses format-specific default (creates a FREE joint for USD bodies without joints).
                - ``True``: Creates a FREE joint with 6 DOF (3 translation + 3 rotation). Only valid when
                  ``parent_body == -1`` since FREE joints must connect to world frame.
                - ``False``: Creates a FIXED joint (0 DOF).

                Cannot be specified together with ``base_joint``.
            base_joint: Custom joint specification for connecting the root body to the world
                (or to ``parent_body`` if specified). This parameter enables hierarchical composition with
                custom mobility. Dictionary with joint parameters as accepted by
                :meth:`ModelBuilder.add_joint` (e.g., joint type, axes, limits, stiffness).

                Cannot be specified together with ``floating``.
            parent_body: Parent body index for hierarchical composition. If specified, attaches the
                imported root body to this existing body, making them part of the same kinematic articulation.
                The connection type is determined by ``floating`` or ``base_joint``. If ``-1`` (default),
                the root connects to the world frame. **Restriction**: Only the most recently added
                articulation can be used as parent; attempting to attach to an older articulation will raise
                a ``ValueError``.

                .. note::
                   Valid combinations of ``floating``, ``base_joint``, and ``parent_body``:

                   .. list-table::
                      :header-rows: 1
                      :widths: 15 15 15 55

                      * - floating
                        - base_joint
                        - parent_body
                        - Result
                      * - ``None``
                        - ``None``
                        - ``-1``
                        - Format default (USD: FREE joint for bodies without joints)
                      * - ``True``
                        - ``None``
                        - ``-1``
                        - FREE joint to world (6 DOF)
                      * - ``False``
                        - ``None``
                        - ``-1``
                        - FIXED joint to world (0 DOF)
                      * - ``None``
                        - ``{dict}``
                        - ``-1``
                        - Custom joint to world (e.g., D6)
                      * - ``False``
                        - ``None``
                        - ``body_idx``
                        - FIXED joint to parent body
                      * - ``None``
                        - ``{dict}``
                        - ``body_idx``
                        - Custom joint to parent body (e.g., D6)
                      * - *explicitly set*
                        - *explicitly set*
                        - *any*
                        - ❌ Error: mutually exclusive (cannot specify both)
                      * - ``True``
                        - ``None``
                        - ``body_idx``
                        - ❌ Error: FREE joints require world frame

            only_load_enabled_rigid_bodies: If True, only rigid bodies which do not have `physics:rigidBodyEnabled` set to False are loaded. With OpenUSD 26.11 or newer, disabled rigid bodies are never loaded, since OpenUSD assigns their colliders and joints to the nearest enabled ancestor body.
            only_load_enabled_joints: If True, only joints which do not have `physics:jointEnabled` set to False are loaded.
            joint_drive_gains_scaling: The default scaling of the PD control gains (stiffness and damping), if not set in the PhysicsScene with as "newton:joint_drive_gains_scaling".
            verbose: If True, log additional information about the parsed USD file. Default is False.
            ignore_paths: A list of regular expressions matched against the start of each prim path (:func:`re.match`).
                Rigid bodies and joints are imported as if the matching prims were not on the stage. A joint to an
                ignored body is dropped, and bodies that lose their connection to the rest of an articulation stay
                in the model with their own base joint, chosen by ``floating`` and ``base_joint`` as for any body
                without a joint. Add their paths to ``ignore_paths`` to drop them as well.
            collapse_fixed_joints: If True, fixed joints are removed and the respective bodies are merged. Only considered if not set on the PhysicsScene as "newton:collapse_fixed_joints".
            enable_self_collisions: Default for whether self-collisions are enabled for all shapes within an articulation. Resolved via the schema resolver from ``newton:selfCollisionEnabled`` (NewtonArticulationRootAPI) or ``physxArticulation:enabledSelfCollisions`` on the articulation root, or on the cable ``BasisCurves`` prim for cable-owned articulations; if neither is authored, this value takes precedence.
            apply_up_axis_from_stage: If True, the up axis of the stage will be used to set :attr:`newton.ModelBuilder.up_axis`. Otherwise, the stage will be rotated such that its up axis aligns with the builder's up axis. Default is False.
            root_path: The USD path to import, defaults to "/". Bound physics materials
                outside this subtree are resolved without importing unrelated bodies
                or shapes.
            joint_ordering: The ordering of the joints in the simulation. Can be either "bfs" or "dfs" for breadth-first or depth-first search, or ``None`` to keep joints in the order in which they appear in the USD; an articulation that is split into several parts lists its joints part by part, the part attached to the world first. Default is "dfs".
            bodies_follow_joint_ordering: If True, the bodies are added to the builder in the same order as the joints (parent then child body). Otherwise, bodies are added in the order they appear in the USD. Default is True.
            skip_mesh_approximation: If True, mesh approximation is skipped. Otherwise, meshes are approximated according to the ``physics:approximation`` attribute defined on the UsdPhysicsMeshCollisionAPI (if it is defined), using the settings from :attr:`~newton.ModelBuilder.default_mesh_approximation_cfg`. Default is False.
            load_sites: If True, sites (prims with ``NewtonSiteAPI`` or ``MjcSiteAPI``) are loaded as non-colliding reference points. If False, sites are ignored. Default is True.
            load_cameras: If True, perspective ``UsdGeom.Camera`` prims are added as model cameras
                (see :meth:`~newton.ModelBuilder.add_camera`), attached to their nearest imported rigid-body
                ancestor or fixed in the world. A camera rendered by one ``UsdRender.Product`` has its aperture
                conformed to the product's image format and takes its pixel aspect ratio (the resolution
                itself stays with the sensor); a camera rendered by several products with different image
                formats keeps its authored aperture with square pixels. An unauthored ``clippingRange`` uses the USD fallback of ``(1, 1000000)`` scene
                units, a 1 m near plane in meter-scale stages. Orthographic cameras are skipped and logged.
                Default is True.
            load_lights: If True, ``UsdLux.DistantLight`` and ``UsdLux.SphereLight`` prims are added as model
                lights (see :meth:`~newton.ModelBuilder.add_light`), attached to their nearest imported rigid-body
                ancestor or fixed in the world. Distant lights become directional lights; sphere lights become
                point lights, or spot lights when ``UsdLux.ShapingAPI`` limits their cone or sets a focus. The intensity is
                ``inputs:intensity * 2 ** inputs:exposure``, imported unchanged: physically scaled values, such as
                the ``DistantLight`` fallback of 50000, saturate the color output of
                :class:`~newton.sensors.SensorCamera` unless :attr:`~newton.Model.light_intensity` is rescaled.
                Invisible lights are imported disabled. Other light types (e.g. dome and rect lights) are skipped
                and logged. Default is True.
            load_visual_shapes: If True, non-physics visual geometry is loaded. If False, visual-only shapes are ignored (sites are still controlled by ``load_sites``). Default is True.
                Also imports experimental deformable visual meshes; see :ref:`usd-deformable-visual-import`.
            load_static_visual_shapes: If True, supported visual-only geometry outside
                rigid-body hierarchies is loaded as static shapes when
                ``load_visual_shapes`` is also True. Default is True.
            hide_collision_shapes: If True, collision shapes on bodies that already
                have visual-only geometry are hidden unconditionally, regardless of
                whether the collider has authored PBR material data. Default is False.
            force_show_colliders: If True, collision shapes get the VISIBLE flag
                regardless of whether visual shapes exist on the same body. Note that
                ``hide_collision_shapes=True`` still suppresses the VISIBLE flag for
                colliders on bodies with visual-only geometry. Default is False.
            parse_mujoco_options: Whether MuJoCo solver options from the PhysicsScene should be parsed. If False, solver options are not loaded and custom attributes retain their default values; the scene's ``mjc:flag:filterparent``, which sets ``collision_filter_parent`` on imported joints that do not author ``physics:collisionEnabled``, is then ignored as well. Default is True.
            convert_mjc_equality_constraints: Whether MuJoCo CONNECT and WELD equality schemas should be converted to
                Newton loop joints while preserving MuJoCo equality metadata for SolverMuJoCo. A weld becomes a FIXED
                loop joint, or a BALL loop joint when its ``torquescale`` is 0 (see "Link-break welds and MuJoCo
                welds" in the articulation docs). If False, they are preserved only in the
                ``mujoco:equality_constraint`` custom-attribute namespace and finalize under
                ``model.mujoco.equality_constraint_*``. Joint equalities are always preserved this way.
            mesh_maxhullvert: Maximum vertices for convex hull approximation of meshes. Note that an authored ``newton:maxHullVertices`` attribute on any shape with a ``NewtonMeshCollisionAPI`` will take priority over this value.
            schema_resolvers: Resolver instances in priority order. Default is to only parse Newton-specific attributes.
                Schema resolvers collect per-prim "solver-specific" attributes, see :ref:`schema_resolvers` for more information.
                These include namespaced attributes such as ``newton:*``, ``physx*``
                (e.g., ``physxScene:*``, ``physxRigidBody:*``, ``physxSDFMeshCollision:*``), and ``mjc:*`` that
                are authored in the USD but not strictly required to build the simulation. This is useful for
                inspection, experimentation, or custom pipelines that read these values via
                ``result["schema_attrs"]`` returned from ``parse_usd()``.

                .. experimental::

                    The ``schema_resolvers`` argument may change without prior notice.
            force_position_velocity_actuation: If True and both stiffness (kp) and damping (kd)
                are non-zero, joints use :attr:`~newton.JointTargetMode.POSITION_VELOCITY` actuation mode.
                If False (default), actuator modes are inferred per joint via :func:`newton.JointTargetMode.from_gains`:
                :attr:`~newton.JointTargetMode.POSITION` if stiffness > 0, :attr:`~newton.JointTargetMode.VELOCITY` if only
                damping > 0, :attr:`~newton.JointTargetMode.EFFORT` if a drive is present but both gains are zero
                (direct torque control), or :attr:`~newton.JointTargetMode.NONE` if no drive/actuation is applied.
                A USD ``MjcActuator`` in MuJoCo's position or velocity shape on a DOF whose drive has both gains zero sets
                the mode from its own gains instead of :attr:`~newton.JointTargetMode.EFFORT`, and a warning is logged.
            legacy_margin_gap: If True, restore pre-MuJoCo-3.9 import behavior
                where ``shape_margin`` is computed as ``mjc_margin - mjc_gap``.
                Use for USD files authored against MuJoCo <= 3.8. Defaults to
                False (identity translation matching MuJoCo 3.9 semantics).
            legacy_ignore_paths: Temporary migration option. If True, an ``ignore_paths`` match that cuts an
                articulation is handled as in earlier releases: a joint to a body ignored by
                a path without ``.*`` is attached to the world instead of being dropped, and with
                ``bodies_follow_joint_ordering=True`` a body left without joints is not imported when its
                articulation keeps other joints. With ``bodies_follow_joint_ordering=False`` such a body is
                imported in an articulation labeled like the articulation root, without the root's custom
                attributes, instead of one labeled with the body path. Defaults to False.

                .. deprecated:: 1.9
                    Enabling this temporary flag emits a :class:`~newton.NewtonDeprecationWarning`. Add the bodies
                    that should be dropped to ``ignore_paths``, and use ``floating=False`` or ``base_joint`` to
                    attach the remaining bodies to the world.

            return_deformable_results: If True, include the experimental deformable entries in the
                returned mapping (``path_cable_map`` / ``path_cloth_map`` / ``path_soft_map`` / ``path_deformable_visual_map`` /
                ``path_attachment_map`` and the matching ``path_*_attrs``). Off by default, so the
                default return shape carries no deformable additions.
            allow_unsafe_torch_checkpoints: Allow USD neural actuators to reference
                Torch checkpoints. Only use this for trusted USD assets and
                checkpoints: loading a Torch checkpoint may execute code during
                :meth:`newton.ModelBuilder.finalize`. Defaults to ``False``.

                .. deprecated:: 1.8
                    Torch checkpoints are deprecated; export the network to ONNX.

        Returns:
            .. experimental::

               ``return_deformable_results`` and its conditional result entries are experimental and
               may change or be removed without prior notice.

            When ``return_deformable_results=True``, imported deformable (cable/cloth/volume) element
            ranges are returned by prim path in the ``path_cable_map`` / ``path_cloth_map`` /
            ``path_soft_map`` entries below, and the material attributes as authored in the
            matching ``path_*_attrs`` entries. The map entries are build-time snapshots of the
            builder immediately after this call (already remapped when this call collapses fixed
            joints); they are not live selections, and a later ``replicate()``, ``add_builder()``,
            or other structural mutation is outside their contract. The ``path_*_attrs`` entries
            hold authored or resolved source values (``material`` as authored,
            ``resolved_density`` as used), while the map entries and ``joint_indices`` inside
            ``path_attachment_attrs`` are realized builder indices; ``unsupported_reason`` is
            diagnostic text, not a stable code, and a prim absent from a realized map may still
            appear in the authored metadata.

            ``path_particle_map`` is always returned. It maps each imported
            ``UsdGeom.Points`` prim carrying ``NewtonPointsDeformableSimAPI`` whose
            governing ``PhysicsDeformableBodyAPI`` resolves to a
            ``NewtonMPMSceneAPI`` owner to its half-open ``[start, end)`` builder
            particle range. These ranges are build-time snapshots and are not
            updated by later structural builder mutations.
            Each resolved whole-prim or point-``GeomSubset`` physics material must
            apply ``NewtonMPMMaterialAPI``, ``PhysicsMaterialAPI``, or
            ``PhysicsVolumeDeformableMaterialAPI``. MPM elasticity is read from
            ``newton:mpm:youngsModulus`` and ``newton:mpm:poissonsRatio``. After
            unit conversion, Young's modulus is in Pa and density is in kg/m^3.
            Unbound Points use Newton's registered material defaults and
            ``ModelBuilder.default_shape_cfg`` density. All Points imported by one
            call must resolve to the same MPM scene; unrelated PhysicsScenes
            and particle systems are ignored. ``particle_scene_path`` contains the
            governing ``UsdPhysics.Scene`` prim path, or ``None`` when no particles
            are imported.

            Particle widths are diameters. Newton converts each radius as
            ``width / 2`` after applying stage units and the prim's uniform world
            scale; converted widths and radii are in meters. Authored
            ``newton:masses`` take precedence over body mass or density, then
            material density. The deprecated ``physics:masses`` name is read,
            with a deprecation warning, when ``newton:masses`` is unauthored.
            Density-derived mass uses
            ``physics:density * width**3``; converted masses are in kilograms.
            Without widths, it uses ``ModelBuilder.default_particle_radius`` and a
            support width of twice that radius. Non-uniform scale or shear is
            rejected because one scalar width cannot preserve a spherical particle
            under that transform.

            Visual meshes load or generate normals through :func:`newton.usd.get_mesh`.
            Sharp shading can duplicate vertices in :attr:`Model.shape_source`,
            including for untextured meshes. Collision-only loads do not request
            normals, and visual expansion preserves source mass properties. Use
            :func:`newton.usd.get_mesh` with ``load_normals=False`` when source
            vertex sharing is required for geometry processing.

            The returned mapping has the following entries:

            .. list-table::
                :widths: 25 75

                * - ``"fps"``
                  - USD stage frames per second
                * - ``"duration"``
                  - Difference between end time code and start time code of the USD stage
                * - ``"up_axis"``
                  - :class:`Axis` representing the stage's up axis ("X", "Y", or "Z")
                * - ``"path_body_map"``
                  - Mapping from prim path (str) of a rigid body prim (e.g. that implements the PhysicsRigidBodyAPI) to the respective body index in :class:`~newton.ModelBuilder`
                * - ``"path_joint_map"``
                  - Mapping from prim path (str) of a joint prim (e.g. that implements the PhysicsJointAPI) to the respective joint index in :class:`~newton.ModelBuilder`
                * - ``"path_shape_map"``
                  - Mapping from prim path (str) of the UsdGeom to the respective shape index in :class:`~newton.ModelBuilder`
                * - ``"path_shape_scale"``
                  - Mapping from prim path (str) of the UsdGeom to its respective 3D world scale
                * - ``"path_camera_map"``
                  - Mapping from prim path (str) of an imported ``UsdGeom.Camera`` to the respective camera index in :class:`~newton.ModelBuilder`
                * - ``"path_light_map"``
                  - Mapping from prim path (str) of an imported ``UsdLux`` light to the respective light index in :class:`~newton.ModelBuilder`
                * - ``"path_particle_map"``
                  - Mapping from an imported particle-simulation ``UsdGeom.Points`` prim path to its half-open ``(particle_start, particle_end)`` builder range
                * - ``"path_cable_map"``
                  - Mapping from prim path (str) of a curve deformable (cable) to its ``(body_indices, joint_indices)`` lists. Curves welded into a rod graph report empty joints (the joints belong to the shared graph articulation). Present only with ``return_deformable_results=True``.
                * - ``"path_cloth_map"``
                  - Mapping from prim path (str) of a surface deformable (cloth) to its ``[start, end)`` index ranges, keyed ``"particle"`` / ``"tri"`` / ``"edge"``. Present only with ``return_deformable_results=True``.
                * - ``"path_soft_map"``
                  - Mapping from prim path (str) of a soft body (a volume deformable, or a legacy bare TetMesh) to its ``[start, end)`` index ranges, keyed ``"particle"`` / ``"tet"``. Present only with ``return_deformable_results=True``.
                * - ``"path_deformable_visual_map"``
                  - Mapping from graphics Mesh prim path (str) to its index in :attr:`Model.deformable_visual_meshes`. Includes only successfully imported visual meshes. Present only with ``return_deformable_results=True``. The indices describe this import, not copies created by later builder composition or replication.
                * - ``"path_cable_attrs"``
                  - Mapping from prim path (str) of a curve deformable (cable) to its validated, solver-neutral cable import metadata (``material``, ``resolved_density``, ``closed``). ``material`` contains supported per-mode structural values before per-joint discretization: stretch/shear stiffness [N] and damping [N·s]; bend/twist stiffness [N·m²] and damping [N·m²·s]. ``graph_component`` is present only for curves successfully welded into the same rod graph; curves in one graph share the identifier. Present only with ``return_deformable_results=True``.
                * - ``"path_cloth_attrs"``
                  - Mapping from prim path (str) of a surface deformable (cloth) to its as-authored, solver-neutral attributes (``material`` moduli, ``resolved_density``). Present only with ``return_deformable_results=True``.
                * - ``"path_soft_attrs"``
                  - Mapping from prim path (str) of a soft body (a volume deformable, or a legacy bare TetMesh) to its as-authored, solver-neutral attributes (``resolved_density``). Present only with ``return_deformable_results=True``.
                * - ``"path_attachment_map"``
                  - Mapping from prim path (str) of a supported cable ``PhysicsAttachment`` prim to the created joint indices. Cloth/volume particle-body attachments are not joints and are listed only in ``path_attachment_attrs``. Curve-to-curve ``point``->``point`` junctions are consumed as rod-graph topology and are absent from this mapping. Present only with ``return_deformable_results=True``.
                * - ``"path_attachment_attrs"``
                  - Mapping from prim path (str) of a ``PhysicsAttachment`` prim to its parsed, solver-neutral attributes and any unsupported reason. Imported cloth/volume attachments list their particle-body attachment indices under ``"attachment_particle_body_indices"``. Junctions consumed as rod-graph topology are absent here as well. Present only with ``return_deformable_results=True``.
                * - ``"mass_unit"``
                  - The stage's Kilograms Per Unit (KGPU) definition (1.0 by default)
                * - ``"linear_unit"``
                  - The stage's Meters Per Unit (MPU) definition (1.0 by default)
                * - ``"scene_attributes"``
                  - Dictionary of all attributes applied to the PhysicsScene prim
                * - ``"physics_scene_path"``
                  - Prim path of the PhysicsScene selected during import, or ``None`` if no PhysicsScene was found
                * - ``"collapse_results"``
                  - Dictionary returned by :meth:`newton.ModelBuilder.collapse_fixed_joints` if ``collapse_fixed_joints`` is True, otherwise None.
                * - ``"physics_dt"``
                  - The resolved physics scene time step (float or None)
                * - ``"schema_attrs"``
                  - Dictionary of collected per-prim schema attributes (dict)
                * - ``"max_solver_iterations"``
                  - The resolved maximum solver iterations (int or None)
                * - ``"particle_scene_path"``
                  - Governing ``UsdPhysics.Scene`` prim path for imported particle simulation geometry, or ``None`` when no particles are imported
                * - ``"path_body_relative_transform"``
                  - Mapping from prim path to relative transform for bodies merged via ``collapse_fixed_joints``
                * - ``"path_original_body_map"``
                  - Mapping from prim path to original body index before ``collapse_fixed_joints``
                * - ``"actuator_count"``
                  - Number of external actuators parsed from the USD stage
        """
        from ..utils.import_usd import parse_usd  # noqa: PLC0415

        return parse_usd(
            self,
            source,
            xform=xform,
            floating=floating,
            base_joint=base_joint,
            parent_body=parent_body,
            only_load_enabled_rigid_bodies=only_load_enabled_rigid_bodies,
            only_load_enabled_joints=only_load_enabled_joints,
            joint_drive_gains_scaling=joint_drive_gains_scaling,
            verbose=verbose,
            ignore_paths=ignore_paths,
            collapse_fixed_joints=collapse_fixed_joints,
            enable_self_collisions=enable_self_collisions,
            apply_up_axis_from_stage=apply_up_axis_from_stage,
            root_path=root_path,
            joint_ordering=joint_ordering,
            bodies_follow_joint_ordering=bodies_follow_joint_ordering,
            skip_mesh_approximation=skip_mesh_approximation,
            load_sites=load_sites,
            load_cameras=load_cameras,
            load_lights=load_lights,
            load_visual_shapes=load_visual_shapes,
            load_static_visual_shapes=load_static_visual_shapes,
            hide_collision_shapes=hide_collision_shapes,
            force_show_colliders=force_show_colliders,
            parse_mujoco_options=parse_mujoco_options,
            mesh_maxhullvert=mesh_maxhullvert,
            schema_resolvers=schema_resolvers,
            force_position_velocity_actuation=force_position_velocity_actuation,
            convert_mjc_equality_constraints=convert_mjc_equality_constraints,
            override_root_xform=override_root_xform,
            legacy_margin_gap=legacy_margin_gap,
            legacy_ignore_paths=legacy_ignore_paths,
            return_deformable_results=return_deformable_results,
            allow_unsafe_torch_checkpoints=allow_unsafe_torch_checkpoints,
        )

    def add_mjcf(
        self,
        source: str,
        *,
        xform: Transform | None = None,
        floating: bool | None = None,
        base_joint: dict | None = None,
        parent_body: int = -1,
        armature_scale: float = 1.0,
        scale: float = 1.0,
        hide_visuals: bool = False,
        parse_visuals_as_colliders: bool = False,
        parse_meshes: bool = True,
        parse_sites: bool = True,
        parse_cameras: bool = True,
        parse_lights: bool = True,
        parse_visuals: bool = True,
        parse_mujoco_options: bool = True,
        up_axis: AxisType = Axis.Z,
        ignore_names: Sequence[str] = (),
        ignore_classes: Sequence[str] = (),
        visual_classes: Sequence[str] = ("visual",),
        collider_classes: Sequence[str] = ("collision",),
        no_class_as_colliders: bool = True,
        force_show_colliders: bool = False,
        enable_self_collisions: bool = True,
        ignore_inertial_definitions: bool = False,
        collapse_fixed_joints: bool = False,
        collapse_massless_fixed_root: bool = False,
        verbose: bool = False,
        skip_equality_constraints: bool = False,
        convert_mjc_equality_constraints: bool = True,
        convert_3d_hinge_to_ball_joints: bool = False,
        mesh_maxhullvert: int | None = None,
        ctrl_direct: bool = False,
        path_resolver: Callable[[str | None, str], str] | None = None,
        override_root_xform: bool = False,
        legacy_margin_gap: bool = False,
    ):
        """
        Parses MuJoCo XML (MJCF) file and adds the bodies and joints to the given ModelBuilder.
        MuJoCo-specific custom attributes are registered on the builder automatically.
        Importing ``<dcmotor>`` actuators requires the optional ``mujoco-core`` package
        (included in ``newton[sim]``) to resolve native defaults, and raises
        :class:`ImportError` if it is unavailable. Other MJCF import remains independent of MuJoCo.

        Geom material defaults and RGBA are preserved. Meshes also retain base-color textures
        (the ``texture`` attribute or ``rgb``/``rgba`` layers) and non-negative ``roughness``
        and ``metallic`` values. Texture paths are retained for lazy loading by renderers.
        RGB bindings take precedence over RGBA bindings, including inherited defaults.
        MJCF textures default to a white tint. Without an MJCF color or base-color texture,
        mesh-file appearance and primitive palette colors are retained for compatibility.
        Other PBR texture layers are not imported.

        A body's hinge and slide joints are merged into one Newton joint. See the
        :ref:`limitations of merged MJCF joints <mjcf-merged-joints>` for anchor selection, warnings, and deprecations.

        Args:
            source: The filename of the MuJoCo file to parse, or the MJCF XML string content.
            xform: The transform to apply to the imported mechanism.
                If ``parent_body`` is set, imported bodies are placed relative to that
                body's frame; static shapes still use ``xform`` in the world frame.
            override_root_xform: If ``True``, the articulation root's world-space
                transform is replaced by ``xform`` instead of being composed with it,
                preserving only the internal structure (relative body positions). Useful
                for cloning articulations at explicit positions. Not intended for sources
                containing multiple articulations, as all roots would be placed at the
                same ``xform``. Defaults to ``False``.
            floating: Controls the base joint type for the root body.

                - ``None`` (default): Uses format-specific default (honors ``<freejoint>`` tags in MJCF,
                  otherwise creates a FIXED joint).
                - ``True``: Creates a FREE joint with 6 DOF (3 translation + 3 rotation). Only valid when
                  ``parent_body == -1`` since FREE joints must connect to world frame. A root that already
                  has an MJCF free joint keeps that joint's parameters.
                - ``False``: Creates a FIXED joint (0 DOF).

                Cannot be specified together with ``base_joint``.
            base_joint: Custom joint specification for connecting the root body to the world
                (or to ``parent_body`` if specified). This parameter enables hierarchical composition with
                custom mobility. Dictionary with joint parameters as accepted by
                :meth:`ModelBuilder.add_joint` (e.g., joint type, axes, limits, stiffness).

                Cannot be specified together with ``floating``.
            parent_body: Parent body index for hierarchical composition. If specified, attaches the
                imported root body to this existing body, making them part of the same kinematic articulation.
                The connection type is determined by ``floating`` or ``base_joint``. If ``-1`` (default),
                the root connects to the world frame. **Restriction**: Only the most recently added
                articulation can be used as parent; attempting to attach to an older articulation will raise
                a ``ValueError``.

                .. note::
                   Valid combinations of ``floating``, ``base_joint``, and ``parent_body``:

                   .. list-table::
                      :header-rows: 1
                      :widths: 15 15 15 55

                      * - floating
                        - base_joint
                        - parent_body
                        - Result
                      * - ``None``
                        - ``None``
                        - ``-1``
                        - Format default (MJCF: honors ``<freejoint>``, else FIXED)
                      * - ``True``
                        - ``None``
                        - ``-1``
                        - FREE joint to world (6 DOF)
                      * - ``False``
                        - ``None``
                        - ``-1``
                        - FIXED joint to world (0 DOF)
                      * - ``None``
                        - ``{dict}``
                        - ``-1``
                        - Custom joint to world (e.g., D6)
                      * - ``False``
                        - ``None``
                        - ``body_idx``
                        - FIXED joint to parent body
                      * - ``None``
                        - ``{dict}``
                        - ``body_idx``
                        - Custom joint to parent body (e.g., D6)
                      * - *explicitly set*
                        - *explicitly set*
                        - *any*
                        - ❌ Error: mutually exclusive (cannot specify both)
                      * - ``True``
                        - ``None``
                        - ``body_idx``
                        - ❌ Error: FREE joints require world frame

            armature_scale: Scaling factor to apply to the MJCF-defined joint armature values.
            scale: The scaling factor to apply to the imported mechanism.
            hide_visuals: If True, hide visual shapes after loading them (affects visibility, not loading).
            parse_visuals_as_colliders: If True, the geometry defined under the `visual_classes` tags is used for collision handling instead of the `collider_classes` geometries.
            parse_meshes: Whether geometries of type `"mesh"` should be parsed. If False, geometries of type `"mesh"` are ignored.
            parse_sites: Whether sites (non-colliding reference points) should be parsed. If False, sites are ignored.
            parse_cameras: Whether ``<camera>`` elements should be added as model cameras (see
                :meth:`~newton.ModelBuilder.add_camera`). Tracking cameras (``track``, ``trackcom``,
                ``targetbody``, ``targetbodycom``) are imported as fixed mounts on their body, which match
                MuJoCo only at the initial pose, and are logged at debug level. Orthographic cameras are
                skipped and logged. Default is True.
            parse_lights: Whether ``<light>`` elements should be added as model lights (see
                :meth:`~newton.ModelBuilder.add_light`). ``diffuse`` becomes the light color at intensity 1,
                ``cutoff`` and ``exponent`` become the spot cone angle and focus, and ``attenuation``,
                ``castshadow`` and ``active`` are kept. Tracking lights (``mode`` other than ``fixed``) are
                imported as fixed mounts on their body, which match MuJoCo only at the initial pose (lights
                that target a body are aimed at its initial position), and are logged at debug level. With
                ``parent_body``, worldbody lights follow the parent body. Image-based lights are skipped and
                logged. Default is True.
            parse_visuals: Whether visual geometries (non-collision shapes) should be loaded. If False, visual shapes are not loaded (different from `hide_visuals` which loads but hides them). Default is True.
            parse_mujoco_options: Whether solver options from the MJCF `<option>` tag should be parsed. If False, solver options are not loaded and custom attributes retain their default values; the ``gravity`` and ``filterparent`` flags, which change the Newton model rather than a solver option, are then ignored as well. Default is True.
            up_axis: The up axis of the MuJoCo scene. The default is Z up.
            ignore_names: A list of regular expressions. Geoms and sites with a name matching one of the regular expressions will be ignored.
            ignore_classes: A list of regular expressions. Geoms and sites with a ``class`` matching one of the regular expressions will be ignored, as will bodies with a matching ``childclass`` and everything nested in them.
            visual_classes: A list of regular expressions. Visual geometries with a class matching one of the regular expressions will be parsed.
            collider_classes: A list of regular expressions. Collision geometries with a class matching one of the regular expressions will be parsed.
            no_class_as_colliders: If True, geometries without a class are parsed as collision geometries. If False, geometries without a class are parsed as visual geometries.
            force_show_colliders: If True, the collision shapes are always shown, even if there are visual shapes.
                Collider planes in MJCF groups 0-2 remain visible even when this is False.
            enable_self_collisions: If True, self-collisions are enabled. ``<option><flag filterparent="disable"/>``
                additionally lets parent and child bodies collide by importing their joints with
                ``collision_filter_parent=False``; ``enable_self_collisions=False`` still disables every collision
                between the imported shapes.
            ignore_inertial_definitions: If True, the inertial parameters defined in the MJCF are ignored and the inertia is calculated from the shape geometry.
            collapse_fixed_joints: If True, fixed joints are removed and the respective bodies are merged.
            collapse_massless_fixed_root: If True, collapse only the massless fixed-joint chain below an imported free root body. Ignored when ``collapse_fixed_joints`` is True.
            verbose: If True, log additional information about parsing the MJCF.
            skip_equality_constraints: Whether <equality> tags should be parsed. If True, equality constraints are ignored.
            convert_mjc_equality_constraints: Whether MuJoCo CONNECT and WELD equality constraints should be converted to
                Newton loop joints while preserving MuJoCo equality metadata for SolverMuJoCo. A weld becomes a FIXED
                loop joint, or a BALL loop joint when its ``torquescale`` is 0 (see "Link-break welds and MuJoCo
                welds" in the articulation docs). If False, they are preserved only in the
                ``mujoco:equality_constraint`` custom-attribute namespace and finalize under
                ``model.mujoco.equality_constraint_*``. Joint equalities are always preserved this way.
            convert_3d_hinge_to_ball_joints: If True, series of three hinge joints are converted to a single ball joint.
                Nonzero scalar spring rest coordinates cannot be preserved by this conversion; it warns and uses
                an identity rest orientation. Default is False.
            mesh_maxhullvert: Maximum vertices for convex hull approximation of meshes.
            ctrl_direct: If True, all actuators use :attr:`~newton.solvers.SolverMuJoCo.CtrlSource.CTRL_DIRECT` mode
                where control comes directly from ``control.mujoco.ctrl`` (MuJoCo-native behavior).
                See :ref:`custom_attributes` for details on custom attributes. If False (default), position/velocity
                actuators use :attr:`~newton.solvers.SolverMuJoCo.CtrlSource.JOINT_TARGET` mode where control comes
                from :attr:`newton.Control.joint_target_q` and :attr:`newton.Control.joint_target_qd`.
                A scalar ``gear`` on a one-DOF (hinge or slide) position/velocity actuator is folded into the
                joint-target drive, so the targets stay in joint units: the actuator is imported with unit gear, ``kp``,
                ``kv``, ``damping`` and ``armature`` are scaled by ``gear**2``, ``forcerange`` by ``gear`` and ``ctrlrange``
                by ``1 / gear`` (bounds swapped for a negative ``gear``). Position/velocity actuators whose gear cannot be
                folded (a gear on a multi-DOF joint, a vector gear or a zero gear) are imported as
                :attr:`~newton.solvers.SolverMuJoCo.CtrlSource.CTRL_DIRECT` so that MuJoCo applies the gear.
                For position-only joint-target drives using ``dampratio``, constructing
                :class:`~newton.solvers.SolverMuJoCo` initializes zero entries in
                :attr:`newton.Model.joint_target_kd` with the resolved damping coefficients.
                Subsequent damping edits use ``joint_target_kd`` as usual.
                This does not apply to ``CTRL_DIRECT`` actuators: their gains stay in the MuJoCo actuator (in actuator
                units), and ``joint_target_kd`` is neither written nor read for them.
            path_resolver: Callback to resolve file paths. Takes (base_dir, file_path) and returns a resolved path. For <include> elements, can return either a file path or XML content directly. For asset elements (mesh, texture, etc.), must return an absolute file path. By default, assets are searched relative to the main model with the compiler asset directory, then relative to the included file without that directory prefix, and finally relative to the included file with it. Custom resolvers receive the authoring file's directory and the file path with that file's compiler asset directory prefix.
            legacy_margin_gap: If True, restore pre-MuJoCo-3.9 import behavior
                where ``shape_margin`` is computed as ``mj_margin - mj_gap``.
                Use for MJCF files authored against MuJoCo <= 3.8. Defaults
                to False (identity translation matching MuJoCo 3.9 semantics).
        """
        from ..solvers.mujoco.solver_mujoco import SolverMuJoCo  # noqa: PLC0415
        from ..utils.import_mjcf import parse_mjcf  # noqa: PLC0415

        SolverMuJoCo.register_custom_attributes(self)
        return parse_mjcf(
            self,
            source,
            xform=xform,
            floating=floating,
            base_joint=base_joint,
            parent_body=parent_body,
            armature_scale=armature_scale,
            scale=scale,
            hide_visuals=hide_visuals,
            parse_visuals_as_colliders=parse_visuals_as_colliders,
            parse_meshes=parse_meshes,
            parse_sites=parse_sites,
            parse_cameras=parse_cameras,
            parse_lights=parse_lights,
            parse_visuals=parse_visuals,
            parse_mujoco_options=parse_mujoco_options,
            up_axis=up_axis,
            ignore_names=ignore_names,
            ignore_classes=ignore_classes,
            visual_classes=visual_classes,
            collider_classes=collider_classes,
            no_class_as_colliders=no_class_as_colliders,
            force_show_colliders=force_show_colliders,
            enable_self_collisions=enable_self_collisions,
            ignore_inertial_definitions=ignore_inertial_definitions,
            collapse_fixed_joints=collapse_fixed_joints,
            collapse_massless_fixed_root=collapse_massless_fixed_root,
            verbose=verbose,
            skip_equality_constraints=skip_equality_constraints,
            convert_mjc_equality_constraints=convert_mjc_equality_constraints,
            convert_3d_hinge_to_ball_joints=convert_3d_hinge_to_ball_joints,
            mesh_maxhullvert=mesh_maxhullvert,
            ctrl_direct=ctrl_direct,
            path_resolver=path_resolver,
            override_root_xform=override_root_xform,
            legacy_margin_gap=legacy_margin_gap,
        )

    # endregion

    # region World management methods

    def begin_world(
        self,
        label: str | None = None,
        attributes: dict[str, Any] | None = None,
        gravity: Vec3 | None = None,
    ):
        """Begin a new world context for adding entities.

        This method starts a new world scope where all subsequently added entities
        (bodies, shapes, joints, particles, etc.) will be assigned to this world.
        Use :meth:`end_world` to close the world context and return to the global scope.

        **Important:** Worlds cannot be nested. You must call :meth:`end_world` before
        calling :meth:`begin_world` again.

        Args:
            label: Optional unique identifier for this world. If None,
                a default label "world_{index}" will be generated.
            attributes: Optional custom attributes to associate
                with this world for later use.
            gravity: Optional gravity vector [m/s^2] for this world. If None,
                the world uses the builder's default :attr:`gravity`.

        Raises:
            RuntimeError: If called when already inside a world context
                (:attr:`current_world` is not ``-1``).

        Example::

            builder = ModelBuilder()

            # Add global ground plane
            builder.add_ground_plane()  # Added to world -1 (global)

            # Create world 0 with default gravity
            builder.begin_world(label="robot_0")
            builder.add_body(...)  # Added to world 0
            builder.add_shape_box(...)  # Added to world 0
            builder.end_world()

            # Create world 1 with custom zero gravity
            builder.begin_world(label="robot_1", gravity=(0.0, 0.0, 0.0))
            builder.add_body(...)  # Added to world 1
            builder.add_shape_box(...)  # Added to world 1
            builder.end_world()
        """
        if self.current_world != -1:
            raise RuntimeError(
                f"Cannot begin a new world: already in world context (current_world={self.current_world}). "
                "Call end_world() first to close the current world context."
            )

        # Set the current world to the next available world index
        self._current_world = self.world_count
        self.world_count += 1

        # Store world metadata if needed (for future use)
        # Note: We might want to add world_label and world_attributes lists in __init__ if needed
        # For now, we just track the world index

        # Initialize this world's gravity
        if gravity is not None:
            self.world_gravity.append(wp.vec3(*gravity))
        else:
            self.world_gravity.append(self._gravity_as_vector())

    def end_world(self):
        """End the current world context and return to global scope.

        After calling this method, subsequently added entities will be assigned
        to the global world (-1) until :meth:`begin_world` is called again.

        Raises:
            RuntimeError: If called when not in a world context
                (:attr:`current_world` is ``-1``).

        Example::

            builder = ModelBuilder()
            builder.begin_world()
            builder.add_body(...)  # Added to current world
            builder.end_world()  # Return to global scope
            builder.add_ground_plane()  # Added to world -1 (global)
        """
        if self.current_world == -1:
            raise RuntimeError("Cannot end world: not currently in a world context (current_world is already -1).")

        # Reset to global world
        self._current_world = -1

    def add_world(
        self,
        builder: ModelBuilder,
        xform: Transform | None = None,
        label_prefix: str | None = None,
    ):
        """Add a builder as a new world.

        This is a convenience method that combines :meth:`begin_world`,
        :meth:`add_builder`, and :meth:`end_world` into a single call.
        It's the recommended way to add homogeneous worlds (multiple instances
        of the same scene/robot).

        Args:
            builder: The builder containing entities to add as a new world.
            xform: Optional transform that places the world, applied as in
                :meth:`add_builder`. Useful for spacing out worlds visually.
            label_prefix: Optional prefix prepended to all entity labels
                from the source builder. Useful for distinguishing multiple instances
                of the same model (e.g., ``"left_arm"`` vs ``"right_arm"``).

        Raises:
            RuntimeError: If called when already in a world context (via begin_world).

        Example::

            # Create a robot blueprint
            robot = ModelBuilder()
            robot.add_body(...)
            robot.add_shape_box(...)

            # Create main scene with multiple robot instances
            scene = ModelBuilder()
            scene.add_ground_plane()  # Global ground plane

            # Add multiple robot worlds
            for i in range(3):
                scene.add_world(robot)  # Each robot is a separate world
        """
        xform = None if xform is None else wp.transform(*xform)
        self.begin_world()
        try:
            self.add_builder(builder, xform=xform, label_prefix=label_prefix)
        except BaseException:
            # Roll back begin_world() so a failed merge cannot leave a world context open.
            self._current_world = -1
            self.world_count -= 1
            self.world_gravity.pop()
            raise
        self.end_world()

    # endregion

    def _prepare_builder_custom_attributes(self, builder: ModelBuilder) -> dict[str, ModelBuilder.CustomAttribute]:
        # Resolve source rows before deciding which attributes need per-copy work.
        builder._resolve_custom_frequency_articulation_owners()
        attributes = {}
        for full_key, attr in builder.custom_attributes.items():
            # Empty declarations are shared by all copies. Reference defaults on
            # frequencies with rows still need per-copy remapping.
            if not attr.values:
                can_skip_remapping = attr.references is None
                if not can_skip_remapping:
                    has_empty_custom_frequency = (
                        isinstance(attr.frequency, str) and builder._custom_frequency_counts.get(attr.frequency, 0) == 0
                    )
                    can_skip_remapping = (
                        has_empty_custom_frequency and attr.reference_value_transformer is None
                    ) or attr.references in (Model.AttributeFrequency.WORLD, "world")
                if can_skip_remapping:
                    if full_key not in self.custom_attributes:
                        mapped_values = [] if isinstance(attr.frequency, str) else {}
                        merged = replace(attr, values=mapped_values)
                        self.custom_attributes[full_key] = merged
                        self._custom_schema_epoch += 1
                        self._index_custom_world_reference_attribute(merged)
                    continue
            attributes[full_key] = attr
        return attributes

    def _merge_builder_custom_attributes_copies(
        self,
        builder: ModelBuilder,
        counts: dict[str, int],
        starts: Callable[[str], np.ndarray],
        worlds: np.ndarray,
        label_prefixes: Sequence[str | None],
        attributes: dict[str, ModelBuilder.CustomAttribute],
    ) -> None:
        """Bulk-merge custom attributes across ``len(worlds)`` copies of ``builder``."""
        self._resolve_custom_frequency_articulation_owners()
        copy_count = len(worlds)
        base_cf_offsets = dict(self._custom_frequency_counts)
        worlds_list = worlds.tolist()

        collision_mask_domain_key = "mujoco:collision_mask_domain"
        source_domain_attr = builder.custom_attributes.get(collision_mask_domain_key)
        first_domain_shape: dict[int, int] = {}
        if source_domain_attr is not None and source_domain_attr.values:
            source_domain_items = (
                source_domain_attr.values.items()
                if isinstance(source_domain_attr.values, dict)
                else enumerate(source_domain_attr.values)
            )
            for shape_idx, val in source_domain_items:
                if val is None:
                    continue
                dom = int(val)
                if dom >= 0:
                    first_domain_shape.setdefault(dom, shape_idx)

        cf_starts_cache: dict[str, np.ndarray] = {}

        def get_starts(entity_or_key: Model.AttributeFrequency | str | None) -> np.ndarray | None:
            if entity_or_key is None:
                return None
            if isinstance(entity_or_key, Model.AttributeFrequency):
                return starts(entity_or_key.name.lower())
            if entity_or_key in cf_starts_cache:
                return cf_starts_cache[entity_or_key]
            if entity_or_key in builder._custom_frequency_counts or entity_or_key in base_cf_offsets:
                base_off = base_cf_offsets.get(entity_or_key, 0)
                step = builder._custom_frequency_counts.get(entity_or_key, 0)
                arr = base_off + np.arange(copy_count, dtype=np.int64) * step
                cf_starts_cache[entity_or_key] = arr
                return arr
            raise ValueError(
                f"Unknown references value '{entity_or_key}'. "
                f"Valid values are: {list(counts.keys())} or custom frequencies."
            )

        def ensure_merged_attr(
            full_key: str, attr: ModelBuilder.CustomAttribute, is_custom_frequency: bool
        ) -> ModelBuilder.CustomAttribute:
            merged = self.custom_attributes.get(full_key)
            if merged is None:
                merged = replace(attr, values=[] if is_custom_frequency else {})
                self.custom_attributes[full_key] = merged
                self._custom_schema_epoch += 1
                self._index_custom_world_reference_attribute(merged)
                return merged
            if not self._custom_attribute_defaults_match(merged.default, attr.default):
                raise ValueError(
                    f"Custom attribute '{full_key}' default mismatch when merging builders: "
                    f"existing={merged.default}, incoming={attr.default}"
                )
            if merged.values is None:
                merged.values = [] if is_custom_frequency else {}
            return merged

        fallback_attributes: dict[str, ModelBuilder.CustomAttribute] = {}
        max_row_key = np.iinfo(np.int64).max

        for full_key, attr in attributes.items():
            freq_key = attr.frequency
            if (
                attr.reference_value_transformer is not None
                or freq_key in (Model.AttributeFrequency.ONCE, Model.AttributeFrequency.WORLD)
                or full_key == "mujoco:equality_constraint_target"
            ):
                fallback_attributes[full_key] = attr
                continue

            if isinstance(attr.values, dict) and attr.values:
                key_starts = starts(self._builder_frequency_key(freq_key))
                try:
                    src_keys = np.fromiter(map(operator.index, attr.values), dtype=np.int64, count=len(attr.values))
                except (TypeError, OverflowError):
                    fallback_attributes[full_key] = attr
                    continue
                # Copy starts are nonnegative and ordered. Keep Python key arithmetic
                # when the last copy's offset would overflow the NumPy indices.
                if int(src_keys.max()) > max_row_key - int(key_starts[-1]):
                    fallback_attributes[full_key] = attr
                    continue

            if (
                full_key == collision_mask_domain_key
                and first_domain_shape
                and freq_key == Model.AttributeFrequency.SHAPE
                and isinstance(attr.values, dict)
                and self._is_integer_scalar(attr.default)
                and int(attr.default) < 0
            ):
                merged = ensure_merged_attr(full_key, attr, False)
                shape_starts = starts("shape")
                base_vals = np.asarray(
                    [first_domain_shape.get(int(v), int(v)) for v in attr.values.values()], dtype=np.int64
                )
                all_keys = (shape_starts[:, None] + src_keys[None, :]).ravel().tolist()
                shifted = np.where(
                    base_vals[None, :] >= 0, base_vals[None, :] + shape_starts[:, None], base_vals[None, :]
                )
                merged.values.update(zip(all_keys, shifted.ravel().tolist(), strict=False))
                continue
            if full_key == collision_mask_domain_key and first_domain_shape:
                fallback_attributes[full_key] = attr
                continue

            reference = attr.references
            if isinstance(reference, str):
                reference = Model._normalize_attribute_reference(reference)

            is_custom_frequency = isinstance(freq_key, str)
            if is_custom_frequency:
                base_idx = base_cf_offsets.get(freq_key, 0)
                src_freq_count = builder._custom_frequency_counts.get(freq_key, 0)
                idx_starts = None
            else:
                freq_name = self._builder_frequency_key(freq_key)
                idx_starts = starts(freq_name)
                src_freq_count = counts.get(freq_name, 0)
                base_idx = 0

            use_current_world = reference == Model.AttributeFrequency.WORLD
            val_starts = None if use_current_world else get_starts(reference)
            has_nonzero_val_offset = val_starts is not None and bool(np.any(val_starts != 0))
            source_values = attr.values

            if is_custom_frequency and len(source_values) > src_freq_count:
                fallback_attributes[full_key] = attr
                continue

            if not use_current_world and not has_nonzero_val_offset:
                merged = ensure_merged_attr(full_key, attr, is_custom_frequency)
                if is_custom_frequency:
                    if len(merged.values) < base_idx:
                        merged.values.extend([None] * (base_idx - len(merged.values)))
                    src_list = list(source_values)
                    if len(src_list) == src_freq_count:
                        merged.values.extend(src_list * copy_count)
                    else:
                        padded = src_list + [None] * (src_freq_count - len(src_list))
                        merged.values.extend(padded * (copy_count - 1))
                        merged.values.extend(src_list)
                elif source_values:
                    all_keys = (idx_starts[:, None] + src_keys[None, :]).ravel().tolist()
                    all_vals = list(source_values.values()) * copy_count
                    merged.values.update(zip(all_keys, all_vals, strict=False))
                continue

            if use_current_world:
                shifts_default = all(not self._custom_attribute_defaults_match(w, attr.default) for w in worlds_list)
                if (
                    shifts_default
                    and len(source_values) == src_freq_count
                    and (is_custom_frequency or all(0 <= k < src_freq_count for k in source_values))
                ):
                    merged = ensure_merged_attr(full_key, attr, is_custom_frequency)
                    if is_custom_frequency:
                        if len(merged.values) < base_idx:
                            merged.values.extend([None] * (base_idx - len(merged.values)))
                        if src_freq_count > 0:
                            merged.values.extend(np.repeat(worlds, src_freq_count).tolist())
                    elif src_freq_count > 0:
                        all_keys = (
                            (idx_starts[:, None] + np.arange(src_freq_count, dtype=np.int64)[None, :]).ravel().tolist()
                        )
                        all_vals = np.repeat(worlds, src_freq_count).tolist()
                        merged.values.update(zip(all_keys, all_vals, strict=False))
                    continue
                fallback_attributes[full_key] = attr
                continue

            # has_nonzero_val_offset: integer scalar reference fast path
            default_unchanged = self._is_integer_scalar(attr.default) and int(attr.default) < 0
            if default_unchanged and is_custom_frequency and len(source_values) == src_freq_count:
                if all(self._is_integer_scalar(v) for v in source_values):
                    merged = ensure_merged_attr(full_key, attr, True)
                    if len(merged.values) < base_idx:
                        merged.values.extend([None] * (base_idx - len(merged.values)))
                    if src_freq_count > 0:
                        src_arr = np.asarray([int(v) for v in source_values], dtype=np.int64)
                        shifted = np.where(
                            src_arr[None, :] >= 0, src_arr[None, :] + val_starts[:, None], src_arr[None, :]
                        )
                        merged.values.extend(shifted.ravel().tolist())
                    continue
            elif default_unchanged and not is_custom_frequency:
                if all(self._is_integer_scalar(v) for v in source_values.values()):
                    merged = ensure_merged_attr(full_key, attr, False)
                    if source_values:
                        src_vals = np.asarray([int(v) for v in source_values.values()], dtype=np.int64)
                        all_keys = (idx_starts[:, None] + src_keys[None, :]).ravel().tolist()
                        shifted = np.where(
                            src_vals[None, :] >= 0, src_vals[None, :] + val_starts[:, None], src_vals[None, :]
                        )
                        merged.values.update(zip(all_keys, shifted.ravel().tolist(), strict=False))
                    continue

            fallback_attributes[full_key] = attr

        if fallback_attributes:
            kinds = tuple(counts)
            offset_rows = np.stack([starts(kind) for kind in kinds], axis=1).tolist()
            for copy_index, world in enumerate(worlds_list):
                cf_offsets_copy = dict(base_cf_offsets)
                for cf_key, cf_count in builder._custom_frequency_counts.items():
                    cf_offsets_copy[cf_key] = base_cf_offsets.get(cf_key, 0) + copy_index * cf_count
                entity_offsets = dict(zip(kinds, offset_rows[copy_index], strict=True))
                self._merge_builder_custom_attributes(
                    builder,
                    entity_offsets,
                    world,
                    label_prefixes[copy_index],
                    fallback_attributes,
                    _resolved_cf_offsets=cf_offsets_copy,
                    _defer_label_prefix=True,
                )

        if any(label_prefixes):
            eq_count = builder._equality_constraint_count
            eq_base = base_cf_offsets.get("mujoco:equality_constraint", 0)
            eq_label_attr = self.custom_attributes.get("mujoco:equality_constraint_label") if eq_count > 0 else None
            freq_label_specs = []
            for frequency_key, frequency in builder.custom_frequencies.items():
                label_key = frequency.label_attribute
                if label_key is None:
                    continue
                source_label_attribute = builder.custom_attributes.get(label_key)
                if source_label_attribute is None or source_label_attribute.frequency != frequency_key:
                    continue
                label_attribute = self.custom_attributes.get(label_key)
                if (
                    label_attribute is None
                    or not isinstance(label_attribute.values, list)
                    or not label_attribute.values
                ):
                    continue
                freq_label_specs.append(
                    (
                        label_attribute.values,
                        base_cf_offsets.get(frequency_key, 0),
                        builder._custom_frequency_counts.get(frequency_key, 0),
                    )
                )

            for copy_index, label_prefix in enumerate(label_prefixes):
                if not label_prefix:
                    continue
                for label_vals, cf_base, cf_count in freq_label_specs:
                    start = cf_base + copy_index * cf_count
                    for row in range(start, min(start + cf_count, len(label_vals))):
                        label = label_vals[row]
                        if label:
                            label_vals[row] = f"{label_prefix}/{label}"
                if eq_label_attr is not None and eq_label_attr.values:
                    start = eq_base + copy_index * eq_count
                    for i in range(start, min(start + eq_count, len(eq_label_attr.values))):
                        label = eq_label_attr.values[i]
                        if label:
                            eq_label_attr.values[i] = f"{label_prefix}/{label}"

        for freq_key, freq_obj in builder.custom_frequencies.items():
            if freq_key not in self.custom_frequencies:
                self.custom_frequencies[freq_key] = freq_obj
                self._custom_schema_epoch += 1
            self._custom_world_reference_attribute_keys.setdefault(freq_key, [])

        for freq_key, builder_count in builder._custom_frequency_counts.items():
            total = base_cf_offsets.get(freq_key, 0) + copy_count * builder_count
            self._custom_frequency_counts[freq_key] = total
            frequency = builder.custom_frequencies.get(freq_key)
            if frequency is not None and frequency.articulation_owner_resolver is not None:
                self._custom_frequency_owner_resolved_counts[freq_key] = total

        for key, finalizer in builder._custom_attribute_model_finalizers.items():
            self._add_custom_attribute_model_finalizer(key, finalizer)

    def _merge_builder_custom_attributes(
        self,
        builder: ModelBuilder,
        entity_offsets: dict[str, int],
        world: int,
        label_prefix: str | None,
        attributes: dict[str, ModelBuilder.CustomAttribute],
        *,
        _resolved_cf_offsets: dict[str, int] | None = None,
        _defer_label_prefix: bool = False,
    ) -> None:
        # Resolve existing destination rows, since its topology may have
        # changed since the rows were first added.
        if _resolved_cf_offsets is None:
            self._resolve_custom_frequency_articulation_owners()
            custom_frequency_offsets = dict(self._custom_frequency_counts)
        else:
            custom_frequency_offsets = _resolved_cf_offsets

        # Builders allocate MJCF mask-domain IDs independently. Remap every
        # incoming domain as one unit so its IDs cannot collide with domains
        # already present in the destination builder.
        collision_mask_domain_key = "mujoco:collision_mask_domain"
        collision_mask_domain_remap: dict[int, int] = {}
        source_domain_attr = (
            builder.custom_attributes.get(collision_mask_domain_key)
            if collision_mask_domain_key in attributes
            else None
        )
        if source_domain_attr is not None and source_domain_attr.values:
            source_items = (
                source_domain_attr.values.items()
                if isinstance(source_domain_attr.values, dict)
                else enumerate(source_domain_attr.values)
            )
            # Copied shape ranges never overlap, so the first destination shape
            # in each source domain is already a unique, deterministic ID. This
            # avoids rescanning the growing destination during replication.
            shape_offset = entity_offsets["shape"]
            for shape, value in source_items:
                if value is None:
                    continue
                source_domain = int(value)
                if source_domain >= 0:
                    collision_mask_domain_remap.setdefault(source_domain, shape_offset + shape)

        def get_offset(entity_or_key: Model.AttributeFrequency | str | None) -> int:
            if entity_or_key is None:
                return 0
            if isinstance(entity_or_key, Model.AttributeFrequency):
                return entity_offsets[entity_or_key.name.lower()]
            if entity_or_key in custom_frequency_offsets:
                return custom_frequency_offsets[entity_or_key]
            if entity_or_key in builder._custom_frequency_counts:
                return 0
            raise ValueError(
                f"Unknown references value '{entity_or_key}'. "
                f"Valid values are: {list(entity_offsets.keys())} or custom frequencies."
            )

        source_counts = None
        for full_key, attr in attributes.items():
            reference = attr.references
            if isinstance(reference, str):
                reference = Model._normalize_attribute_reference(reference)

            freq_key = attr.frequency
            is_custom_frequency = isinstance(freq_key, str)
            if is_custom_frequency:
                index_offset = custom_frequency_offsets.get(freq_key, 0)
            elif attr.frequency == Model.AttributeFrequency.ONCE:
                index_offset = 0
            elif attr.frequency == Model.AttributeFrequency.WORLD:
                # The destination entry: the destination world, or global world -1.
                index_offset = world
            else:
                index_offset = get_offset(attr.frequency)

            use_current_world = reference == Model.AttributeFrequency.WORLD
            value_offset = 0 if use_current_world else get_offset(reference)
            is_equality_target_attr = full_key == "mujoco:equality_constraint_target"
            is_collision_mask_domain_attr = full_key == collision_mask_domain_key and bool(collision_mask_domain_remap)
            source_values = attr.values
            if attr.reference_value_transformer is not None:
                # Remap all rows of this attribute in one call so the transformer
                # can vectorize; builder replication invokes this once per copy.
                if isinstance(source_values, dict):
                    row_indices = list(source_values.keys())
                    row_values = list(source_values.values())
                else:
                    row_indices = range(len(source_values))
                    row_values = list(source_values)
                transformed = attr.reference_value_transformer(
                    row_values,
                    {
                        "builder": builder,
                        "destination_builder": self,
                        "entity_offsets": entity_offsets,
                        "custom_frequency_offsets": custom_frequency_offsets,
                        "row_indices": row_indices,
                        "world": world,
                        "label_prefix": label_prefix,
                    },
                )
                if len(transformed) != len(row_values):
                    raise ValueError(
                        f"reference_value_transformer for custom attribute '{full_key}' returned "
                        f"{len(transformed)} values, expected {len(row_values)}."
                    )
                if isinstance(source_values, dict):
                    source_values = dict(zip(row_indices, transformed, strict=True))
                else:
                    source_values = list(transformed)
                needs_remap = False
            else:
                needs_remap = (
                    value_offset != 0 or use_current_world or is_equality_target_attr or is_collision_mask_domain_attr
                )

            if needs_remap:

                def transform_equality_target_value(entity_idx: int, value: Any) -> Any:
                    try:
                        target = int(value)
                    except (TypeError, ValueError):
                        return value
                    if target < 0:
                        return value

                    target_kind_attr = builder.custom_attributes.get("mujoco:equality_constraint_target_kind")
                    target_kind = 0
                    if (
                        target_kind_attr is not None
                        and target_kind_attr.values
                        and entity_idx < len(target_kind_attr.values)
                        and target_kind_attr.values[entity_idx] is not None
                    ):
                        try:
                            target_kind = int(target_kind_attr.values[entity_idx])
                        except (TypeError, ValueError):
                            target_kind = 0

                    if target_kind == 1:
                        return target + entity_offsets["joint"]
                    return value

                def transform_value(
                    value: Any,
                    offset: int = value_offset,
                    replace_with_world: bool = use_current_world,
                ) -> Any:
                    if replace_with_world:
                        return world
                    if offset == 0:
                        return value
                    if self._is_integer_scalar(value):
                        index = int(value)
                        return index + offset if index >= 0 else value
                    if isinstance(value, (list, tuple)):
                        transformed = [
                            item + offset if self._is_integer_scalar(item) and item >= 0 else item for item in value
                        ]
                        return type(value)(transformed)
                    value_type = type(value)
                    if wp.types.type_is_vector(value_type) and wp.types.type_is_int(value_type._wp_scalar_type_):
                        return value_type(*(item + offset if item >= 0 else item for item in value))
                    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
                        transformed = value.copy()
                        transformed[value >= 0] += offset
                        return transformed
                    try:
                        return value + offset
                    except TypeError:
                        return value

                def transform_enum_value(
                    entity_idx: int,
                    value: Any,
                    is_equality_target: bool = is_equality_target_attr,
                    is_collision_mask_domain: bool = is_collision_mask_domain_attr,
                ) -> Any:
                    if is_equality_target:
                        return transform_equality_target_value(entity_idx, value)
                    if is_collision_mask_domain:
                        return collision_mask_domain_remap.get(int(value), value)
                    return transform_value(value)

                if value_offset and not self._custom_attribute_defaults_match(
                    transform_value(attr.default), attr.default
                ):
                    # Different copies need different reference values, not a shared shifted default.
                    if freq_key == Model.AttributeFrequency.ONCE:
                        # Implicit source defaults must not replace an existing global value.
                        count = int(full_key not in self.custom_attributes)
                    elif freq_key == Model.AttributeFrequency.WORLD:
                        # Each copy fills its destination world. Like ONCE, an implicit source
                        # default must not replace an existing global value.
                        existing = self.custom_attributes.get(full_key)
                        count = int(world >= 0 or existing is None or -1 not in (existing.values or {}))
                    else:
                        if source_counts is None:
                            source_counts = self._builder_merge_counts(builder)
                        count = (
                            builder._custom_frequency_counts.get(freq_key, 0)
                            if is_custom_frequency
                            else source_counts.get(self._builder_frequency_key(freq_key), 0)
                        )
                    source_values = attr._values_with_defaults(count)

            if freq_key == Model.AttributeFrequency.WORLD:
                # All source entities join one destination entry. Explicit source values agree,
                # so take the global value, or else that of an explicit world, or else the default.
                enum_values = {}
                if source_values:
                    source_key = -1 if -1 in source_values else min(attr.values or source_values)
                    value = source_values[source_key]
                    enum_values[index_offset] = transform_enum_value(source_key, value) if needs_remap else value
            elif not is_custom_frequency:
                if needs_remap:
                    enum_values = {
                        index_offset + idx: transform_enum_value(idx, value) for idx, value in source_values.items()
                    }
                else:
                    enum_values = {index_offset + idx: value for idx, value in source_values.items()}

            merged = self.custom_attributes.get(full_key)
            if merged is None:
                if is_custom_frequency:
                    mapped_values = [None] * index_offset
                    if needs_remap:
                        mapped_values.extend(
                            transform_enum_value(idx, value) for idx, value in enumerate(source_values)
                        )
                    else:
                        mapped_values.extend(source_values)
                else:
                    mapped_values = enum_values
                merged = replace(attr, values=mapped_values)
                self.custom_attributes[full_key] = merged
                self._custom_schema_epoch += 1
                self._index_custom_world_reference_attribute(merged)
                continue

            if not self._custom_attribute_defaults_match(merged.default, attr.default):
                raise ValueError(
                    f"Custom attribute '{full_key}' default mismatch when merging builders: "
                    f"existing={merged.default}, incoming={attr.default}"
                )

            if merged.values is None:
                merged.values = [] if is_custom_frequency else {}

            if is_custom_frequency:
                if len(merged.values) < index_offset:
                    merged.values.extend([None] * (index_offset - len(merged.values)))
                if needs_remap:
                    merged.values.extend(transform_enum_value(idx, value) for idx, value in enumerate(source_values))
                else:
                    merged.values.extend(source_values)
            else:
                merged.values.update(enum_values)

        if label_prefix and not _defer_label_prefix:
            for frequency_key, frequency in builder.custom_frequencies.items():
                label_key = frequency.label_attribute
                if label_key is None:
                    continue
                source_label_attribute = builder.custom_attributes.get(label_key)
                if source_label_attribute is None or source_label_attribute.frequency != frequency_key:
                    continue
                label_attribute = self.custom_attributes.get(label_key)
                if (
                    label_attribute is None
                    or not isinstance(label_attribute.values, list)
                    or not label_attribute.values
                ):
                    continue
                start = custom_frequency_offsets.get(frequency_key, 0)
                count = builder._custom_frequency_counts.get(frequency_key, 0)
                for row in range(start, min(start + count, len(label_attribute.values))):
                    label = label_attribute.values[row]
                    if label:
                        label_attribute.values[row] = f"{label_prefix}/{label}"

            if builder._equality_constraint_count > 0:
                label_attr = self.custom_attributes.get("mujoco:equality_constraint_label")
                if label_attr is not None and label_attr.values:
                    start = self._equality_constraint_count
                    for i in range(start, start + builder._equality_constraint_count):
                        if i < len(label_attr.values):
                            label = label_attr.values[i]
                            if label:
                                label_attr.values[i] = f"{label_prefix}/{label}"

        for freq_key, freq_obj in builder.custom_frequencies.items():
            if freq_key not in self.custom_frequencies:
                self.custom_frequencies[freq_key] = freq_obj
                self._custom_schema_epoch += 1
            self._custom_world_reference_attribute_keys.setdefault(freq_key, [])

        for freq_key, builder_count in builder._custom_frequency_counts.items():
            offset = custom_frequency_offsets.get(freq_key, 0)
            self._custom_frequency_counts[freq_key] = offset + builder_count
            frequency = builder.custom_frequencies.get(freq_key)
            if frequency is not None and frequency.articulation_owner_resolver is not None:
                # Source owner values were resolved above and remapped as regular
                # articulation references, so the merged rows are already current.
                self._custom_frequency_owner_resolved_counts[freq_key] = offset + builder_count

        for key, finalizer in builder._custom_attribute_model_finalizers.items():
            self._add_custom_attribute_model_finalizer(key, finalizer)

    def _merge_builder_power_supplies(self, builder: ModelBuilder, actuator_offset: int, world: int) -> None:
        for power_supply_class, sub_entry in builder._power_supply_entries.items():
            entry = self._power_supply_entries.setdefault(
                power_supply_class, ModelBuilder._PowerSupplyEntry(power_supply_class=power_supply_class)
            )
            entry.args.extend(sub_entry.args)
            entry.actuators.extend([idx + actuator_offset for idx in actuators] for actuators in sub_entry.actuators)
            entry.world.extend([world] * len(sub_entry.world))

    def _merge_builder_actuators(
        self,
        builder: ModelBuilder,
        joint_dof_offset: int,
        joint_coord_offset: int,
        actuator_offset: int,
    ) -> None:
        for entry_key, sub_entry in builder._actuator_entries.items():
            entry = self._actuator_entries.setdefault(
                entry_key,
                ModelBuilder._ActuatorEntry(
                    drive_class=sub_entry.drive_class,
                    clamping_classes=sub_entry.clamping_classes,
                    clamping_shared_kwargs=sub_entry.clamping_shared_kwargs,
                    drive_shared_kwargs=sub_entry.drive_shared_kwargs,
                    indices=[],
                    pos_indices=[],
                    drive_args=[],
                    clamping_args=[],
                    command_interface_class=sub_entry.command_interface_class,
                    command_interface_shared_kwargs=sub_entry.command_interface_shared_kwargs,
                    motor_class=sub_entry.motor_class,
                    motor_shared_kwargs=sub_entry.motor_shared_kwargs,
                    transmission_class=sub_entry.transmission_class,
                    transmission_shared_kwargs=sub_entry.transmission_shared_kwargs,
                    sensor_class=sub_entry.sensor_class,
                    sensor_shared_kwargs=sub_entry.sensor_shared_kwargs,
                    _internal=True,
                ),
            )
            for name, values, count, kind in (
                ("index", sub_entry.indices, builder.joint_dof_count, "DOFs"),
                ("pos_index", sub_entry.pos_indices, builder.joint_coord_count, "joint coordinates"),
            ):
                _check_actuator_index_range(name, values, count, kind, sub_entry.actuator_indices)
            entry.indices.extend(_offset_entry_indices(sub_entry.indices, joint_dof_offset))
            entry.actuator_indices.extend(idx + actuator_offset for idx in sub_entry.actuator_indices)
            entry.pos_indices.extend(_offset_entry_indices(sub_entry.pos_indices, joint_coord_offset))
            entry.drive_args.extend(sub_entry.drive_args)
            entry.clamping_args.extend(sub_entry.clamping_args)
            entry.motor_args.extend(sub_entry.motor_args)
            entry.transmission_args.extend(sub_entry.transmission_args)
            entry.command_interface_args.extend(dict(sub_args) for sub_args in sub_entry.command_interface_args)
            for sub_args in sub_entry.sensor_args:
                sensor_args = dict(sub_args)
                for name in sub_entry.sensor_class.JOINT_PARAMS:
                    sensor_args[f"{name}_indices"] += joint_dof_offset
                    sensor_args[f"{name}_pos_indices"] += joint_coord_offset
                entry.sensor_args.append(sensor_args)

    @property
    def shape_material_id(self) -> list[int]:
        """Contact material IDs per shape, with -1 for unassigned shapes."""
        if self._shape_material_id is None:
            self._shape_material_id = [-1] * self.shape_count
        return self._shape_material_id

    @shape_material_id.setter
    def shape_material_id(self, values: list[int]) -> None:
        self._shape_material_id = values

    def _append_shape_material_id(self, shape: int, material_id: int) -> None:
        if self._shape_material_id is None:
            if material_id < 0:
                return
            self._shape_material_id = [-1] * shape
        self._shape_material_id.append(material_id)

    def add_material(self, name: str) -> int:
        """Register a contact material identity for use in shape and pair configuration.

        Args:
            name: Material identity shared by name across builders and merges.

        Returns:
            Builder-local material ID, usable as :attr:`ShapeConfig.material_id`.

        See Also:
            :meth:`set_material_pair` for pair properties and solver support.
        """
        if name in self._material_ids:
            return self._material_ids[name]
        material_id = len(self._material_names)
        if material_id > np.iinfo(np.int32).max:
            raise ValueError("Contact material IDs must fit in a signed 32-bit integer.")
        self._material_names[material_id] = name
        self._material_ids[name] = material_id
        return material_id

    def _validate_material_id(self, material_id: int) -> None:
        if not self._is_integer_scalar(material_id) or int(material_id) not in self._material_names:
            raise ValueError(f"Invalid contact material ID {material_id!r}. Use an ID returned by add_material().")

    def _merge_material_registry(self, source: ModelBuilder) -> tuple[int, ...]:
        """Merge identities by name; the incoming builder replaces configured pairs.

        Warn when a named pair arrives with different coefficients, which usually means
        that unrelated materials share a name.
        """
        materials = tuple(self.add_material(name) for name in tuple(source._material_names.values()))
        for key, properties in tuple(source._material_pairs.items()):
            target_key = material_pair_key(materials[key >> 32], materials[key & 0xFFFFFFFF])
            existing = self._material_pairs.get(target_key)
            if existing is not None and existing != properties:
                name_a = self._material_names[target_key >> 32]
                name_b = self._material_names[target_key & 0xFFFFFFFF]
                warnings.warn(
                    f"Merged material pair ({name_a!r}, {name_b!r}) replaces {existing} with {properties}. "
                    "Use distinct material names for unrelated materials.",
                    NewtonWarning,
                    stacklevel=_external_warning_stacklevel(),
                )
            self._material_pairs[target_key] = properties.copy()
        return materials

    def set_material_pair(
        self,
        material_a: int | str,
        material_b: int | str,
        *,
        mu: float | None = None,
        mu_static: float | None = None,
        mu_torsional: float | None = None,
        mu_rolling: float | None = None,
        restitution: float | None = None,
    ) -> None:
        """Set overrides for an unordered pair of rigid contact materials.

        This experimental API supplies defaults for all worlds. Each call replaces
        the pair's properties. For any omitted property the solver uses its usual
        contact behavior. See :attr:`Model.material_pair_values` for runtime updates.

        Args:
            material_a: Registered material name or ID returned by :meth:`add_material`
                on this builder. Use names across builder merges.
            material_b: Second material name or ID, which may equal the first.
            mu: Coulomb friction coefficient [dimensionless].
            mu_static: Static friction coefficient [dimensionless]. Used by XPBD.
                If ``mu`` is supplied, this coefficient must be at least ``mu``.
            mu_torsional: Torsional friction coefficient [m].
            mu_rolling: Rolling friction coefficient [m].
            restitution: Restitution coefficient [dimensionless].

        Raises:
            ValueError: If an ID is invalid, no coefficients are supplied, or a
                coefficient is negative or cannot be stored as a finite float32,
                or both friction coefficients are supplied and ``mu_static < mu``.
        """
        material_a = self._material_ids.get(material_a, -1) if isinstance(material_a, str) else material_a
        material_b = self._material_ids.get(material_b, -1) if isinstance(material_b, str) else material_b
        self._validate_material_id(material_a)
        self._validate_material_id(material_b)
        properties = {}
        for name, value in (
            ("mu", mu),
            ("mu_static", mu_static),
            ("mu_torsional", mu_torsional),
            ("mu_rolling", mu_rolling),
            ("restitution", restitution),
        ):
            if value is None:
                continue
            if not 0.0 <= value <= np.finfo(np.float32).max:
                raise ValueError(
                    f"Invalid contact material pair {name} {value!r}. Expected a finite nonnegative float32."
                )
            properties[name] = float(value)
        if not properties:
            raise ValueError("Supply at least one contact material pair coefficient.")
        if mu is not None and mu_static is not None and mu_static < mu:
            raise ValueError("Material pair mu_static must be at least mu.")
        self._material_pairs[material_pair_key(int(material_a), int(material_b))] = properties

    def add_builder(
        self,
        builder: ModelBuilder,
        xform: Transform | None = None,
        label_prefix: str | None = None,
    ):
        """Copies the data from another `ModelBuilder` into this `ModelBuilder`.

        All entities from the source builder are added to this builder's current world context
        (the value of :attr:`current_world`). Any world assignments that existed in the source
        builder are overwritten - all entities will be assigned to the active world context.

        Use :meth:`begin_world`, :meth:`end_world`, :meth:`add_world`, or
        :meth:`replicate` to manage world assignment. :attr:`current_world`
        is read-only and should not be set directly.

        The gravity of ``builder`` replaces the gravity of the current world, or this
        builder's gravity outside a world context.

        To add many copies of the same builder to the current world, call
        :meth:`replicate` with ``separate_worlds=False`` instead of calling this method in
        a loop; it merges all copies in one batched pass.

        Material names identify the same material across builders. Incoming pair
        settings replace existing settings for the same named pair and emit a
        :class:`~newton.NewtonWarning` when the coefficients differ.

        The source builder acts as a template: merged entries may share objects
        with it (and across copies when replicating). Mutating such entries in
        place afterwards (e.g. ``xform.p = ...``) writes through to every
        builder sharing them and is unsupported; reassign entries instead
        (``shape_transform[i] = xform``).

        Example::

            main_builder = ModelBuilder()
            sub_builder = ModelBuilder()
            sub_builder.add_body(...)
            sub_builder.add_shape_box(...)

            # Adds all entities from sub_builder to main_builder's active
            # world context (-1 by default)
            main_builder.add_builder(sub_builder)

            # With transform and label prefix
            main_builder.add_builder(sub_builder, xform=wp.transform((1, 0, 0)), label_prefix="left")

        Args:
            builder: The model builder to copy data from.
            xform: Optional transform that places the copy. It moves the root bodies and
                root joint frames, static shapes, particles, tetrahedral rest poses, and
                free-root joint state and targets, and rotates their world-frame velocities.
                It also moves the world-side ``mujoco:equality_constraint_anchor`` and
                ``mujoco:equality_constraint_relpose`` frames of ``CONNECT`` and ``WELD``
                equality constraints between a body and the world. Other world-frame data,
                such as other custom attributes, is copied unchanged.
            label_prefix: Optional prefix prepended to all entity labels
                from the source builder. Labels are joined with ``/``
                (e.g., ``"left/panda/base_link"``).
        """

        self._merge_builder_copies(builder, [self.current_world], [xform], [label_prefix])
        self._adopt_builder_gravity(builder)

    def _adopt_builder_gravity(self, builder: ModelBuilder) -> None:
        """Take over ``builder``'s gravity for the current world context after merging it."""
        if self.current_world >= 0 and self.current_world < len(self.world_gravity):
            # We're in a world context, update this world's gravity vector
            self.world_gravity[self.current_world] = builder._gravity_as_vector()
        elif self.current_world < 0:
            # No world context (add_builder called directly), copy default gravity
            self._gravity = copy.copy(builder._gravity)

    @staticmethod
    def _coerce_mat33(value: Any) -> wp.mat33:
        """Coerce a mat33-like value into a wp.mat33 without triggering Warp row-vector constructor warnings."""
        if wp.types.type_is_matrix(type(value)):
            return value

        if isinstance(value, (list, tuple)) and len(value) == 3:
            rows = []
            is_rows = True
            for r in value:
                if wp.types.type_is_vector(type(r)):
                    rows.append(wp.vec3(*r))
                elif isinstance(r, (list, tuple, np.ndarray)) and len(r) == 3:
                    rows.append(wp.vec3(*r))
                else:
                    is_rows = False
                    break
            if is_rows:
                return wp.matrix_from_rows(*rows)

        if isinstance(value, np.ndarray) and value.shape == (3, 3):
            return wp.mat33(*value.reshape(-1).tolist())

        return wp.mat33(*value)

    def add_link(
        self,
        *,
        xform: Transform | None = None,
        com: Vec3 | None = None,
        inertia: Mat33 | None = None,
        mass: float = 0.0,
        label: str | None = None,
        lock_inertia: bool = False,
        is_kinematic: bool = False,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a link (rigid body) to the model within an articulation.

        This method creates a link without automatically adding a joint. To connect this link
        to the articulation structure, you must explicitly call one of the joint methods
        (e.g., :meth:`add_joint_revolute`, :meth:`add_joint_fixed`, etc.) after creating the link.

        After calling this method and one of the joint methods, ensure that an articulation is created using :meth:`add_articulation`.

        Args:
            xform: The location of the body in the world frame.
            com: The center of mass of the body w.r.t its origin. If None, the center of mass is assumed to be at the origin.
            inertia: The 3x3 inertia tensor of the body (specified relative to the center of mass). If None, the inertia tensor is assumed to be zero.
            mass: Mass of the body.
            label: Label of the body (optional).
            lock_inertia: If True, prevents subsequent shape additions from modifying this body's mass,
                center of mass, or inertia. This does not affect merging behavior in
                :meth:`collapse_fixed_joints`, which always accumulates mass and inertia across merged bodies.
            is_kinematic: If True, the body is kinematic and does not respond to forces.
                Only root bodies (bodies whose joint parent is ``-1``) may be kinematic.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            The index of the body in the model.

        """
        if xform is None:
            xform = wp.transform()
        else:
            xform = wp.transform(*xform)
        if com is None:
            com = wp.vec3()
        else:
            com = axis_to_vec3(com)
        if inertia is None:
            inertia = wp.mat33()
        else:
            inertia = self._coerce_mat33(inertia)

        body_id = len(self.body_mass)

        # body data
        self.body_inertia.append(inertia)
        self.body_mass.append(mass)
        self.body_com.append(com)
        self.body_lock_inertia.append(lock_inertia)
        self.body_flags.append(int(BodyFlags.KINEMATIC) if is_kinematic else int(BodyFlags.DYNAMIC))

        if mass > 0.0:
            self.body_inv_mass.append(1.0 / mass)
        else:
            self.body_inv_mass.append(0.0)

        if any(x for x in inertia):
            self.body_inv_inertia.append(_inverse_inertia(inertia))
        else:
            self.body_inv_inertia.append(inertia)

        self.body_q.append(xform)
        self.body_qd.append(wp.spatial_vector())

        self.body_label.append(label or f"body_{body_id}")
        self.body_shapes[body_id] = []
        self.body_world.append(self.current_world)
        # Process custom attributes
        if custom_attributes:
            self._process_custom_attributes(
                entity_index=body_id,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.BODY,
            )

        return body_id

    def add_body(
        self,
        *,
        xform: Transform | None = None,
        com: Vec3 | None = None,
        inertia: Mat33 | None = None,
        mass: float = 0.0,
        label: str | None = None,
        lock_inertia: bool = False,
        is_kinematic: bool = False,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a stand-alone free-floating rigid body to the model.

        This is a convenience method that creates a single-body articulation with a free joint,
        allowing the body to move freely in 6 degrees of freedom. This is equivalent to calling:

        1. :meth:`add_link` to create the body
        2. :meth:`add_joint_free` to add a free joint connecting the body to the world
        3. :meth:`add_articulation` to create a new articulation from the joint

        For creating articulations with multiple linked bodies, use :meth:`add_link`,
        the appropriate joint methods, and :meth:`add_articulation` directly.

        Args:
            xform: The location of the body in the world frame.
            com: The center of mass of the body w.r.t its origin. If None, the center of mass is assumed to be at the origin.
            inertia: The 3x3 inertia tensor of the body (specified relative to the center of mass). If None, the inertia tensor is assumed to be zero.
            mass: Mass of the body.
            label: Label of the body. When provided, the auto-created free joint and articulation
                are assigned labels ``{label}_free_joint`` and ``{label}_articulation`` respectively.
            lock_inertia: If True, prevents subsequent shape additions from modifying this body's mass,
                center of mass, or inertia. This does not affect merging behavior in
                :meth:`collapse_fixed_joints`, which always accumulates mass and inertia across merged bodies.
            is_kinematic: If True, the body is kinematic and does not respond to forces.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            The index of the body in the model.

        """
        body_id = self.add_link(
            xform=xform,
            com=com,
            inertia=inertia,
            mass=mass,
            label=label,
            lock_inertia=lock_inertia,
            is_kinematic=is_kinematic,
            custom_attributes=custom_attributes,
        )

        # Add a free joint to make it float
        joint_id = self.add_joint_free(
            child=body_id,
            label=f"{label}_free_joint" if label else None,
        )

        # Create an articulation from the joint
        articulation_label = f"{label}_articulation" if label else None
        self.add_articulation([joint_id], label=articulation_label)

        return body_id

    def add_body_variants(
        self,
        body: int,
        variants: Sequence[ModelBuilder],
        *,
        initial: int = 0,
        labels: Sequence[str] | None = None,
    ) -> None:
        """Declare alternative shape sets for a body, one of which is selected at a time.

        Each variant is a builder with exactly one body, such as an asset loaded with
        :meth:`add_usd` or :meth:`add_mjcf`: its shapes, colliders and visuals of any type and count,
        and its body's mass, center of mass, and inertia. ``body`` gets one block of shape rows per
        role (colliders, then other shapes such as visuals, then sites), each with as many rows as
        the variant with the most shapes of that role has. Selecting a variant with
        :meth:`Model.select_body_variants <newton.Model.select_body_variants>` copies each of its
        shapes into the next row of its role's block, in the variant's order, empties the remaining
        rows, and sets the body's mass properties to those of the body as built plus the variant's.
        Shapes added to ``body`` directly stay in place for every variant.

        A row takes everything authored on the variant shape it holds: geometry, flags, color,
        opacity, materials, and model-assigned shape custom attributes. It keeps its label, world,
        collision group, friction mode, and filter pairs, so the i-th colliders of all variants must
        share a collision group and a :attr:`~ShapeConfig.friction_mode`, as must shapes that
        collide with particles only. An
        empty row has its collision and visibility flags cleared, so it neither collides nor
        renders. Variant shapes are expressed in the variant body's frame, which maps onto
        ``body``'s frame; the variant body's pose, joints, and other entities are ignored, as are
        body custom attributes and shape custom attributes that reference other entities. The
        variants are copied at declaration, so later edits to the variant builders have no effect, and
        :meth:`finalize` replaces edits to the rows in this builder, such as by
        :meth:`approximate_meshes`, with the initial variant; edit the variant builders instead.

        Bodies copied with :meth:`add_builder` or :meth:`replicate` share the variants, which
        :meth:`finalize` stores once, and select independently per world. Variant ids are positions
        in ``variants`` and are the same for every copy.

        .. experimental::

            Body variants may change without a deprecation period.

        Args:
            body: Index of the body that receives the variants.
            variants: Single-body builders defining the variants.
            initial: Index of the variant selected in the finalized model.
            labels: Variant labels. Defaults to each variant's body label.

        Raises:
            IndexError: If ``body`` or ``initial`` is out of range.
            ValueError: If ``body`` already has variants, ``labels`` does not match ``variants``,
                colliders held by the same row have different collision groups or friction modes, a shape custom
                attribute is declared differently than here or in another variant, shapes of a later
                world or trailing global shapes were added after ``body``'s world, or a variant
                builder is this builder, declares variants itself, uses a different up axis, does
                not contain exactly one body, contains shapes not attached to it, contains planes,
                heightfields, Gaussians, or hydroelastic shapes, or has values for shape custom
                attributes not assigned to the model.
        """
        if not 0 <= body < self.body_count:
            raise IndexError(f"Body index {body} out of range [0, {self.body_count}).")
        if body in self._body_variants:
            raise ValueError(f"Body {body} already has variants.")
        variants = tuple(variants)
        if not variants:
            raise ValueError("add_body_variants() requires at least one variant.")
        labels = (
            tuple(variant.body_label[0] if variant.body_count else "" for variant in variants)
            if labels is None
            else tuple(labels)
        )
        if len(labels) != len(variants):
            raise ValueError(f"Expected {len(variants)} labels, got {len(labels)}.")
        if not 0 <= initial < len(variants):
            raise IndexError(f"Initial variant {initial} out of range [0, {len(variants)}).")
        # The rows join the body's world at the end of the shapes, which must keep shapes ordered by world.
        world = self.body_world[body]
        tail = self.shape_world[-1] if self.shape_world else -1
        if world >= 0 and (tail > world or (tail < 0 and any(w >= 0 for w in self.shape_world))):
            raise ValueError(
                f"Variants of body {body} in world {world} must be declared before shapes of later worlds "
                "or trailing global shapes are added."
            )
        for variant in variants:
            _validate_variant_builder(self, variant)
        variant_set = _snapshot_variants(variants, labels, self._shape_row_attributes())
        rows = _plan_variant_rows(variant_set, initial, self.body_label[body])
        # Merge the declarations into copies, so the variants' own declarations keep their notify flags.
        declarations: dict[str, ModelBuilder.CustomAttribute] = {}
        for row in rows:
            for candidate in row.candidates:
                for key, declaration, _ in candidate.custom:
                    merged = declarations.get(key)
                    if merged is None:
                        merged = declarations[key] = copy.copy(self.custom_attributes.get(key, declaration))
                    if not self._custom_attribute_specs_match(merged, declaration):
                        raise ValueError(
                            f"Variant shape custom attribute '{key}' is declared differently than in this "
                            "builder or another variant."
                        )
                    if merged.notify_flags is None:
                        merged.notify_flags = declaration.notify_flags
        # Declare every variant's attributes now, so later declarations are checked against them and
        # finalize() declares nothing. This also adopts flags for attributes declared without them.
        for declaration in declarations.values():
            self.add_custom_attribute(declaration)

        variant_materials = {}
        for variant, snapshot in zip(variants, variant_set.variants, strict=True):
            material_ids = self._merge_material_registry(variant)
            for shape in snapshot.shapes:
                material_id = shape.values.get("shape_material_id", -1)
                if material_id >= 0:
                    material_id = material_ids[material_id]
                    shape.values["shape_material_id"] = variant_materials.setdefault(
                        material_id, len(variant_materials)
                    )

        # A row's builder flags are the union over the shapes it can hold, which all have the row's
        # role, so contact pairs and joint filters include every one of them.
        material_ids = tuple(variant_materials)
        row_start = self.shape_count
        for row in rows:
            shape = self._append_shape_row(row.seed, body, world, row.label)
            material_id = row.seed.values.get("shape_material_id", -1)
            if material_id >= 0:
                self.shape_material_id[shape] = material_ids[material_id]
            flags = 0
            for candidate in row.candidates:
                flags |= int(candidate.values["shape_flags"])
            self.shape_flags[shape] = flags
            self.shape_material_friction_mode[shape] = row.friction_mode
            self.body_shapes[body].append(shape)
            if flags & ShapeFlags.COLLIDE_SHAPES:
                self._add_joint_collision_filter_pairs(shape, body)
        self._body_variants[body] = _BodyVariants(variant_set, row_start, initial, material_ids)

    def _shape_row_attributes(self) -> list[str]:
        """Builder SHAPE attributes copied verbatim between shapes."""
        return [
            name
            for name, spec in self._builder_merge_attribute_specs().items()
            if spec.frequency == Model.AttributeFrequency.SHAPE and spec.compaction_policy == "generic"
        ]

    def _append_shape_row(self, row: _VariantShape, body: int, world: int, label: str) -> int:
        """Append a shape with the attributes of ``row``, attached to ``body`` in ``world``."""
        shape = self.shape_count
        self._append_shape_material_id(shape, row.values.get("shape_material_id", -1))
        for name, value in row.values.items():
            if name != "shape_material_id":
                getattr(self, name).append(value)
        self.shape_body[shape] = body
        self.shape_world[shape] = world
        self.shape_label[shape] = label
        for key, declaration, value in row.custom:
            if key not in self.custom_attributes:
                self.add_custom_attribute(declaration)
            self._process_custom_attributes(shape, {key: value}, Model.AttributeFrequency.SHAPE)
        return shape

    # region joints

    def add_joint(
        self,
        joint_type: JointType,
        parent: int,
        child: int,
        *,
        linear_axes: list[JointDofConfig] | None = None,
        angular_axes: list[JointDofConfig] | None = None,
        label: str | None = None,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """
        Generic method to add any type of joint to this ModelBuilder.

        Args:
            joint_type: The type of joint to add (see :ref:`Joint types`).
            parent: The index of the parent body (-1 is the world).
            child: The index of the child body.
            linear_axes: The linear axes (see :class:`JointDofConfig`) of the joint,
                defined in the joint parent anchor frame.
            angular_axes: The angular axes (see :class:`JointDofConfig`) of the joint,
                defined in the joint parent anchor frame.
            label: The label of the joint (optional).
            parent_xform: The transform from the parent body frame to the joint parent anchor frame.
                If None, the identity transform is used.
            child_xform: The transform from the child body frame to the joint child anchor frame.
                If None, the identity transform is used.
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``False`` for non-fixed joints to world, ``True`` otherwise.
            enabled: Whether the joint is enabled (not considered by :class:`SolverFeatherstone`).
            custom_attributes: Dictionary of custom attribute keys (see :attr:`CustomAttribute.key`) to values. Note that custom attributes with frequency :attr:`Model.AttributeFrequency.JOINT_DOF` or :attr:`Model.AttributeFrequency.JOINT_COORD` can be provided as: (1) lists with length equal to the joint's DOF or coordinate count, (2) dicts mapping DOF/coordinate indices to values, or (3) a single scalar value that is broadcast to all DOFs/coordinates of the joint. For joints with zero DOFs (e.g., fixed joints), JOINT_DOF attributes are silently skipped. Custom attributes with frequency :attr:`Model.AttributeFrequency.JOINT` require a single value to be defined.

        Returns:
            The index of the added joint.

        .. note::
            Avoid creating several joints between the same pair of bodies, as this is ambiguous and may be handled
            differently by different solvers. Bodies created with :meth:`add_body` are implicitly connected to the
            world by a free joint. To connect a body to the world with a different joint type, use :meth:`add_link`
            instead.
        """
        if linear_axes is None:
            linear_axes = []
        if angular_axes is None:
            angular_axes = []

        if joint_type in (JointType.BALL, JointType.FREE, JointType.DISTANCE, JointType.ROD):
            if any(dim.rest_q not in (None, 0.0) for dim in angular_axes):
                raise ValueError(
                    "Quaternion joints require a joint-level rest orientation; scalar rest_q must be zero."
                )

        if joint_type == JointType.ROD:
            # Rod material coordinates use canonical XYZ linear and angular ordering,
            # so the axis set is fixed rather than free-form.
            if len(linear_axes) != 3 or len(angular_axes) != 3:
                raise ValueError(
                    "JointType.ROD requires exactly three linear and three angular axes; "
                    "use ModelBuilder.add_joint_rod() to construct the canonical layout."
                )
            expected_axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            for configured, expected in zip(
                (*linear_axes, *angular_axes), (*expected_axes, *expected_axes), strict=True
            ):
                axis = configured.axis
                components = (float(axis[0]), float(axis[1]), float(axis[2]))
                # Canonical axes compare exactly; only non-canonical input pays for the tolerant check.
                if components != expected and not all(
                    math.isfinite(component) and abs(component - target) <= 1.0e-6
                    for component, target in zip(components, expected, strict=True)
                ):
                    raise ValueError(
                        "JointType.ROD requires canonical XYZ linear and XYZ angular axis ordering; "
                        "use ModelBuilder.add_joint_rod() to construct the canonical layout."
                    )
                if configured.target_q != 0.0:
                    raise ValueError(
                        "JointType.ROD requires zero target_q values; "
                        "use add_joint_rod(rest_rotation=...) or joint_rest_q for structural rest."
                    )
                if configured.actuator_mode is not None and configured.actuator_mode != JointTargetMode.NONE:
                    raise ValueError(
                        f"JointType.ROD requires actuator_mode=JointTargetMode.NONE; got {configured.actuator_mode!r}."
                    )
            if any(configured.rest_q not in (None, 0.0) for configured in linear_axes):
                raise ValueError(
                    "JointType.ROD requires zero linear rest_q values because its structural-rest anchors coincide."
                )

        if collision_filter_parent is None:
            collision_filter_parent = self._default_filter_parent(joint_type, parent)

        if parent_xform is None:
            parent_xform = wp.transform()
        else:
            parent_xform = wp.transform(*parent_xform)
        if child_xform is None:
            child_xform = wp.transform()
        else:
            child_xform = wp.transform(*child_xform)

        # Validate that parent and child bodies belong to the current world
        if parent != -1:  # -1 means world/ground
            if parent < 0 or parent >= len(self.body_world):
                raise ValueError(f"Parent body index {parent} is out of range")
            if self.body_world[parent] != self.current_world:
                raise ValueError(
                    f"Cannot create joint: parent body {parent} belongs to world {self.body_world[parent]}, "
                    f"but current world is {self.current_world}"
                )

        if child < 0 or child >= len(self.body_world):
            raise ValueError(f"Child body index {child} is out of range")
        if self.body_world[child] != self.current_world:
            raise ValueError(
                f"Cannot create joint: child body {child} belongs to world {self.body_world[child]}, "
                f"but current world is {self.current_world}"
            )

        has_parallel_joint = False
        parallel_free = False
        for existing_body, existing_joint_idx in (
            *self.joint_parents.get(child, ()),
            *self.joint_children.get(child, ()),
        ):
            if existing_body == parent:
                has_parallel_joint = True
                parallel_free = joint_type == JointType.FREE or self.joint_type[existing_joint_idx] == JointType.FREE
                if parallel_free:
                    break

        if has_parallel_joint:
            if parallel_free:
                warnings.warn(
                    f"Adding a {joint_type.name} joint between parent {parent} and "
                    f"child {child} (label: {self.body_label[child]!r}), but another joint already connects these "
                    f"bodies. A FREE joint parallel to another joint is inconsistent. Use add_link() "
                    f"with the appropriate joint type instead of add_body().",
                    NewtonWarning,
                    stacklevel=_external_warning_stacklevel(),
                )
            else:
                warnings.warn(
                    f"Adding a {joint_type.name} joint between parent {parent} and "
                    f"child {child} (label: {self.body_label[child]!r}), but another joint already connects these "
                    f"bodies. Parallel joints between the same pair of bodies have undefined semantics and may not "
                    f"behave as expected.",
                    NewtonWarning,
                    stacklevel=_external_warning_stacklevel(),
                )

        self.joint_type.append(joint_type)
        joint_idx = self.joint_count - 1
        self.joint_parent.append(parent)
        if child not in self.joint_parents:
            self.joint_parents[child] = [(parent, joint_idx)]
        else:
            self.joint_parents[child].append((parent, joint_idx))
        if parent not in self.joint_children:
            self.joint_children[parent] = [(child, joint_idx)]
        else:
            self.joint_children[parent].append((child, joint_idx))
        self.joint_child.append(child)
        self.joint_X_p.append(parent_xform)
        self.joint_X_c.append(child_xform)
        self.joint_label.append(label or f"joint_{self.joint_count}")
        self.joint_dof_dim.append((len(linear_axes), len(angular_axes)))
        self.joint_enabled.append(enabled)
        self.joint_collision_filter_parent.append(collision_filter_parent)
        self.joint_world.append(self.current_world)
        self.joint_articulation.append(-1)
        self.joint_mimic_joint.append(-1)
        self.joint_mimic_coeffs.append((0.0, 1.0))

        def add_axis_dim(dim: ModelBuilder.JointDofConfig):
            self.joint_axis.append(dim.axis)
            self.joint_target_qd.append(dim.target_qd)

            # Use actuator_mode if explicitly set, otherwise infer from gains
            if joint_type == JointType.ROD:
                # Rod stiffness does not enable joint actuation.
                mode = int(JointTargetMode.NONE)
            elif dim.actuator_mode is not None:
                mode = int(dim.actuator_mode)
            else:
                # Infer has_drive from whether gains are non-zero: non-zero gains imply a drive exists.
                # This ensures freejoints (gains=0) get NONE, while joints with gains get appropriate mode.
                has_drive = dim.target_ke != 0.0 or dim.target_kd != 0.0
                mode = int(JointTargetMode.from_gains(dim.target_ke, dim.target_kd, has_drive=has_drive))

            # Store per-DOF actuator properties
            self.joint_target_mode.append(mode)
            self.joint_target_ke.append(dim.target_ke)
            self.joint_target_kd.append(dim.target_kd)
            self.joint_stiffness.append(dim.stiffness)
            self.joint_damping.append(dim.damping)
            self.joint_limit_ke.append(dim.limit_ke)
            self.joint_limit_kd.append(dim.limit_kd)
            self.joint_armature.append(dim.armature)
            self.joint_effort_limit.append(dim.effort_limit)
            self.joint_velocity_limit.append(dim.velocity_limit)
            self.joint_friction.append(dim.friction)
            if np.isfinite(dim.limit_lower):
                self.joint_limit_lower.append(dim.limit_lower)
            else:
                self.joint_limit_lower.append(-MAXVAL)
            if np.isfinite(dim.limit_upper):
                self.joint_limit_upper.append(dim.limit_upper)
            else:
                self.joint_limit_upper.append(MAXVAL)

        for dim in linear_axes:
            add_axis_dim(dim)
        for dim in angular_axes:
            add_axis_dim(dim)

        dof_count, coord_count = joint_type.dof_count(len(linear_axes) + len(angular_axes))
        cts_count = joint_type.constraint_count(len(linear_axes) + len(angular_axes))

        for _ in range(coord_count):
            self.joint_q.append(0.0)
        target_q_offset = len(self.joint_target_q)
        for _ in range(coord_count):
            self.joint_target_q.append(0.0)
        for _ in range(dof_count):
            self.joint_qd.append(0.0)
            self.joint_f.append(0.0)
            self.joint_act.append(0.0)
        for _ in range(cts_count):
            self.joint_cts.append(0.0)

        if (
            joint_type == JointType.FREE
            or joint_type == JointType.DISTANCE
            or joint_type == JointType.BALL
            or joint_type == JointType.ROD
        ):
            # ensure that a valid quaternion is used for the angular dofs
            self.joint_q[-1] = 1.0

        if (
            joint_type == JointType.BALL
            or joint_type == JointType.FREE
            or joint_type == JointType.DISTANCE
            or joint_type == JointType.ROD
        ):
            if joint_type == JointType.BALL:
                quat_offset = target_q_offset
            else:
                for i, dim in enumerate(linear_axes):
                    self.joint_target_q[target_q_offset + i] = dim.target_q
                quat_offset = target_q_offset + 3

            qx, qy, qz, qw = self._quat_from_axis_targets(
                angular_axes[0].target_q,
                angular_axes[1].target_q,
                angular_axes[2].target_q,
            )
            self.joint_target_q[quat_offset + 0] = qx
            self.joint_target_q[quat_offset + 1] = qy
            self.joint_target_q[quat_offset + 2] = qz
            self.joint_target_q[quat_offset + 3] = qw
        elif joint_type != JointType.FIXED:
            for i, dim in enumerate(linear_axes):
                self.joint_target_q[target_q_offset + i] = dim.target_q
            for i, dim in enumerate(angular_axes):
                self.joint_target_q[target_q_offset + len(linear_axes) + i] = dim.target_q

        if joint_type in (JointType.BALL, JointType.FREE, JointType.DISTANCE, JointType.ROD):
            rest = [dim.rest_q for dim in linear_axes] + [0.0, 0.0, 0.0, 1.0]
        else:
            rest = [dim.rest_q for dim in (*linear_axes, *angular_axes)]
        self._joint_rest_q_authored.extend(value is not None for value in rest)
        self.joint_rest_q.extend(0.0 if value is None else value for value in rest)

        self.joint_q_start.append(self.joint_coord_count)
        self.joint_qd_start.append(self.joint_dof_count)
        self.joint_cts_start.append(self.joint_constraint_count)

        self.joint_dof_count += dof_count
        self.joint_coord_count += coord_count
        self.joint_constraint_count += cts_count

        if collision_filter_parent:
            for child_shape in self.body_shapes[child]:
                if not self._shape_filters_parent(child_shape):
                    continue
                world = self.shape_world[child_shape] if parent == -1 else -1
                for parent_shape in self.body_shapes[parent]:
                    if not self._shape_filters_parent(parent_shape, world):
                        continue
                    self.add_shape_collision_filter_pair(parent_shape, child_shape)

        joint_index = self.joint_count - 1
        if joint_type == JointType.ROD:
            self._init_joint_q_from_body_poses(joint_index, parent, child)

        # Process custom attributes
        if custom_attributes:
            self._process_joint_custom_attributes(
                joint_index=joint_index,
                custom_attrs=custom_attributes,
            )

        return joint_index

    def add_joint_revolute(
        self,
        parent: int,
        child: int,
        *,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        axis: AxisType | Vec3 | JointDofConfig | None = None,
        target_q: float | None = None,
        target_qd: float | None = None,
        target_ke: float | None = None,
        target_kd: float | None = None,
        damping: float | None = None,
        stiffness: float | None = None,
        rest_q: float | None = None,
        limit_lower: float | None = None,
        limit_upper: float | None = None,
        limit_ke: float | None = None,
        limit_kd: float | None = None,
        armature: float | None = None,
        effort_limit: float | None = None,
        velocity_limit: float | None = None,
        friction: float | None = None,
        actuator_mode: JointTargetMode | None = None,
        target_pos: float | None = None,
        target_vel: float | None = None,
        label: str | None = None,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
        **kwargs,
    ) -> int:
        """Adds a revolute (hinge) joint to the model. It has one degree of freedom.

        Args:
            parent: The index of the parent body.
            child: The index of the child body.
            parent_xform: The transform from the parent body frame to the joint parent anchor frame.
            child_xform: The transform from the child body frame to the joint child anchor frame.
            axis: The axis of rotation in the joint parent anchor frame, which is
                the parent body's local frame transformed by `parent_xform`. It can be a :class:`JointDofConfig` object
                whose settings will be used instead of the other arguments.
            target_q: The target position of the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.target_q`` is used.
            target_qd: The target velocity of the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.target_qd`` is used.
            target_ke: The stiffness of the joint target.
            target_kd: The damping of the joint target.
            damping: Passive velocity damping [N·s/m or N·m·s/rad, depending on joint type] always active on the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.damping`` is used.
            stiffness: Passive spring stiffness [N·m/rad]. If None, the default value from ``ModelBuilder.default_joint_cfg.stiffness`` is used.
            rest_q: Spring rest coordinate [rad], which may lie outside joint limits. If None, the default value from ``ModelBuilder.default_joint_cfg.rest_q`` is used.
            limit_lower: The lower limit of the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.limit_lower`` is used.
            limit_upper: The upper limit of the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.limit_upper`` is used.
            limit_ke: The stiffness of the joint limit. If None, the default value from ``ModelBuilder.default_joint_cfg.limit_ke`` is used.
            limit_kd: The damping of the joint limit. If None, the default value from ``ModelBuilder.default_joint_cfg.limit_kd`` is used.
            armature: Artificial inertia added around the joint axis. If None, the default value from ``ModelBuilder.default_joint_cfg.armature`` is used.
            effort_limit: Maximum effort (force/torque) the joint axis can exert. If None, the default value from ``ModelBuilder.default_joint_cfg.effort_limit`` is used.
            velocity_limit: Maximum velocity the joint axis can achieve. If None, the default value from ``ModelBuilder.default_joint_cfg.velocity_limit`` is used.
            friction: Friction coefficient for the joint axis. If None, the default value from ``ModelBuilder.default_joint_cfg.friction`` is used.
            actuator_mode: The actuator mode for the joint axis. If None, the default value from ``ModelBuilder.default_joint_cfg.actuator_mode`` is used.
            target_pos: Deprecated since 1.8; use ``target_q``.
            target_vel: Deprecated since 1.8; use ``target_qd``.
            label: The label of the joint.
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``False`` for joints to world, ``True`` otherwise.
            enabled: Whether the joint is enabled.
            custom_attributes: Dictionary of custom attribute values for JOINT, JOINT_DOF, or JOINT_COORD frequency attributes.

        Returns:
            The index of the added joint.

        """

        target_q = _resolve_joint_target_alias(target_q, target_pos, "target_q", "target_pos")
        target_qd = _resolve_joint_target_alias(target_qd, target_vel, "target_qd", "target_vel")
        if axis is None:
            axis = self.default_joint_cfg.axis
        if isinstance(axis, ModelBuilder.JointDofConfig):
            ax = axis
        else:
            ax = ModelBuilder.JointDofConfig(
                axis=axis,
                limit_lower=limit_lower if limit_lower is not None else self.default_joint_cfg.limit_lower,
                limit_upper=limit_upper if limit_upper is not None else self.default_joint_cfg.limit_upper,
                target_q=target_q if target_q is not None else self.default_joint_cfg.target_q,
                target_qd=target_qd if target_qd is not None else self.default_joint_cfg.target_qd,
                target_ke=target_ke if target_ke is not None else self.default_joint_cfg.target_ke,
                target_kd=target_kd if target_kd is not None else self.default_joint_cfg.target_kd,
                damping=damping if damping is not None else self.default_joint_cfg.damping,
                stiffness=stiffness if stiffness is not None else self.default_joint_cfg.stiffness,
                rest_q=rest_q if rest_q is not None else self.default_joint_cfg.rest_q,
                limit_ke=limit_ke if limit_ke is not None else self.default_joint_cfg.limit_ke,
                limit_kd=limit_kd if limit_kd is not None else self.default_joint_cfg.limit_kd,
                armature=armature if armature is not None else self.default_joint_cfg.armature,
                effort_limit=effort_limit if effort_limit is not None else self.default_joint_cfg.effort_limit,
                velocity_limit=velocity_limit if velocity_limit is not None else self.default_joint_cfg.velocity_limit,
                friction=friction if friction is not None else self.default_joint_cfg.friction,
                actuator_mode=actuator_mode if actuator_mode is not None else self.default_joint_cfg.actuator_mode,
            )
        return self.add_joint(
            JointType.REVOLUTE,
            parent,
            child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            angular_axes=[ax],
            label=label,
            collision_filter_parent=collision_filter_parent,
            enabled=enabled,
            custom_attributes=custom_attributes,
            **kwargs,
        )

    def add_joint_prismatic(
        self,
        parent: int,
        child: int,
        *,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        axis: AxisType | Vec3 | JointDofConfig = Axis.X,
        target_q: float | None = None,
        target_qd: float | None = None,
        target_ke: float | None = None,
        target_kd: float | None = None,
        damping: float | None = None,
        stiffness: float | None = None,
        rest_q: float | None = None,
        limit_lower: float | None = None,
        limit_upper: float | None = None,
        limit_ke: float | None = None,
        limit_kd: float | None = None,
        armature: float | None = None,
        effort_limit: float | None = None,
        velocity_limit: float | None = None,
        friction: float | None = None,
        actuator_mode: JointTargetMode | None = None,
        target_pos: float | None = None,
        target_vel: float | None = None,
        label: str | None = None,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a prismatic (sliding) joint to the model. It has one degree of freedom.

        Args:
            parent: The index of the parent body.
            child: The index of the child body.
            parent_xform: The transform from the parent body frame to the joint parent anchor frame.
            child_xform: The transform from the child body frame to the joint child anchor frame.
            axis: The axis of translation in the joint parent anchor frame, which is
                the parent body's local frame transformed by `parent_xform`. It can be a :class:`JointDofConfig` object
                whose settings will be used instead of the other arguments.
            target_q: The target position of the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.target_q`` is used.
            target_qd: The target velocity of the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.target_qd`` is used.
            target_ke: The stiffness of the joint target.
            target_kd: The damping of the joint target.
            damping: Passive velocity damping [N·s/m or N·m·s/rad, depending on joint type] always active on the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.damping`` is used.
            stiffness: Passive spring stiffness [N/m]. If None, the default value from ``ModelBuilder.default_joint_cfg.stiffness`` is used.
            rest_q: Spring rest coordinate [m], which may lie outside joint limits. If None, the default value from ``ModelBuilder.default_joint_cfg.rest_q`` is used.
            limit_lower: The lower limit of the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.limit_lower`` is used.
            limit_upper: The upper limit of the joint. If None, the default value from ``ModelBuilder.default_joint_cfg.limit_upper`` is used.
            limit_ke: The stiffness of the joint limit. If None, the default value from ``ModelBuilder.default_joint_cfg.limit_ke`` is used.
            limit_kd: The damping of the joint limit. If None, the default value from ``ModelBuilder.default_joint_cfg.limit_kd`` is used.
            armature: Artificial inertia added around the joint axis. If None, the default value from ``ModelBuilder.default_joint_cfg.armature`` is used.
            effort_limit: Maximum effort (force) the joint axis can exert. If None, the default value from ``ModelBuilder.default_joint_cfg.effort_limit`` is used.
            velocity_limit: Maximum velocity the joint axis can achieve. If None, the default value from ``ModelBuilder.default_joint_cfg.velocity_limit`` is used.
            friction: Friction coefficient for the joint axis. If None, the default value from ``ModelBuilder.default_joint_cfg.friction`` is used.
            actuator_mode: The actuator mode for the joint axis. If None, the default value from ``ModelBuilder.default_joint_cfg.actuator_mode`` is used.
            target_pos: Deprecated since 1.8; use ``target_q``.
            target_vel: Deprecated since 1.8; use ``target_qd``.
            label: The label of the joint.
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``False`` for joints to world, ``True`` otherwise.
            enabled: Whether the joint is enabled.
            custom_attributes: Dictionary of custom attribute values for JOINT, JOINT_DOF, or JOINT_COORD frequency attributes.

        Returns:
            The index of the added joint.

        """

        target_q = _resolve_joint_target_alias(target_q, target_pos, "target_q", "target_pos")
        target_qd = _resolve_joint_target_alias(target_qd, target_vel, "target_qd", "target_vel")
        if axis is None:
            axis = self.default_joint_cfg.axis
        if isinstance(axis, ModelBuilder.JointDofConfig):
            ax = axis
        else:
            ax = ModelBuilder.JointDofConfig(
                axis=axis,
                limit_lower=limit_lower if limit_lower is not None else self.default_joint_cfg.limit_lower,
                limit_upper=limit_upper if limit_upper is not None else self.default_joint_cfg.limit_upper,
                target_q=target_q if target_q is not None else self.default_joint_cfg.target_q,
                target_qd=target_qd if target_qd is not None else self.default_joint_cfg.target_qd,
                target_ke=target_ke if target_ke is not None else self.default_joint_cfg.target_ke,
                target_kd=target_kd if target_kd is not None else self.default_joint_cfg.target_kd,
                damping=damping if damping is not None else self.default_joint_cfg.damping,
                stiffness=stiffness if stiffness is not None else self.default_joint_cfg.stiffness,
                rest_q=rest_q if rest_q is not None else self.default_joint_cfg.rest_q,
                limit_ke=limit_ke if limit_ke is not None else self.default_joint_cfg.limit_ke,
                limit_kd=limit_kd if limit_kd is not None else self.default_joint_cfg.limit_kd,
                armature=armature if armature is not None else self.default_joint_cfg.armature,
                effort_limit=effort_limit if effort_limit is not None else self.default_joint_cfg.effort_limit,
                velocity_limit=velocity_limit if velocity_limit is not None else self.default_joint_cfg.velocity_limit,
                friction=friction if friction is not None else self.default_joint_cfg.friction,
                actuator_mode=actuator_mode if actuator_mode is not None else self.default_joint_cfg.actuator_mode,
            )
        return self.add_joint(
            JointType.PRISMATIC,
            parent,
            child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            linear_axes=[ax],
            label=label,
            collision_filter_parent=collision_filter_parent,
            enabled=enabled,
            custom_attributes=custom_attributes,
        )

    def add_joint_ball(
        self,
        parent: int,
        child: int,
        *,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        armature: float | None = None,
        friction: float | None = None,
        damping: float | None = None,
        stiffness: float | None = None,
        actuator_mode: JointTargetMode | None = None,
        label: str | None = None,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a ball (spherical) joint to the model. Its position is defined by a 4D quaternion (xyzw) and its velocity is a 3D vector.

        Args:
            parent: The index of the parent body.
            child: The index of the child body.
            parent_xform: The transform from the parent body frame to the joint parent anchor frame.
            child_xform: The transform from the child body frame to the joint child anchor frame.
            armature: Artificial inertia added around the joint axes. If None, the default value from ``ModelBuilder.default_joint_cfg.armature`` is used.
            friction: Friction coefficient for the joint axes. If None, the default value from ``ModelBuilder.default_joint_cfg.friction`` is used.
            damping: Passive angular velocity damping [N·s/m or N·m·s/rad, depending on joint type] always active on all three BALL joint angular DOFs. If None, the default value from ``ModelBuilder.default_joint_cfg.damping`` is used.
            stiffness: Isotropic passive angular spring stiffness [N·m/rad], supported by SolverMuJoCo. If None, the default value from ``ModelBuilder.default_joint_cfg.stiffness`` is used.
            actuator_mode: The actuator mode for this joint's DOFs. If None, defaults to NONE.
            label: The label of the joint.
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``False`` for joints to world, ``True`` otherwise.
            enabled: Whether the joint is enabled.
            custom_attributes: Dictionary of custom attribute values for JOINT, JOINT_DOF, or JOINT_COORD frequency attributes.

        Returns:
            The index of the added joint.

        .. note::
            The spring rest orientation defaults to the identity quaternion. After adding the joint,
            set its four ``joint_rest_q`` entries in xyzw order using
            ``builder.joint_rest_q[builder.joint_q_start[joint]:builder.joint_q_start[joint] + 4]``.
            The scalar ``default_joint_cfg.rest_q`` does not apply to ball joints.
            To edit the rest orientation after finalization, update :attr:`Model.joint_rest_q`
            and notify the solver with :attr:`ModelFlags.JOINT_DOF_PROPERTIES`.

        .. note:: Target position and velocity control for ball joints is currently only supported in :class:`newton.solvers.SolverMuJoCo`.

        """

        if armature is None:
            armature = self.default_joint_cfg.armature
        if friction is None:
            friction = self.default_joint_cfg.friction
        if stiffness is None:
            stiffness = self.default_joint_cfg.stiffness
        if damping is None:
            damping = self.default_joint_cfg.damping

        x = ModelBuilder.JointDofConfig(
            axis=Axis.X,
            armature=armature,
            friction=friction,
            damping=damping,
            stiffness=stiffness,
            actuator_mode=actuator_mode,
        )
        y = ModelBuilder.JointDofConfig(
            axis=Axis.Y,
            armature=armature,
            friction=friction,
            damping=damping,
            stiffness=stiffness,
            actuator_mode=actuator_mode,
        )
        z = ModelBuilder.JointDofConfig(
            axis=Axis.Z,
            armature=armature,
            friction=friction,
            damping=damping,
            stiffness=stiffness,
            actuator_mode=actuator_mode,
        )

        return self.add_joint(
            JointType.BALL,
            parent,
            child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            angular_axes=[x, y, z],
            label=label,
            collision_filter_parent=collision_filter_parent,
            enabled=enabled,
            custom_attributes=custom_attributes,
        )

    def add_joint_fixed(
        self,
        parent: int,
        child: int,
        *,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        label: str | None = None,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a fixed (static) joint to the model. It has no degrees of freedom.
        See :meth:`collapse_fixed_joints` for a helper function that removes these fixed joints and merges the connecting bodies to simplify the model and improve stability.

        Args:
            parent: The index of the parent body.
            child: The index of the child body.
            parent_xform: The transform of the joint in the parent body's local frame.
            child_xform: The transform of the joint in the child body's local frame.
            label: The label of the joint.
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``True``.
            enabled: Whether the joint is enabled.
            custom_attributes: Dictionary of custom attribute values for JOINT frequency attributes.

        Returns:
            The index of the added joint

        """

        joint_index = self.add_joint(
            JointType.FIXED,
            parent,
            child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            label=label,
            collision_filter_parent=collision_filter_parent,
            enabled=enabled,
        )

        # Process custom attributes (only JOINT frequency is valid for fixed joints)
        if custom_attributes:
            self._process_joint_custom_attributes(joint_index, custom_attributes)

        return joint_index

    def _init_joint_q_from_body_poses(self, joint_id: int, parent: int, child: int) -> None:
        """Initialize q7 from body poses so FK preserves the authored child pose."""
        q_start = self.joint_q_start[joint_id]
        parent_body_xform = wp.transform_identity() if parent == -1 else self.body_q[parent]
        # Compute inverse(parent_body * parent_anchor) * child_body * child_anchor.
        anchor = transform_multiply(parent_body_xform, self.joint_X_p[joint_id])
        joint_q = transform_multiply(
            transform_multiply(transform_inverse(anchor), self.body_q[child]), self.joint_X_c[joint_id]
        )
        self.joint_q[q_start : q_start + 7] = list(joint_q)

    def add_joint_free(
        self,
        child: int,
        *,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        parent: int = -1,
        label: str | None = None,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a free joint to the model.
        It has 7 positional degrees of freedom (first 3 linear and then 4 angular dimensions for the orientation quaternion in `xyzw` notation) and 6 velocity degrees of freedom (see :ref:`Twist conventions in Newton <Twist conventions>`).
        The positional dofs are initialized so that forward kinematics reproduces the child body's transform, accounting for the parent body and both joint anchor transforms (see :attr:`body_q` and the ``xform`` argument to :meth:`add_body`).

        Args:
            child: The index of the child body.
            parent_xform: The transform of the joint in the parent body's local frame.
            child_xform: The transform of the joint in the child body's local frame.
            parent: The index of the parent body (-1 by default to use the world frame, e.g. to make the child body and its children a floating-base mechanism).
            label: The label of the joint.
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``False`` for joints to world, ``True`` otherwise.
            enabled: Whether the joint is enabled.
            custom_attributes: Dictionary of custom attribute values for JOINT, JOINT_DOF, or JOINT_COORD frequency attributes.

        Returns:
            The index of the added joint.

        """

        joint_id = self.add_joint(
            JointType.FREE,
            parent,
            child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            label=label,
            collision_filter_parent=collision_filter_parent,
            enabled=enabled,
            linear_axes=[
                ModelBuilder.JointDofConfig.create_unlimited(Axis.X),
                ModelBuilder.JointDofConfig.create_unlimited(Axis.Y),
                ModelBuilder.JointDofConfig.create_unlimited(Axis.Z),
            ],
            angular_axes=[
                ModelBuilder.JointDofConfig.create_unlimited(Axis.X),
                ModelBuilder.JointDofConfig.create_unlimited(Axis.Y),
                ModelBuilder.JointDofConfig.create_unlimited(Axis.Z),
            ],
            custom_attributes=custom_attributes,
        )
        self._init_joint_q_from_body_poses(joint_id, parent, child)
        return joint_id

    def add_joint_distance(
        self,
        parent: int,
        child: int,
        *,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        min_distance: float = -1.0,
        max_distance: float = 1.0,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
        label: str | None = None,
    ) -> int:
        """Adds a distance joint to the model. The distance joint constraints the distance between the joint anchor points on the two bodies (see :ref:`FK-IK`) it connects to the interval [`min_distance`, `max_distance`].
        It has 7 positional degrees of freedom (first 3 linear and then 4 angular dimensions for the orientation quaternion in `xyzw` notation) and 6 velocity degrees of freedom (first 3 linear and then 3 angular velocity dimensions).

        Args:
            parent: The index of the parent body.
            child: The index of the child body.
            parent_xform: The transform of the joint in the parent body's local frame.
            child_xform: The transform of the joint in the child body's local frame.
            min_distance: The minimum distance between the bodies (no limit if negative).
            max_distance: The maximum distance between the bodies (no limit if negative).
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``False`` for joints to world, ``True`` otherwise.
            enabled: Whether the joint is enabled.
            custom_attributes: Dictionary of custom attribute values for JOINT, JOINT_DOF, or JOINT_COORD frequency attributes.
            label: The label of the joint.

        Returns:
            The index of the added joint.

        .. note:: Distance limits are currently enforced only by :class:`newton.solvers.SolverXPBD` and,
            on a joint that roots its articulation with ``enable_joint_limits=True``,
            :class:`newton.solvers.SolverSteel`.

        """

        ax = ModelBuilder.JointDofConfig(
            axis=(1.0, 0.0, 0.0),
            limit_lower=min_distance,
            limit_upper=max_distance,
        )
        return self.add_joint(
            JointType.DISTANCE,
            parent,
            child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            label=label,
            linear_axes=[
                ax,
                ModelBuilder.JointDofConfig.create_unlimited(Axis.Y),
                ModelBuilder.JointDofConfig.create_unlimited(Axis.Z),
            ],
            angular_axes=[
                ModelBuilder.JointDofConfig.create_unlimited(Axis.X),
                ModelBuilder.JointDofConfig.create_unlimited(Axis.Y),
                ModelBuilder.JointDofConfig.create_unlimited(Axis.Z),
            ],
            collision_filter_parent=collision_filter_parent,
            enabled=enabled,
            custom_attributes=custom_attributes,
        )

    def add_joint_d6(
        self,
        parent: int,
        child: int,
        *,
        linear_axes: Sequence[JointDofConfig] | None = None,
        angular_axes: Sequence[JointDofConfig] | None = None,
        label: str | None = None,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
        **kwargs,
    ) -> int:
        """Adds a generic joint with custom linear and angular axes. The number of axes determines the number of degrees of freedom of the joint.

        Args:
            parent: The index of the parent body.
            child: The index of the child body.
            linear_axes: A list of linear axes.
            angular_axes: A list of angular axes.
            label: The label of the joint.
            parent_xform: The transform from the parent body frame to the joint parent anchor frame.
            child_xform: The transform from the child body frame to the joint child anchor frame.
            armature: Artificial inertia added around the joint axes. If None, the default value from ``ModelBuilder.default_joint_cfg.armature`` is used.
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``False`` for joints to world, ``True`` otherwise.
            enabled: Whether the joint is enabled.
            custom_attributes: Dictionary of custom attribute values for JOINT, JOINT_DOF, or JOINT_COORD frequency attributes.

        Returns:
            The index of the added joint.

        """
        if linear_axes is None:
            linear_axes = []
        if angular_axes is None:
            angular_axes = []

        return self.add_joint(
            JointType.D6,
            parent,
            child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            linear_axes=list(linear_axes),
            angular_axes=list(angular_axes),
            label=label,
            collision_filter_parent=collision_filter_parent,
            enabled=enabled,
            custom_attributes=custom_attributes,
            **kwargs,
        )

    def add_joint_rod(
        self,
        parent: int,
        child: int,
        *,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        rest_rotation: Quat | None = None,
        stretch_stiffness: float | None = None,
        stretch_damping: float | None = None,
        shear_stiffness: float | None = None,
        shear_damping: float | None = None,
        bend_stiffness: float | None = None,
        bend_damping: float | None = None,
        twist_stiffness: float | None = None,
        twist_damping: float | None = None,
        label: str | None = None,
        collision_filter_parent: bool | None = None,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
        **kwargs,
    ) -> int:
        """Adds a rod joint to the model.

        Its kinematic state uses a 7-coordinate relative pose in ``joint_q`` and
        a 6-DoF relative twist in ``joint_qd``. See :ref:`Rod joints` for
        structural-rest conventions.

        Rod joints have split linear stretch/shear material response plus
        separate angular bend and twist response. When both ``shear_stiffness`` and
        ``shear_damping`` are omitted, shear uses the stretch stiffness /
        damping, reproducing the isotropic linear energy while using the
        split layout. When both ``twist_stiffness`` and ``twist_damping`` are
        omitted, twist uses the bend stiffness / damping, reproducing the
        isotropic angular energy while using the split layout.

        .. note::

            Rod joints are supported by :class:`newton.solvers.SolverVBD`. Their
            six canonical axes represent four material responses: stretch,
            shear, bend, and twist. Rod body transforms are integrated directly
            by :class:`newton.solvers.SolverVBD`, while :func:`newton.eval_fk`
            can reconstruct them from ``joint_q`` and ``joint_qd``.

            Rod joints use each anchor frame's local ``+Z`` as the corresponding
            segment's material tangent axis for separating axial stretch from
            shear and twist from bend. At structural rest, the transformed
            parent and child anchor points coincide. :meth:`add_rod` satisfies
            both conventions automatically.

        Args:
            parent: The index of the parent body.
            child: The index of the child body.
            parent_xform: The transform from the parent body frame to the joint parent anchor frame; its
                translation is the attachment point and its local ``+Z`` axis is the parent-side material
                tangent.
            child_xform: The transform from the child body frame to the joint child anchor frame; its
                translation is the attachment point and its local ``+Z`` axis is the child-side material
                tangent.
            rest_rotation: Child anchor rotation relative to the parent anchor at structural rest
                [unitless quaternion], stored in :attr:`joint_rest_q`. If None, it uses the initial
                relative anchor rotation at creation.
            stretch_stiffness: Rod stretch stiffness (stored as ``target_ke``) [N/m]. If None, defaults to 1.0e5.
            stretch_damping: Rod stretch damping [N·s/m] (stored as ``target_kd``). If None,
                defaults to 0.0.
            shear_stiffness: Optional transverse shear stiffness [N/m]. If None,
                defaults to ``stretch_stiffness``.
            shear_damping: Optional transverse shear damping [N·s/m]. If None, defaults to
                ``stretch_damping`` only when both ``shear_stiffness`` and ``shear_damping`` are None. Otherwise
                defaults to 0.0.
            bend_stiffness: Rod bend stiffness (stored as ``target_ke``) [N·m/rad].
                If None, defaults to 0.0.
            bend_damping: Rod bend damping [N·m·s/rad] (stored as ``target_kd``). If None, defaults to 0.0.
            twist_stiffness: Optional twist stiffness [N·m/rad]. If None,
                defaults to ``bend_stiffness``.
            twist_damping: Optional twist damping [N·m·s/rad]. If None, defaults to ``bend_damping`` only when
                both ``twist_stiffness`` and ``twist_damping`` are None. Otherwise defaults to 0.0.
            label: The label of the joint.
            collision_filter_parent: Whether to filter collisions between shapes of the parent and child bodies. Defaults to ``False`` for joints to world, ``True`` otherwise.
            enabled: Whether the joint is enabled.
            custom_attributes: Dictionary of custom attribute values for JOINT, JOINT_DOF, or JOINT_COORD
                frequency attributes.

        Returns:
            The index of the added joint.

        Raises:
            ValueError: If ``rest_rotation`` contains non-finite values or has zero
                norm, or if any material stiffness is negative.

        """
        rest_rotation_value = None
        if rest_rotation is not None:
            components = tuple(float(value) for value in rest_rotation)
            rotation_norm = math.hypot(*components)
            if not math.isfinite(rotation_norm):
                raise ValueError("add_joint_rod: rest_rotation must contain finite values")
            if rotation_norm == 0.0:
                raise ValueError("add_joint_rod: rest_rotation must be a nonzero quaternion")
            rest_rotation_value = wp.quat(*(component / rotation_norm for component in components))

        # Linear DOFs (stretch and shear). Default shear to stretch so omitted
        # shear reproduces the isotropic linear anchor energy in the split layout.
        stretch_ke = 1.0e5 if stretch_stiffness is None else stretch_stiffness
        stretch_kd = 0.0 if stretch_damping is None else stretch_damping
        if shear_stiffness is None and shear_damping is None:
            shear_ke = stretch_ke
            shear_kd = stretch_kd
        else:
            shear_ke = stretch_ke if shear_stiffness is None else shear_stiffness
            shear_kd = 0.0 if shear_damping is None else shear_damping
        # Angular DOFs (bend and twist). Default twist to bend so omitted twist
        # reproduces the isotropic angular energy in the split layout.
        bend_ke = 0.0 if bend_stiffness is None else bend_stiffness
        bend_kd = 0.0 if bend_damping is None else bend_damping
        if twist_stiffness is None and twist_damping is None:
            twist_ke = bend_ke
            twist_kd = bend_kd
        else:
            twist_ke = bend_ke if twist_stiffness is None else twist_stiffness
            twist_kd = 0.0 if twist_damping is None else twist_damping
        if stretch_ke < 0.0 or shear_ke < 0.0 or bend_ke < 0.0 or twist_ke < 0.0:
            raise ValueError(
                "add_joint_rod: stretch_stiffness, shear_stiffness, bend_stiffness, and twist_stiffness must be >= 0"
            )
        material_axis = functools.partial(
            ModelBuilder.JointDofConfig,
            actuator_mode=JointTargetMode.NONE,
        )
        linear_axes = [
            material_axis(axis=Axis.X, target_ke=shear_ke, target_kd=shear_kd),
            material_axis(axis=Axis.Y, target_ke=shear_ke, target_kd=shear_kd),
            material_axis(axis=Axis.Z, target_ke=stretch_ke, target_kd=stretch_kd),
        ]
        angular_axes = [
            material_axis(axis=Axis.X, target_ke=bend_ke, target_kd=bend_kd),
            material_axis(axis=Axis.Y, target_ke=bend_ke, target_kd=bend_kd),
            material_axis(axis=Axis.Z, target_ke=twist_ke, target_kd=twist_kd),
        ]

        joint_id = self.add_joint(
            JointType.ROD,
            parent,
            child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            linear_axes=linear_axes,
            angular_axes=angular_axes,
            label=label,
            collision_filter_parent=collision_filter_parent,
            enabled=enabled,
            custom_attributes=custom_attributes,
            **kwargs,
        )
        q_start = self.joint_q_start[joint_id]
        if rest_rotation_value is None:
            rest_rotation_value = wp.quat(*self.joint_q[q_start + 3 : q_start + 7])
        self.joint_rest_q[q_start : q_start + 3] = [0.0, 0.0, 0.0]
        self.joint_rest_q[q_start + 3 : q_start + 7] = list(rest_rotation_value)
        return joint_id

    def add_tendon(
        self, route: Sequence[TendonGuide], *, label: str | None = None, custom_attributes: dict[str, Any] | None = None
    ) -> int:
        """Add a complete experimental massless routed tendon atomically.

        Each guide after the first owns the incoming span's material parameters.
        All guides must belong to one simulation world. A guide with ``body=-1``
        is fixed in world space and belongs to :attr:`current_world`. Roller guides
        may be dynamic only when internal and not adjacent to another dynamic guide.
        The route is validated and copied before any tendon arrays are changed.
        Author world-attached routes in the source builder before :meth:`add_world`
        or :meth:`replicate`; those methods end outside the copied world contexts.

        .. experimental::

            This API represents an open, ordered route; it does not infer closed
            loops or change the guide order during simulation.

        Args:
            route: At least two ordered guides. The first and last must be anchors.
            label: Tendon name; defaults to ``tendon_{index}``.
            custom_attributes: Values of declared ``TENDON``-frequency attributes.
                Guide and incoming-span attributes are supplied on each :class:`TendonGuide`.

        Returns:
            Tendon index. Its flattened guide range begins at
            ``tendon_start[index]`` and contains ``len(route)`` guides.

        Raises:
            TypeError: If a route entry is not a :class:`~newton.TendonGuide`.
            ValueError: If the route has fewer than two guides, either endpoint is not an anchor,
                or its geometry, material parameters, body references, or dynamic-routing topology are invalid.
        """
        route = tuple(route)
        if len(route) < 2:
            raise ValueError("A tendon requires at least two route guides")

        # Validate every custom-attribute batch before mutating the builder.
        batches = [(self.tendon_count, dict(custom_attributes or {}), Model.AttributeFrequency.TENDON)]
        for index, guide in enumerate(route):
            if not isinstance(guide, TendonGuide):
                raise TypeError("Each tendon route entry must be a TendonGuide")
            batches.append(
                (
                    self.tendon_guide_count + index,
                    dict(guide.custom_attributes or {}),
                    Model.AttributeFrequency.TENDON_GUIDE,
                )
            )
            if index == 0 and guide.segment_custom_attributes:
                raise ValueError("The first tendon guide has no incoming segment for custom attributes")
            if index:
                batches.append(
                    (
                        self.tendon_segment_count + index - 1,
                        dict(guide.segment_custom_attributes or {}),
                        Model.AttributeFrequency.TENDON_SEGMENT,
                    )
                )
        for _, attributes, frequency in batches:
            for name in attributes:
                attribute = self.custom_attributes.get(name)
                if attribute is None:
                    raise AttributeError(
                        f"Custom attribute '{name}' is not defined; declare it with add_custom_attribute()"
                    )
                if attribute.frequency != frequency:
                    raise ValueError(
                        f"Custom attribute '{name}' has frequency {attribute.frequency}, expected {frequency}"
                    )
        normalized = []
        tendon_world = None
        previous_dynamic = False
        for index, guide in enumerate(route):
            body = guide.body
            if not self._is_integer_scalar(body) or body < -1 or body >= self.body_count:
                raise ValueError(f"Tendon guide body index {body} is out of range")
            body = int(body)
            world = self.body_world[body] if body >= 0 else self.current_world
            if tendon_world is not None and world != tendon_world:
                raise ValueError("All guides in a tendon must belong to the same world")
            tendon_world = world
            try:
                guide_type = TendonGuideType(guide.guide_type)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid tendon guide type: {guide.guide_type}") from error
            if guide_type != TendonGuideType.ANCHOR and index in (0, len(route) - 1):
                end = "first" if index == 0 else "last"
                raise ValueError(f"The {end} guide of an open tendon must be an ANCHOR, got {guide_type.name}")
            if guide.orientation not in (-1, 1):
                raise ValueError("Tendon guide orientation must be -1 or 1")

            values = {}
            for name, raw_value in (
                ("radius", guide.radius),
                ("friction coefficient", guide.mu),
                ("compliance", guide.compliance),
                ("damping", guide.damping),
                ("rest length", guide.rest_length),
            ):
                try:
                    value = float(raw_value)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"Tendon {name} must be finite") from error
                if not math.isfinite(value) or (name != "rest length" and value < 0.0):
                    raise ValueError(f"Tendon {name} must be finite and non-negative")
                values[name] = value
            if guide_type == TendonGuideType.ROLLER and values["radius"] == 0.0:
                raise ValueError("ROLLER tendon guides require a positive radius")
            if index == 0 and (
                values["compliance"] != 0.0 or values["damping"] != 0.0 or values["rest length"] != -1.0
            ):
                raise ValueError(
                    "The first tendon guide has no incoming segment; leave its material parameters at defaults"
                )
            try:
                offset = tuple(float(value) for value in guide.offset)
                axis = tuple(float(value) for value in guide.axis)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Tendon guide offset and axis must contain three finite values") from error
            if len(offset) != 3 or len(axis) != 3:
                raise ValueError("Tendon guide offset and axis must each contain three values")
            if not all(math.isfinite(value) for value in (*offset, *axis)):
                raise ValueError("Tendon guide offset and axis must be finite")
            axis_length = math.hypot(*axis)
            if axis_length == 0.0 or not math.isfinite(axis_length):
                raise ValueError("Tendon guide axis must be non-zero and have finite length")
            axis = tuple(value / axis_length for value in axis)

            if guide.dynamic and guide_type != TendonGuideType.ROLLER:
                raise ValueError("dynamic routing is only supported for ROLLER tendon guides")
            if guide.dynamic and previous_dynamic:
                raise ValueError("Consecutive dynamic ROLLER tendon guides are not supported")
            previous_dynamic = guide.dynamic
            normalized.append(
                TendonGuide(
                    body=body,
                    guide_type=guide_type,
                    radius=values["radius"],
                    orientation=guide.orientation,
                    mu=values["friction coefficient"],
                    dynamic=guide.dynamic,
                    offset=offset,
                    axis=axis,
                    compliance=values["compliance"],
                    damping=values["damping"],
                    rest_length=values["rest length"],
                )
            )

        tendon_idx = len(self.tendon_start)
        self.tendon_label.append(label or f"tendon_{tendon_idx}")
        self.tendon_world.append(tendon_world)
        self.tendon_start.append(len(self.tendon_guide_body))
        for index, guide in enumerate(normalized):
            self.tendon_guide_body.append(guide.body)
            self.tendon_guide_type.append(int(guide.guide_type))
            self.tendon_guide_radius.append(guide.radius)
            self.tendon_guide_orientation.append(guide.orientation)
            self.tendon_guide_mu.append(guide.mu)
            self.tendon_guide_flags.append(int(TendonGuideFlags.DYNAMIC) if guide.dynamic else 0)
            self.tendon_guide_offset.append(guide.offset)
            self.tendon_guide_axis.append(guide.axis)
            if index > 0:
                self.tendon_segment_compliance.append(guide.compliance)
                self.tendon_segment_damping.append(guide.damping)
                self.tendon_segment_rest_length.append(guide.rest_length)
        for index, attributes, frequency in batches:
            self._process_custom_attributes(index, attributes, frequency)
        return tendon_idx

    def _set_joint_rod_material_gains(
        self,
        joint: int,
        *,
        stretch_stiffness: float | None = None,
        stretch_damping: float | None = None,
        shear_stiffness: float | None = None,
        shear_damping: float | None = None,
        bend_stiffness: float | None = None,
        bend_damping: float | None = None,
        twist_stiffness: float | None = None,
        twist_damping: float | None = None,
    ) -> None:
        """Overwrite non-None material gains in :meth:`add_joint_rod` axis order.

        Args:
            joint: Rod joint index.
            stretch_stiffness: Per-joint stretch stiffness [N/m], or ``None`` to preserve it.
            stretch_damping: Per-joint stretch damping [N·s/m], or ``None`` to preserve it.
            shear_stiffness: Per-joint shear stiffness [N/m], or ``None`` to preserve it.
            shear_damping: Per-joint shear damping [N·s/m], or ``None`` to preserve it.
            bend_stiffness: Per-joint bend stiffness [N·m/rad], or ``None`` to preserve it.
            bend_damping: Per-joint bend damping [N·m·s/rad], or ``None`` to preserve it.
            twist_stiffness: Per-joint twist stiffness [N·m/rad], or ``None`` to preserve it.
            twist_damping: Per-joint twist damping [N·m·s/rad], or ``None`` to preserve it.
        """
        joint_type = self.joint_type[joint]
        joint_dof_dim = self.joint_dof_dim[joint]
        if joint_type != JointType.ROD or joint_dof_dim != (3, 3):
            raise ValueError(
                "_set_joint_rod_material_gains() expected the six-DOF ROD layout "
                f"(3 linear, 3 angular); got joint type {JointType(joint_type).name} with dimensions "
                f"{joint_dof_dim}. Update the ROD material-axis mapping when changing its DOF layout."
            )
        dof_start = self.joint_qd_start[joint]
        axis_stiffnesses = (
            shear_stiffness,
            shear_stiffness,
            stretch_stiffness,
            bend_stiffness,
            bend_stiffness,
            twist_stiffness,
        )
        axis_dampings = (
            shear_damping,
            shear_damping,
            stretch_damping,
            bend_damping,
            bend_damping,
            twist_damping,
        )
        for offset, (stiffness, damping) in enumerate(zip(axis_stiffnesses, axis_dampings, strict=True)):
            if stiffness is not None or damping is not None:
                dof = dof_start + offset
                if stiffness is not None:
                    self.joint_target_ke[dof] = stiffness
                if damping is not None:
                    self.joint_target_kd[dof] = damping

    @staticmethod
    def _validate_rod_stiffness_inputs(
        method_name: str,
        *,
        stretch_stiffness: float | None,
        shear_stiffness: float | None,
        bend_stiffness: float | None,
        twist_stiffness: float | None,
    ) -> None:
        """Validate direct per-joint rod stiffness inputs."""
        stiffnesses = (
            ("stretch_stiffness", stretch_stiffness),
            ("shear_stiffness", shear_stiffness),
            ("bend_stiffness", bend_stiffness),
            ("twist_stiffness", twist_stiffness),
        )
        for name, stiffness in stiffnesses:
            if stiffness is not None and (not math.isfinite(stiffness) or stiffness < 0.0):
                raise ValueError(f"{method_name}: {name} must be finite and >= 0")

    @staticmethod
    def _validate_rod_rigidity_topology(
        point_count: int,
        edges: np.ndarray,
        *,
        wrap_in_articulation: bool,
    ) -> None:
        """Validate topology for automatic section-rigidity discretization."""
        if len(edges) >= 2 and Rod._is_ordered_chain_topology(point_count, edges):
            return

        degrees = np.bincount(edges.reshape(-1), minlength=point_count)
        if np.any(degrees > 2):
            raise ValueError(
                "add_rod: automatic section-rigidity discretization requires at most 2 incident segments per point; "
                "provide explicit builder stiffnesses for a branched graph"
            )
        if not wrap_in_articulation:
            return

        parents = list(range(point_count))

        def find(point: int) -> int:
            while parents[point] != point:
                parents[point] = parents[parents[point]]
                point = parents[point]
            return point

        for start, end in edges:
            start_root = find(int(start))
            end_root = find(int(end))
            if start_root == end_root:
                raise ValueError(
                    "add_rod: automatic section-rigidity discretization for a cyclic graph requires "
                    "wrap_in_articulation=False so every adjacency joint is retained; otherwise provide "
                    "explicit builder stiffnesses"
                )
            parents[end_root] = start_root

    def _set_joint_rod_stiffnesses_from_rigidities(
        self,
        segment_lengths: Sequence[float],
        body_indices: list[int],
        joint_indices: list[int],
        *,
        stretch_rigidity: float | None,
        shear_rigidity: float | None,
        bend_rigidity: float | None,
        twist_rigidity: float | None,
    ) -> None:
        """Convert section rigidities into joint stiffnesses using local dual lengths."""
        if stretch_rigidity is None and shear_rigidity is None and bend_rigidity is None and twist_rigidity is None:
            return

        segment_length_by_body = dict(zip(body_indices, segment_lengths, strict=True))
        for joint in joint_indices:
            dual_length = float(
                0.5
                * (segment_length_by_body[self.joint_parent[joint]] + segment_length_by_body[self.joint_child[joint]])
            )
            self._set_joint_rod_material_gains(
                joint,
                stretch_stiffness=None if stretch_rigidity is None else stretch_rigidity / dual_length,
                shear_stiffness=None if shear_rigidity is None else shear_rigidity / dual_length,
                bend_stiffness=None if bend_rigidity is None else bend_rigidity / dual_length,
                twist_stiffness=None if twist_rigidity is None else twist_rigidity / dual_length,
            )

    def set_joint_mimic(
        self,
        joint: int,
        reference_joint: int | None,
        *,
        coeffs: Vec2 = (0.0, 1.0),
    ) -> None:
        """Configure a PRISMATIC, REVOLUTE, or D6 joint to mimic another with matching dimensions.

        The relationship is applied componentwise to every position and
        velocity coordinate. The follower coordinates are defined by
        ``q[joint] = coeffs[0] + coeffs[1] * q[reference_joint]`` and
        ``qd[joint] = coeffs[1] * qd[reference_joint]``. Passing ``None`` as
        ``reference_joint`` clears the relationship.

        Quaternion joints (BALL, FREE, DISTANCE, and ROD) cannot be followers
        or references because the componentwise relationship does not preserve
        unit quaternions. FIXED joints have no coordinates to mimic and are also
        not supported.

        Mimic chains are not supported: the reference joint must be independent,
        and a joint referenced by another mimic joint cannot become a follower.
        When both joints belong to articulations, they must share an articulation.
        This is checked again during finalization after articulation assignment.

        Args:
            joint: Index of the follower joint.
            reference_joint: Index of the reference joint, or ``None`` to make
                ``joint`` independent.
            coeffs: Offset and multiplier applied componentwise to the reference
                coordinates [m or rad, dimensionless].

        Raises:
            ValueError: If an index is invalid, either joint type is unsupported,
                a D6 joint has more than three angular axes, the joint dimensions
                differ, the joints belong to different worlds or articulations, the
                coefficients are not finite, or the relationship creates a mimic
                chain.
        """
        joint_count = self.joint_count
        if joint < 0 or joint >= joint_count:
            raise ValueError(f"Invalid follower joint index {joint}; expected 0..{joint_count - 1}")

        if reference_joint is None:
            self.joint_mimic_joint[joint] = -1
            self.joint_mimic_coeffs[joint] = (0.0, 1.0)
            return

        if reference_joint < 0 or reference_joint >= joint_count:
            raise ValueError(f"Invalid reference joint index {reference_joint}; expected 0..{joint_count - 1}")
        if joint == reference_joint:
            raise ValueError(f"Joint {joint} cannot mimic itself")

        if (
            self.joint_type[joint] not in _SUPPORTED_JOINT_TYPES
            or self.joint_type[reference_joint] not in _SUPPORTED_JOINT_TYPES
        ):
            supported_types = ", ".join(JointType(joint_type).name for joint_type in sorted(_SUPPORTED_JOINT_TYPES))
            raise ValueError(
                f"Mimic followers and references only support {supported_types} joints. "
                f"Follower joint {joint} has type {self.joint_type[joint].name}; "
                f"reference joint {reference_joint} has type {self.joint_type[reference_joint].name}."
            )

        follower_angular_count = self.joint_dof_dim[joint][1]
        reference_angular_count = self.joint_dof_dim[reference_joint][1]
        if max(follower_angular_count, reference_angular_count) > 3:
            raise ValueError(
                "Mimic D6 joints support at most 3 angular axes; "
                f"follower joint {joint} has {follower_angular_count}, "
                f"reference joint {reference_joint} has {reference_angular_count}."
            )

        follower_dimensions = self.joint_type[joint].dof_count(sum(self.joint_dof_dim[joint]))
        reference_dimensions = self.joint_type[reference_joint].dof_count(sum(self.joint_dof_dim[reference_joint]))
        if follower_dimensions != reference_dimensions:
            follower_qd_dim, follower_q_dim = follower_dimensions
            reference_qd_dim, reference_q_dim = reference_dimensions
            raise ValueError(
                "Mimic joints must have matching position and velocity dimensions. "
                f"Follower joint {joint} has (q={follower_q_dim}, qd={follower_qd_dim}); "
                f"reference joint {reference_joint} has (q={reference_q_dim}, qd={reference_qd_dim})."
            )

        follower_world = self.joint_world[joint]
        reference_world = self.joint_world[reference_joint]
        if follower_world != reference_world:
            raise ValueError(
                "Mimic joints must belong to the same world. "
                f"follower_world={follower_world}, reference_world={reference_world}."
            )

        follower_articulation = self.joint_articulation[joint]
        reference_articulation = self.joint_articulation[reference_joint]
        if (
            follower_articulation >= 0
            and reference_articulation >= 0
            and follower_articulation != reference_articulation
        ):
            raise ValueError(
                "Mimic joints must belong to the same articulation. "
                f"follower_articulation={follower_articulation}, "
                f"reference_articulation={reference_articulation}."
            )

        offset = float(coeffs[0])
        multiplier = float(coeffs[1])
        if not math.isfinite(offset) or not math.isfinite(multiplier):
            raise ValueError(f"Mimic coefficients must be finite, got ({offset}, {multiplier})")

        if self.joint_mimic_joint[reference_joint] != -1:
            raise ValueError(f"Reference joint {reference_joint} is already a mimic joint")
        if joint in self.joint_mimic_joint:
            raise ValueError(f"Follower joint {joint} is already referenced by another mimic joint")

        self.joint_mimic_joint[joint] = reference_joint
        self.joint_mimic_coeffs[joint] = (offset, multiplier)

    # endregion

    def plot_articulation(
        self,
        show_body_labels: bool = True,
        show_joint_labels: bool = True,
        show_joint_types: bool = True,
        plot_shapes: bool = True,
        show_shape_labels: bool = True,
        show_shape_types: bool = True,
        show_legend: bool = True,
    ) -> None:
        """
        Visualizes the model's articulation graph using matplotlib and networkx.
        Uses the spring layout algorithm from networkx to arrange the nodes.
        Bodies are shown as orange squares, shapes are shown as blue circles.

        Args:
            show_body_labels: Whether to show the body labels or indices
            show_joint_labels: Whether to show the joint labels or indices
            show_joint_types: Whether to show the joint types
            plot_shapes: Whether to render the shapes connected to the rigid bodies
            show_shape_labels: Whether to show the shape labels or indices
            show_shape_types: Whether to show the shape geometry types
            show_legend: Whether to show a legend
        """
        import matplotlib.pyplot as plt
        import networkx as nx

        def joint_type_str(type):
            if type == JointType.FREE:
                return "free"
            elif type == JointType.BALL:
                return "ball"
            elif type == JointType.PRISMATIC:
                return "prismatic"
            elif type == JointType.REVOLUTE:
                return "revolute"
            elif type == JointType.D6:
                return "D6"
            elif type == JointType.FIXED:
                return "fixed"
            elif type == JointType.DISTANCE:
                return "distance"
            elif type == JointType.ROD:
                return "rod"
            return "unknown"

        def shape_type_str(type):
            if type == GeoType.SPHERE:
                return "sphere"
            if type == GeoType.BOX:
                return "box"
            if type == GeoType.CAPSULE:
                return "capsule"
            if type == GeoType.CYLINDER:
                return "cylinder"
            if type == GeoType.CONE:
                return "cone"
            if type == GeoType.MESH:
                return "mesh"
            if type == GeoType.PLANE:
                return "plane"
            if type == GeoType.CONVEX_MESH:
                return "convex_hull"
            if type == GeoType.NONE:
                return "none"
            return "unknown"

        if show_body_labels:
            vertices = ["world", *self.body_label]
        else:
            vertices = ["-1"] + [str(i) for i in range(self.body_count)]
        if plot_shapes:
            for i in range(self.shape_count):
                shape_label = []
                if show_shape_labels:
                    shape_label.append(self.shape_label[i])
                if show_shape_types:
                    shape_label.append(f"({shape_type_str(self.shape_type[i])})")
                vertices.append("\n".join(shape_label))
        edges = []
        edge_labels = []
        edge_colors = []
        for i in range(self.joint_count):
            edge = (self.joint_child[i] + 1, self.joint_parent[i] + 1)
            edges.append(edge)
            if show_joint_labels:
                joint_label = self.joint_label[i]
            else:
                joint_label = str(i)
            if show_joint_types:
                joint_label += f"\n({joint_type_str(self.joint_type[i])})"
            edge_labels.append(joint_label)
            art_id = self.joint_articulation[i]
            if art_id == -1:
                edge_colors.append("r")
            else:
                edge_colors.append("k")

        if plot_shapes:
            for i in range(self.shape_count):
                edges.append((len(self.body_label) + i + 1, self.shape_body[i] + 1))

        # plot graph
        G = nx.DiGraph()
        for i in range(len(vertices)):
            G.add_node(i, label=vertices[i])
        for i in range(len(edges)):
            label = edge_labels[i] if i < len(edge_labels) else ""
            G.add_edge(edges[i][0], edges[i][1], label=label)
        pos = nx.spring_layout(G, iterations=250)
        # pos = nx.kamada_kawai_layout(G)
        nx.draw_networkx_edges(G, pos, node_size=100, edgelist=edges, edge_color=edge_colors, arrows=True)
        # render body vertices
        draw_args = {"node_size": 100}
        bodies = nx.subgraph(G, list(range(self.body_count + 1)))
        nx.draw_networkx_nodes(bodies, pos, node_color="orange", node_shape="s", **draw_args)
        if plot_shapes:
            # render shape vertices
            shapes = nx.subgraph(G, list(range(self.body_count + 1, len(vertices))))
            nx.draw_networkx_nodes(shapes, pos, node_color="skyblue", **draw_args)
            nx.draw_networkx_edges(
                G, pos, node_size=0, edgelist=edges[self.joint_count :], edge_color="gray", style="dashed"
            )
        edge_labels = nx.get_edge_attributes(G, "label")
        nx.draw_networkx_edge_labels(
            G, pos, edge_labels=edge_labels, font_size=6, bbox={"alpha": 0.6, "color": "w", "lw": 0}
        )
        # add node labels
        nx.draw_networkx_labels(G, pos, dict(enumerate(vertices)), font_size=6)
        if show_legend:
            plt.plot([], [], "s", color="orange", label="body")
            plt.plot([], [], "k->", label="joint (child -> parent)")
            if plot_shapes:
                plt.plot([], [], "o", color="skyblue", label="shape")
                plt.plot([], [], "k--", label="shape-body connection")
            plt.legend(loc="upper left", fontsize=6)
        plt.show()

    def collapse_fixed_joints(
        self,
        verbose: bool = False,
        joints_to_keep: Sequence[str | int] | None = None,
    ) -> dict[str, Any]:
        """Removes fixed joints from the model and merges the bodies they connect. This is useful for simplifying the model for faster and more stable simulation.

        Args:
            verbose: If True, log additional information about the collapsed joints.
            joints_to_keep: An optional sequence of joint labels or original joint indices to be excluded from
                the collapse process.

        Note:
            Deformable labels do not change which fixed joints are collapsed. A curve's
            record describes its surviving segment bodies and joints. It is omitted with
            a warning only when no segment bodies remain. Pass the relevant fixed joints
            through ``joints_to_keep`` to preserve the original segment layout.
            Curve-removal warnings are emitted after collapse completes.
        """
        if self._body_variants:
            raise NotImplementedError("collapse_fixed_joints() does not support bodies with variants.")
        joints_to_keep = set(joints_to_keep or ())

        # A FIXED joint outside every articulation whose child also has an articulated joint closes a loop (for
        # example the weld of a link-break loop). The traversal below either merges across it or drops it, which
        # opens the loop, so warn instead of failing silently.
        incoming = {}
        for j in range(self.joint_count):
            incoming.setdefault(self.joint_child[j], []).append(j)
        # A converted MuJoCo weld keeps its equality row, which SolverMuJoCo enforces and SolverSteel rejects once
        # collapsing drops the joint (target kind 1 is a joint).
        target_kind_attr = self.custom_attributes.get("mujoco:equality_constraint_target_kind")
        target_attr = self.custom_attributes.get("mujoco:equality_constraint_target")
        equality_joints = set()
        if target_kind_attr is not None and target_attr is not None and target_attr.values:
            for eq_idx, target in enumerate(target_attr.values):
                kinds = target_kind_attr.values
                if target is not None and kinds and eq_idx < len(kinds) and kinds[eq_idx] is not None:
                    if int(kinds[eq_idx]) == 1:
                        equality_joints.add(int(target))
        loop_welds = [
            j
            for j in range(self.joint_count)
            if self.joint_type[j] == JointType.FIXED
            and self.joint_articulation[j] < 0
            and j not in equality_joints
            and any(k != j and self.joint_articulation[k] >= 0 for k in incoming[self.joint_child[j]])
        ]
        if loop_welds:
            labels = ", ".join(repr(self.joint_label[j]) for j in loop_welds)
            warnings.warn(
                f"collapse_fixed_joints() does not preserve FIXED loop-closing joints ({labels}): it may merge or "
                "drop them, which opens their loops. Build or import link-break models without collapsing fixed "
                "joints (collapse_fixed_joints=False).",
                NewtonWarning,
                stacklevel=_external_warning_stacklevel(),
            )

        original_counts = self._builder_merge_counts(self)
        original_counts.update(once=1, world=max(1, self.world_count))

        body_data = {}
        body_children = {-1: []}
        visited = {}
        merged_body_data = {}
        for i in range(self.body_count):
            body_lbl = self.body_label[i]
            inertia_i = self._coerce_mat33(self.body_inertia[i])
            body_data[i] = {
                "shapes": self.body_shapes[i],
                "q": self.body_q[i],
                "qd": self.body_qd[i],
                "mass": self.body_mass[i],
                "inertia": inertia_i,
                "inv_mass": self.body_inv_mass[i],
                "inv_inertia": self.body_inv_inertia[i],
                "com": axis_to_vec3(self.body_com[i]),
                "lock_inertia": self.body_lock_inertia[i],
                "flags": self.body_flags[i],
                "label": body_lbl,
                "original_id": i,
            }
            visited[i] = False
            body_children[i] = []

        joint_data = {}
        for i in range(self.joint_count):
            joint_lbl = self.joint_label[i]
            parent = self.joint_parent[i]
            child = self.joint_child[i]
            body_children[parent].append(child)

            q_start = self.joint_q_start[i]
            qd_start = self.joint_qd_start[i]
            cts_start = self.joint_cts_start[i]
            if i < self.joint_count - 1:
                q_dim = self.joint_q_start[i + 1] - q_start
                qd_dim = self.joint_qd_start[i + 1] - qd_start
                cts_dim = self.joint_cts_start[i + 1] - cts_start
            else:
                q_dim = len(self.joint_q) - q_start
                qd_dim = len(self.joint_qd) - qd_start
                cts_dim = len(self.joint_cts) - cts_start

            data = {
                "type": self.joint_type[i],
                "q": self.joint_q[q_start : q_start + q_dim],
                "target_q": self.joint_target_q[q_start : q_start + q_dim],
                "rest_q": self.joint_rest_q[q_start : q_start + q_dim],
                "rest_q_authored": self._joint_rest_q_authored[q_start : q_start + q_dim],
                "qd": self.joint_qd[qd_start : qd_start + qd_dim],
                "target_qd": self.joint_target_qd[qd_start : qd_start + qd_dim],
                "cts": self.joint_cts[cts_start : cts_start + cts_dim],
                "armature": self.joint_armature[qd_start : qd_start + qd_dim],
                "q_start": q_start,
                "qd_start": qd_start,
                "cts_start": cts_start,
                "label": joint_lbl,
                "parent_xform": wp.transform_expand(self.joint_X_p[i]),
                "child_xform": wp.transform_expand(self.joint_X_c[i]),
                "enabled": self.joint_enabled[i],
                "collision_filter_parent": self.joint_collision_filter_parent[i],
                "axes": [],
                "axis_dim": self.joint_dof_dim[i],
                "mimic_joint": self.joint_mimic_joint[i],
                "mimic_coeffs": self.joint_mimic_coeffs[i],
                "parent": parent,
                "original_parent": parent,
                "child": child,
                "original_id": i,
            }
            num_lin_axes, num_ang_axes = self.joint_dof_dim[i]
            for j in range(qd_start, qd_start + num_lin_axes + num_ang_axes):
                data["axes"].append(
                    {
                        "axis": self.joint_axis[j],
                        "actuator_mode": self.joint_target_mode[j],
                        "target_ke": self.joint_target_ke[j],
                        "target_kd": self.joint_target_kd[j],
                        "stiffness": self.joint_stiffness[j],
                        "damping": self.joint_damping[j],
                        "limit_ke": self.joint_limit_ke[j],
                        "limit_kd": self.joint_limit_kd[j],
                        "limit_lower": self.joint_limit_lower[j],
                        "limit_upper": self.joint_limit_upper[j],
                        "effort_limit": self.joint_effort_limit[j],
                    }
                )

            joint_data.setdefault((parent, child), []).append(data)

        # sort body children so we traverse the tree in the same order as the bodies are listed
        for children in body_children.values():
            children.sort(key=lambda x: body_data[x]["original_id"])

        # Preserve body frames still required by constraints when collapsing into world.
        bodies_requiring_body_frame = set()
        for body1, body2 in zip(
            self._eq_list("equality_constraint_body1"),
            self._eq_list("equality_constraint_body2"),
            strict=False,
        ):
            if body1 >= 0:
                bodies_requiring_body_frame.add(body1)
            if body2 >= 0:
                bodies_requiring_body_frame.add(body2)

        # A particle-body attachment needs a surviving body to anchor to and to receive the
        # reaction force, so its body must not be merged into the world.
        for body in self.attachment_particle_body_body:
            if body >= 0:
                bodies_requiring_body_frame.add(body)

        retained_joints = []
        retained_bodies = []
        body_remap = {-1: -1}
        body_merged_parent = {}
        body_merged_transform = {}
        velocity_updated_bodies: set[int] = set()

        # Joints already retained as loop-closing edges (by original id), so a joint
        # reachable through several traversal paths is kept exactly once.
        retained_loop_joint_ids = set()

        def retain_loop_joints(joints_for_pair, child, incoming_xform, last_dynamic_body):
            # Loop-closing joints: the child was already visited via another path (or the
            # pair has parallel joints). Retain them without re-processing the child body.
            for loop_joint in joints_for_pair:
                if loop_joint["type"] == JointType.FIXED or loop_joint["original_id"] in retained_loop_joint_ids:
                    continue
                retained_loop_joint_ids.add(loop_joint["original_id"])
                loop_joint["parent_xform"] = incoming_xform * loop_joint["parent_xform"]
                loop_joint["parent"] = last_dynamic_body
                if child in body_merged_parent:
                    # Child was merged into another body -- remap child and adjust child_xform
                    merge_xform = body_merged_transform[child]
                    loop_joint["child_xform"] = merge_xform * loop_joint["child_xform"]
                    loop_joint["child"] = body_merged_parent[child]
                retained_joints.append(loop_joint)

        # depth first search over the joint graph
        def dfs(parent_body: int, child_body: int, incoming_xform: wp.transform, last_dynamic_body: int):
            nonlocal visited
            nonlocal retained_joints
            nonlocal retained_bodies
            nonlocal body_data

            # The first joint of the pair is the tree edge; parallel joints between the
            # same pair (e.g. an attachment with several point sites) close loops. They are
            # retained via retain_loop_joints() after the tree edge is processed, so a fixed
            # tree joint's merge is already recorded when their child endpoint is remapped.
            entry_xform = incoming_xform
            entry_last_dynamic_body = last_dynamic_body
            joint = joint_data[(parent_body, child_body)][0]
            # These constraints still require an actual body frame.
            should_skip_merge = child_body in bodies_requiring_body_frame and last_dynamic_body == -1

            # Don't merge fixed joints listed in joints_to_keep list
            joint_in_keep_list = joint["label"] in joints_to_keep or joint["original_id"] in joints_to_keep

            if should_skip_merge and joint["type"] == JointType.FIXED:
                # Keep a body frame required by a constraint instead of merging it into world.
                if verbose:
                    parent_lbl = self.body_label[parent_body] if parent_body > -1 else "world"
                    child_lbl = self.body_label[child_body]
                    logger.info(
                        "Skipping collapse of fixed joint %s between %s and %s: %s is referenced by a "
                        "constraint and cannot be merged into world",
                        joint["label"],
                        parent_lbl,
                        child_lbl,
                        child_lbl,
                    )

            if joint_in_keep_list and joint["type"] == JointType.FIXED:
                # Skip merging this joint if it is listed in the joints_to_keep list
                parent_lbl = self.body_label[parent_body] if parent_body > -1 else "world"
                child_lbl = self.body_label[child_body]
                if verbose:
                    logger.info(
                        "Skipping collapse of joint %s between %s and %s: %s is listed in joints_to_keep "
                        "and this fixed joint will be preserved",
                        joint["label"],
                        parent_lbl,
                        child_lbl,
                        child_lbl,
                    )
                # Warn if the child_body of skipped joint has zero or negative mass
                if body_data[child_body]["mass"] <= 0:
                    warnings.warn(
                        f"Skipped joint {joint['label']} has a child {child_lbl} with zero or negative mass ({body_data[child_body]['mass']}). "
                        f"This may cause unexpected behavior.",
                        NewtonWarning,
                        stacklevel=3,
                    )

            if joint["type"] == JointType.FIXED and not should_skip_merge and not joint_in_keep_list:
                joint_xform = joint["parent_xform"] * wp.transform_inverse(joint["child_xform"])
                incoming_xform = incoming_xform * joint_xform
                parent_lbl = self.body_label[parent_body] if parent_body > -1 else "world"
                child_lbl = self.body_label[child_body]
                last_dynamic_body_label = self.body_label[last_dynamic_body] if last_dynamic_body > -1 else "world"
                if verbose:
                    logger.info(
                        "Remove fixed joint %s between %s and %s, merging %s into %s",
                        joint["label"],
                        parent_lbl,
                        child_lbl,
                        child_lbl,
                        last_dynamic_body_label,
                    )
                child_id = body_data[child_body]["original_id"]
                relative_xform = incoming_xform
                merged_body_data[self.body_label[child_body]] = {
                    "relative_xform": relative_xform,
                    "parent_body": self.body_label[parent_body],
                }
                body_merged_parent[child_body] = last_dynamic_body
                body_merged_transform[child_body] = incoming_xform
                for shape in self.body_shapes[child_id]:
                    shape_tf = self.shape_transform[shape]
                    self.shape_transform[shape] = incoming_xform * shape_tf
                    if verbose:
                        logger.info(
                            "  Shape %s moved to body %s with transform %s",
                            shape,
                            last_dynamic_body_label,
                            self.shape_transform[shape],
                        )
                    if last_dynamic_body > -1:
                        self.shape_body[shape] = body_data[last_dynamic_body]["id"]
                        body_data[last_dynamic_body]["shapes"].append(shape)
                    else:
                        self.shape_body[shape] = -1
                        self.body_shapes[-1].append(shape)

                if last_dynamic_body > -1:
                    source_m = body_data[last_dynamic_body]["mass"]
                    source_com = body_data[last_dynamic_body]["com"]
                    m = body_data[child_body]["mass"]
                    com = wp.transform_point(incoming_xform, body_data[child_body]["com"])
                    inertia = body_data[child_body]["inertia"]
                    total_mass = m + source_m
                    merged_com = (m * com + source_m * source_com) / total_mass if total_mass > 0.0 else source_com
                    # Both tensors must be expressed about the merged COM.
                    body_data[last_dynamic_body]["inertia"] = transform_inertia(
                        source_m, body_data[last_dynamic_body]["inertia"], source_com - merged_com, wp.quat_identity()
                    ) + transform_inertia(m, inertia, com - merged_com, incoming_xform.q)
                    body_data[last_dynamic_body]["mass"] = total_mass
                    if total_mass > 0.0:
                        qd = body_data[last_dynamic_body]["qd"]
                        angular_velocity = wp.spatial_bottom(qd)
                        # Preserve the velocity field when shifting the COM reference.
                        com_offset = wp.transform_vector(body_data[last_dynamic_body]["q"], merged_com - source_com)
                        linear_velocity = wp.spatial_top(qd) + wp.cross(angular_velocity, com_offset)
                        body_data[last_dynamic_body]["qd"] = wp.spatial_vector(*linear_velocity, *angular_velocity)
                        body_data[last_dynamic_body]["com"] = merged_com
                        velocity_updated_bodies.add(last_dynamic_body)
                    # else: both bodies massless; keep parent COM (avoids 0/0).
                    # indicate to recompute inverse mass, inertia for this body
                    body_data[last_dynamic_body]["inv_mass"] = None
            else:
                joint["parent_xform"] = incoming_xform * joint["parent_xform"]
                joint["parent"] = last_dynamic_body
                last_dynamic_body = child_body
                incoming_xform = wp.transform()
                retained_joints.append(joint)
                retained_loop_joint_ids.add(joint["original_id"])
                new_id = len(retained_bodies)
                body_data[child_body]["id"] = new_id
                retained_bodies.append(child_body)
                for shape in body_data[child_body]["shapes"]:
                    self.shape_body[shape] = new_id

            retain_loop_joints(
                joint_data[(parent_body, child_body)][1:], child_body, entry_xform, entry_last_dynamic_body
            )

            visited[parent_body] = True
            if visited[child_body] or child_body not in body_children:
                return
            visited[child_body] = True
            for child in body_children[child_body]:
                if not visited[child]:
                    dfs(child_body, child, incoming_xform, last_dynamic_body)
                elif (child_body, child) in joint_data:
                    retain_loop_joints(joint_data[(child_body, child)], child, incoming_xform, last_dynamic_body)

        for body in body_children[-1]:
            if not visited[body]:
                dfs(-1, body, wp.transform(), -1)
            else:
                # A world joint to an already-visited body (e.g. an attachment anchor)
                # closes a loop; it must not be dropped.
                retain_loop_joints(joint_data[(-1, body)], body, wp.transform(), -1)

        # Handle disconnected subtrees: bodies not reachable from world.
        # This happens when joints only connect bodies to each other (no joint
        # has parent == -1) and free joints to world were not auto-inserted
        # (e.g. when no PhysicsArticulationRootAPI exists but joints are present).
        children_in_joints = {c for p, cs in body_children.items() if p >= 0 for c in cs}

        for body_id in range(self.body_count):
            if visited[body_id]:
                continue
            if body_id in children_in_joints:
                # Not a root — will be visited when its parent root is processed.
                continue
            # This body is a root of a disconnected subtree (or an isolated body).
            new_id = len(retained_bodies)
            body_data[body_id]["id"] = new_id
            retained_bodies.append(body_id)
            for shape in body_data[body_id]["shapes"]:
                self.shape_body[shape] = new_id
            visited[body_id] = True
            for child in body_children[body_id]:
                if not visited[child]:
                    dfs(body_id, child, wp.transform(), body_id)
                else:
                    # The child was reached earlier through a loop-closing path (e.g. an
                    # attachment anchor); this root's joint to it must not be dropped.
                    retain_loop_joints(joint_data[(body_id, child)], child, wp.transform(), body_id)

        # Reindex retained bodies in their original relative order: DFS discovery order
        # would reorder bodies whenever a loop-closing joint (e.g. an attachment anchor)
        # reaches a body before its chain root, breaking parent < child joint ordering
        # and the contiguity of recorded deformable object ranges.
        retained_bodies.sort()
        for new_id, original_id in enumerate(retained_bodies):
            body_data[original_id]["id"] = new_id
            for shape in body_data[original_id]["shapes"]:
                self.shape_body[shape] = new_id

        for joint in retained_joints:
            if joint["child"] not in velocity_updated_bodies or joint["type"] not in (
                JointType.FREE,
                JointType.DISTANCE,
                JointType.ROD,
            ):
                continue

            child = joint["child"]
            child_qd = body_data[child]["qd"]
            linear_velocity = wp.spatial_top(child_qd)
            angular_velocity = wp.spatial_bottom(child_qd)
            parent = joint["parent"]
            parent_xform = joint["parent_xform"]
            if parent >= 0:
                parent_xform = body_data[parent]["q"] * parent_xform
                parent_qd = body_data[parent]["qd"]
                parent_angular_velocity = wp.spatial_bottom(parent_qd)
                child_com = wp.transform_point(body_data[child]["q"], body_data[child]["com"])
                parent_com = wp.transform_point(body_data[parent]["q"], body_data[parent]["com"])
                linear_velocity -= wp.spatial_top(parent_qd) + wp.cross(parent_angular_velocity, child_com - parent_com)
                angular_velocity -= parent_angular_velocity

            parent_rotation = wp.transform_get_rotation(parent_xform)
            linear_velocity = wp.quat_rotate_inv(parent_rotation, linear_velocity)
            angular_velocity = wp.quat_rotate_inv(parent_rotation, angular_velocity)
            joint["qd"] = [*linear_velocity, *angular_velocity]

        # repopulate the model
        # save original body groups before clearing
        original_body_group = self.body_world[:] if self.body_world else []

        self.body_label.clear()
        self.body_q.clear()
        self.body_qd.clear()
        self.body_mass.clear()
        self.body_inertia.clear()
        self.body_com.clear()
        self.body_lock_inertia.clear()
        self.body_flags.clear()
        self.body_inv_mass.clear()
        self.body_inv_inertia.clear()
        self.body_world.clear()  # Clear body groups
        static_shapes = self.body_shapes[-1]
        self.body_shapes.clear()
        # restore static shapes
        self.body_shapes[-1] = static_shapes
        for i in retained_bodies:
            body = body_data[i]
            new_id = len(self.body_label)
            body_remap[body["original_id"]] = new_id
            self.body_label.append(body["label"])
            self.body_q.append(body["q"])
            self.body_qd.append(body["qd"])
            m = body["mass"]
            inertia = body["inertia"]
            self.body_mass.append(m)
            self.body_inertia.append(inertia)
            self.body_com.append(body["com"])
            self.body_lock_inertia.append(body["lock_inertia"])
            self.body_flags.append(body["flags"])
            if body["inv_mass"] is None:
                # recompute inverse mass and inertia
                if m > 0.0:
                    self.body_inv_mass.append(1.0 / m)
                    self.body_inv_inertia.append(_inverse_inertia(inertia))
                else:
                    self.body_inv_mass.append(0.0)
                    self.body_inv_inertia.append(wp.mat33(0.0))
            else:
                self.body_inv_mass.append(body["inv_mass"])
                self.body_inv_inertia.append(body["inv_inertia"])
            self.body_shapes[new_id] = body["shapes"]
            # Rebuild body group - use original group if it exists
            if original_body_group and body["original_id"] < len(original_body_group):
                self.body_world.append(original_body_group[body["original_id"]])
            else:
                # If no group was assigned, use default -1
                self.body_world.append(-1)

        def remap_body_frame(body: int) -> tuple[int, wp.transform | None]:
            """Return the final body index and the old-to-surviving frame transform.

            The DFS records the full transform across each fixed-joint chain.
            Retained bodies and world (-1) need no geometry transformation.
            """
            if body in body_merged_parent:
                return body_remap[body_merged_parent[body]], body_merged_transform[body]
            return body_remap[body], None

        for spec in self._deformable_visual_meshes:
            if spec["kind"] != DeformableVisualMesh.Kind.BODY:
                continue
            parents = np.asarray(spec["parent"], dtype=np.int32)
            if "_body_worlds" not in spec:
                spec["_body_worlds"] = np.asarray(original_body_group, dtype=np.int32)[parents]
            local = np.array(spec["local_offsets"], dtype=np.float32, copy=True)
            remapped = parents.copy()
            for parent in np.unique(parents):
                selected = parents == parent
                survivor = parent
                if parent in body_merged_parent:
                    # The merge transform maps the removed body's local frame to its survivor.
                    xform = np.asarray(body_merged_transform[parent], dtype=np.float32)
                    local[selected] = quat_rotate_rows(xform[3:], local[selected]) + xform[:3]
                    survivor = body_merged_parent[parent]
                remapped[selected] = body_remap[survivor]
            spec["parent"] = remapped
            spec["local_offsets"] = local

        # sort joints so they appear in the same order as before
        retained_joints.sort(key=lambda x: x["original_id"])

        original_articulation_start = self.articulation_start[:]
        original_articulation_label = self.articulation_label[:]
        original_articulation_world = self.articulation_world[:]
        original_joint_articulation = self.joint_articulation[:] if self.joint_articulation else []

        joint_remap = {}
        articulation_first_joint: dict[int, int] = {}
        articulation_last_joint: dict[int, int] = {}
        for i, joint in enumerate(retained_joints):
            old_joint_idx = joint["original_id"]
            joint_remap[old_joint_idx] = i
            if original_joint_articulation and old_joint_idx < len(original_joint_articulation):
                old_articulation = original_joint_articulation[old_joint_idx]
                if old_articulation >= 0 and old_articulation not in articulation_first_joint:
                    articulation_first_joint[old_articulation] = i
                if old_articulation >= 0:
                    articulation_last_joint[old_articulation] = i

        # Update articulation starts from retained joints' original articulation
        # ownership. This preserves articulation order while dropping empty
        # articulations whose joints were fully collapsed away.
        articulation_remap: dict[int, int] = {}
        new_articulation_start: list[int] = []
        new_articulation_end: list[int] = []
        new_articulation_label: list[str] = []
        new_articulation_world: list[int] = []
        for articulation_idx in range(len(original_articulation_start)):
            if articulation_idx not in articulation_first_joint:
                continue

            articulation_remap[articulation_idx] = len(new_articulation_start)
            new_articulation_start.append(articulation_first_joint[articulation_idx])
            new_articulation_end.append(articulation_last_joint[articulation_idx] + 1)
            if articulation_idx < len(original_articulation_label):
                new_articulation_label.append(original_articulation_label[articulation_idx])
            else:
                new_articulation_label.append(f"articulation_{articulation_idx}")
            if articulation_idx < len(original_articulation_world):
                new_articulation_world.append(original_articulation_world[articulation_idx])
            else:
                new_articulation_world.append(self.current_world)

        self.articulation_start = new_articulation_start
        self.articulation_end = new_articulation_end
        self.articulation_label = new_articulation_label
        self.articulation_world = new_articulation_world

        # Records describe the surviving simulation bodies, not the original segments.
        # Retained bodies and joints preserve their order, so each range stays contiguous.
        curve_records = []
        curve_remap = {}
        removed_curve_labels = []
        for curve_index, (label, world, body_start, body_end, joint_start, joint_end) in enumerate(
            zip(
                self.curve_label,
                self.curve_world,
                self._curve_body_start,
                self._curve_body_end,
                self._curve_joint_start,
                self._curve_joint_end,
                strict=True,
            )
        ):
            old_bodies = list(range(body_start, body_end))
            old_joints = list(range(joint_start, joint_end))
            new_bodies = [body_remap[body] for body in old_bodies if body in body_remap]
            new_joints = [joint_remap[joint] for joint in old_joints if joint in joint_remap]

            if not new_bodies:
                removed_curve_labels.append(label)
                continue

            if new_joints:
                remapped_joint_range = (new_joints[0], new_joints[-1] + 1)
            else:
                # Unwrapped single segments have empty joint ranges. Shift each boundary
                # by the count of earlier retained joints, using their sorted order to
                # avoid a full scan.
                new_boundary = bisect_left(retained_joints, joint_start, key=lambda joint: joint["original_id"])
                remapped_joint_range = (new_boundary, new_boundary)

            curve_remap[curve_index] = len(curve_records)
            curve_records.append((label, world, new_bodies[0], new_bodies[-1] + 1, *remapped_joint_range))

        self.curve_label = [record[0] for record in curve_records]
        self.curve_world = [record[1] for record in curve_records]
        self._curve_body_start = [record[2] for record in curve_records]
        self._curve_body_end = [record[3] for record in curve_records]
        self._curve_joint_start = [record[4] for record in curve_records]
        self._curve_joint_end = [record[5] for record in curve_records]

        def remap_object_reference(value: Any, remap: dict[int, int]) -> Any:
            if isinstance(value, bool):
                return value
            if isinstance(value, list):
                return [remap_object_reference(v, remap) for v in value]
            if isinstance(value, tuple):
                return tuple(remap_object_reference(v, remap) for v in value)
            if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
                transformed = value.copy()
                for index in np.ndindex(value.shape):
                    transformed[index] = remap_object_reference(value[index], remap)
                return transformed
            value_type = type(value)
            if wp.types.type_is_vector(value_type) and wp.types.type_is_int(value_type._wp_scalar_type_):
                return value_type(*(remap_object_reference(v, remap) for v in value))
            # Covers Python int as well as Warp scalar integer types (wp.int32 etc.),
            # whose default `dtype(0)` instances are not Python ints.
            try:
                idx = int(value)
            except (TypeError, ValueError):
                return value
            return remap.get(idx, -1) if idx >= 0 else value

        object_remaps = {
            Model.AttributeFrequency.ARTICULATION: articulation_remap,
            Model.AttributeFrequency.CURVE: curve_remap,
        }
        for custom_attr in self.custom_attributes.values():
            remap = object_remaps.get(Model._normalize_attribute_reference(custom_attr.references))
            if remap is None or self._custom_attribute_defaults_match(
                remap_object_reference(custom_attr.default, remap), custom_attr.default
            ):
                continue
            # Fill old rows before their indices change; leave defaults for future rows alone.
            frequency = custom_attr.frequency
            count = (
                self._custom_frequency_counts.get(frequency, 0)
                if isinstance(frequency, str)
                else original_counts.get(self._builder_frequency_key(frequency), 0)
            )
            custom_attr.values = custom_attr._values_with_defaults(count)

        # Built-in frequency attributes use dict storage by construction
        # (see CustomAttribute._create_empty_values_container).
        for frequency, remap in (
            (Model.AttributeFrequency.BODY, body_remap),
            (Model.AttributeFrequency.JOINT, joint_remap),
            (Model.AttributeFrequency.ARTICULATION, articulation_remap),
            (Model.AttributeFrequency.CURVE, curve_remap),
        ):
            for custom_attr in self.get_custom_attributes_by_frequency([frequency]):
                custom_attr.values = {
                    new_idx: custom_attr.values[old_idx]
                    for old_idx, new_idx in remap.items()
                    if old_idx in custom_attr.values
                }

        for custom_attr in self.custom_attributes.values():
            remap = object_remaps.get(Model._normalize_attribute_reference(custom_attr.references))
            if remap is None or custom_attr.values is None:
                continue
            if isinstance(custom_attr.values, dict):
                custom_attr.values = {
                    entity_idx: remap_object_reference(value, remap) for entity_idx, value in custom_attr.values.items()
                }
            else:
                custom_attr.values = [remap_object_reference(value, remap) for value in custom_attr.values]

        # save original joint worlds and articulations before clearing
        original_ = self.joint_world[:] if self.joint_world else []

        self.joint_label.clear()
        self.joint_type.clear()
        self.joint_parent.clear()
        self.joint_child.clear()
        self.joint_q.clear()
        self.joint_qd.clear()
        self.joint_cts.clear()
        self.joint_q_start.clear()
        self.joint_qd_start.clear()
        self.joint_cts_start.clear()
        self.joint_enabled.clear()
        self.joint_collision_filter_parent.clear()
        self.joint_armature.clear()
        self.joint_X_p.clear()
        self.joint_X_c.clear()
        self.joint_axis.clear()
        self.joint_target_mode.clear()
        self.joint_target_ke.clear()
        self.joint_target_kd.clear()
        self.joint_stiffness.clear()
        self.joint_rest_q.clear()
        self._joint_rest_q_authored.clear()
        self.joint_damping.clear()
        self.joint_limit_lower.clear()
        self.joint_limit_upper.clear()
        self.joint_limit_ke.clear()
        self.joint_effort_limit.clear()
        self.joint_limit_kd.clear()
        self.joint_dof_dim.clear()
        self.joint_target_q.clear()
        self.joint_target_qd.clear()
        self.joint_world.clear()
        self.joint_articulation.clear()
        self.joint_mimic_joint.clear()
        self.joint_mimic_coeffs.clear()
        for joint in retained_joints:
            parent = body_remap[joint["parent"]]
            filter_parent = joint["collision_filter_parent"]
            if parent == -1 and joint["original_parent"] != -1:
                # Bodies merged into the world filter nothing (see below), so neither may later static shapes.
                filter_parent = False
            self.joint_label.append(joint["label"])
            self.joint_type.append(joint["type"])
            self.joint_parent.append(parent)
            self.joint_child.append(body_remap[joint["child"]])
            self.joint_q_start.append(len(self.joint_q))
            self.joint_qd_start.append(len(self.joint_qd))
            self.joint_cts_start.append(len(self.joint_cts))
            self.joint_q.extend(joint["q"])
            self.joint_target_q.extend(joint["target_q"])
            self.joint_rest_q.extend(joint["rest_q"])
            self._joint_rest_q_authored.extend(joint["rest_q_authored"])
            self.joint_qd.extend(joint["qd"])
            self.joint_target_qd.extend(joint["target_qd"])
            self.joint_cts.extend(joint["cts"])
            self.joint_armature.extend(joint["armature"])
            self.joint_enabled.append(joint["enabled"])
            self.joint_collision_filter_parent.append(filter_parent)
            self.joint_X_p.append(joint["parent_xform"])
            self.joint_X_c.append(joint["child_xform"])
            self.joint_dof_dim.append(joint["axis_dim"])
            # Rebuild joint world - use original world if it exists
            if original_ and joint["original_id"] < len(original_):
                self.joint_world.append(original_[joint["original_id"]])
            else:
                # If no world was assigned, use default -1
                self.joint_world.append(-1)
            # Rebuild joint articulation assignment
            if original_joint_articulation and joint["original_id"] < len(original_joint_articulation):
                old_articulation = original_joint_articulation[joint["original_id"]]
                self.joint_articulation.append(articulation_remap.get(old_articulation, -1))
            else:
                self.joint_articulation.append(-1)
            mimic_joint = joint["mimic_joint"]
            self.joint_mimic_joint.append(joint_remap.get(mimic_joint, -1))
            self.joint_mimic_coeffs.append(joint["mimic_coeffs"])
            for axis in joint["axes"]:
                self.joint_axis.append(axis["axis"])
                self.joint_target_mode.append(axis["actuator_mode"])
                self.joint_target_ke.append(axis["target_ke"])
                self.joint_target_kd.append(axis["target_kd"])
                self.joint_stiffness.append(axis["stiffness"])
                self.joint_damping.append(axis["damping"])
                self.joint_limit_lower.append(axis["limit_lower"])
                self.joint_limit_upper.append(axis["limit_upper"])
                self.joint_limit_ke.append(axis["limit_ke"])
                self.joint_limit_kd.append(axis["limit_kd"])
                self.joint_effort_limit.append(axis["effort_limit"])

        # Update DOF and coordinate counts to match the rebuilt arrays
        self.joint_dof_count = len(self.joint_qd)
        self.joint_coord_count = len(self.joint_q)

        # Trim per-DOF arrays that were not cleared/rebuilt above
        for attr_name in ("joint_velocity_limit", "joint_friction"):
            arr = getattr(self, attr_name)
            if len(arr) > self.joint_dof_count:
                setattr(self, attr_name, arr[: self.joint_dof_count])

        # Reset the constraint count based on the retained joints
        self.joint_constraint_count = len(self.joint_cts)

        # Keep tendon contact geometry in the same world frame when its body is merged.
        for guide_idx, old_body in enumerate(self.tendon_guide_body):
            self.tendon_guide_body[guide_idx], merge_xform = remap_body_frame(old_body)
            if merge_xform is None:
                continue

            self.tendon_guide_offset[guide_idx] = wp.transform_point(
                merge_xform, axis_to_vec3(self.tendon_guide_offset[guide_idx])
            )
            self.tendon_guide_axis[guide_idx] = wp.transform_vector(
                merge_xform, axis_to_vec3(self.tendon_guide_axis[guide_idx])
            )

        # Remap equality constraint body/joint indices and transform anchors for merged bodies.
        # Import locally to avoid a cycle while the public simulation package initializes.
        from ..solvers.mujoco.enums import EqType  # noqa: PLC0415

        # Each ``*_values`` is the ``list`` backing the string-frequency CustomAttribute. These
        # lists are sparse: ``add_custom_values`` only populates the fields that were supplied,
        # so an omitted optional field can be ``None``, shorter than the row count, or absent
        # entirely. Reads go through ``_at`` (default fallback), and writes pad the list to the
        # row index before assignment.
        body1_attr = self._eq_attr("equality_constraint_body1")
        body2_attr = self._eq_attr("equality_constraint_body2")
        type_attr = self._eq_attr("equality_constraint_type")
        anchor_attr = self._eq_attr("equality_constraint_anchor")
        relpose_attr = self._eq_attr("equality_constraint_relpose")
        joint1_attr = self._eq_attr("equality_constraint_joint1")
        joint2_attr = self._eq_attr("equality_constraint_joint2")
        enabled_attr = self._eq_attr("equality_constraint_enabled")
        body1_values = body1_attr.values or []
        body2_values = body2_attr.values or []
        type_values = type_attr.values or []
        if anchor_attr.values is None:
            anchor_attr.values = []
        anchor_values = anchor_attr.values
        if relpose_attr.values is None:
            relpose_attr.values = []
        relpose_values = relpose_attr.values
        joint1_values = joint1_attr.values or []
        joint2_values = joint2_attr.values or []
        if enabled_attr.values is None:
            enabled_attr.values = []
        enabled_values = enabled_attr.values

        def _at(values: list, idx: int, default: Any) -> Any:
            if idx >= len(values):
                return default
            return default if values[idx] is None else values[idx]

        # Body/joint index remapping for body1/body2/joint1/joint2 is handled generically below
        # via the ``references`` field. Here we only apply the MuJoCo-specific fixups that depend
        # on the original indices: anchor/relpose frame transforms when a referenced body was
        # merged into its parent, and disabling rows whose joint reference was removed.
        for i in range(self._equality_constraint_count):
            old_body1 = _at(body1_values, i, body1_attr.default)
            old_body2 = _at(body2_values, i, body2_attr.default)
            constraint_type = _at(type_values, i, type_attr.default)

            # Transform anchor/relpose from merged body's frame to parent body's frame
            if old_body1 in body_merged_parent:
                _, merge_xform = remap_body_frame(old_body1)
                if constraint_type == EqType.CONNECT:
                    anchor = axis_to_vec3(_at(anchor_values, i, anchor_attr.default))
                    while len(anchor_values) <= i:
                        anchor_values.append(None)
                    anchor_values[i] = wp.transform_point(merge_xform, anchor)
                if constraint_type == EqType.WELD:
                    relpose = _at(relpose_values, i, relpose_attr.default)
                    while len(relpose_values) <= i:
                        relpose_values.append(None)
                    relpose_values[i] = merge_xform * relpose

            if old_body2 in body_merged_parent and constraint_type == EqType.WELD:
                _, merge_xform = remap_body_frame(old_body2)
                anchor = axis_to_vec3(_at(anchor_values, i, anchor_attr.default))
                relpose = _at(relpose_values, i, relpose_attr.default)
                while len(anchor_values) <= i:
                    anchor_values.append(None)
                while len(relpose_values) <= i:
                    relpose_values.append(None)
                anchor_values[i] = wp.transform_point(merge_xform, anchor)
                # relpose.p is the anchor's held position in body1's frame, which body2's merge leaves in
                # place; only body2's orientation relative to body1 picks up the merge.
                relpose_values[i] = wp.transform(
                    wp.transform_get_translation(relpose),
                    wp.transform_get_rotation(relpose) * wp.quat_inverse(wp.transform_get_rotation(merge_xform)),
                )

            old_joint1 = _at(joint1_values, i, joint1_attr.default)
            old_joint2 = _at(joint2_values, i, joint2_attr.default)

            if old_joint1 != -1 and old_joint1 not in joint_remap:
                if verbose:
                    logger.warning("Equality constraint references removed joint %s, disabling constraint", old_joint1)
                while len(enabled_values) <= i:
                    enabled_values.append(None)
                enabled_values[i] = False

            if old_joint2 != -1 and old_joint2 not in joint_remap:
                if verbose:
                    logger.warning("Equality constraint references removed joint %s, disabling constraint", old_joint2)
                while len(enabled_values) <= i:
                    enabled_values.append(None)
                enabled_values[i] = False

        target_kind_attr = self.custom_attributes.get("mujoco:equality_constraint_target_kind")
        target_attr = self.custom_attributes.get("mujoco:equality_constraint_target")
        if target_kind_attr is not None and target_attr is not None and target_attr.values:
            for eq_idx in range(len(target_attr.values)):
                target = target_attr.values[eq_idx]
                if target is None:
                    continue
                target_kind_value = (
                    target_kind_attr.values[eq_idx]
                    if target_kind_attr.values and eq_idx < len(target_kind_attr.values)
                    else None
                )
                try:
                    target_kind = int(target_kind_value) if target_kind_value is not None else 0
                    old_target = int(target)
                except (TypeError, ValueError):
                    continue
                if old_target < 0:
                    continue
                if target_kind == 1:
                    if old_target in joint_remap:
                        target_attr.values[eq_idx] = joint_remap[old_target]
                    else:
                        target_attr.values[eq_idx] = -1
                        target_kind_attr.values[eq_idx] = 0

        # Remap particle-body attachments onto the reindexed bodies. When the anchored body was
        # merged into its parent, the local anchor must be re-expressed in the surviving parent's
        # frame so the attachment keeps its world-space position.
        for i in range(len(self.attachment_particle_body_body)):
            old_body = self.attachment_particle_body_body[i]
            self.attachment_particle_body_body[i], merge_xform = remap_body_frame(old_body)
            if merge_xform is not None:
                self.attachment_particle_body_body_point[i] = wp.transform_point(
                    merge_xform, self.attachment_particle_body_body_point[i]
                )

        # Remap cameras like shapes: a camera on a merged body moves to the surviving parent (or the
        # world) with its mount re-expressed in that frame.
        for camera, old_body in enumerate(self.camera_body):
            if old_body in body_merged_parent:
                self.camera_transform[camera] = body_merged_transform[old_body] * self.camera_transform[camera]
                self.camera_body[camera] = body_remap[body_merged_parent[old_body]]
            else:
                self.camera_body[camera] = body_remap[old_body]
        # Remap lights like shapes: a light on a merged body moves to the surviving parent (or the
        # world) with its mount re-expressed in that frame.
        for light, old_body in enumerate(self.light_body):
            self.light_body[light], merge_xform = remap_body_frame(old_body)
            if merge_xform is not None:
                self.light_transform[light] = merge_xform * self.light_transform[light]

        # Generic entity-reference remap for any custom attribute that points at bodies or joints
        # (e.g. ``mujoco:equality_constraint_body1/joint1`` and MuJoCo tendon joint references).
        # Body references follow merges: a reference to a body that was merged into its parent
        # resolves to the surviving parent. Joint references to removed joints collapse to -1.
        # Domain-specific fixups that need the original indices run above, before this rewrite.
        def _remap_body_reference(value: Any) -> Any:
            if value is None:
                return value
            try:
                idx = int(value)
            except (TypeError, ValueError):
                return value
            if idx in body_remap or idx in body_merged_parent:
                new_body, _ = remap_body_frame(idx)
                return new_body
            return value

        def _remap_joint_reference(value: Any) -> Any:
            if value is None:
                return value
            try:
                idx = int(value)
            except (TypeError, ValueError):
                return value
            if idx == -1:
                return value
            return joint_remap.get(idx, -1)

        for custom_attr in self.custom_attributes.values():
            reference = Model._normalize_attribute_reference(custom_attr.references)
            if reference == Model.AttributeFrequency.BODY:
                remap_reference = _remap_body_reference
            elif reference == Model.AttributeFrequency.JOINT:
                remap_reference = _remap_joint_reference
            else:
                continue
            if custom_attr.values is None:
                continue
            if isinstance(custom_attr.values, dict):
                custom_attr.values = {key: remap_reference(value) for key, value in custom_attr.values.items()}
            else:
                custom_attr.values = [remap_reference(value) for value in custom_attr.values]

        # Rebuild parent/child lookups
        self.joint_parents.clear()
        self.joint_children.clear()
        for i, (p, c) in enumerate(zip(self.joint_parent, self.joint_child, strict=True)):
            if c not in self.joint_parents:
                self.joint_parents[c] = [(p, i)]
            else:
                self.joint_parents[c].append((p, i))

            if p not in self.joint_children:
                self.joint_children[p] = [(c, i)]
            else:
                self.joint_children[p].append((c, i))

        # Merging moves shapes onto a surviving body and re-parents the joints below the removed
        # bodies, so the direct pairs that add_joint() and add_shape() added no longer cover every
        # pair of bodies a filtering joint now connects. Complete them for the joints touching a
        # body that absorbed others; bodies merged into the world filter nothing, as in MuJoCo.
        merge_targets = {body_remap[target] for target in body_merged_parent.values() if target >= 0}
        if merge_targets:
            filter_pairs = set(self._shape_collision_filter_pairs)
            for joint, (parent, child) in enumerate(zip(self.joint_parent, self.joint_child, strict=True)):
                if parent < 0 or not self.joint_collision_filter_parent[joint]:
                    continue
                if parent not in merge_targets and child not in merge_targets:
                    continue
                for parent_shape in self.body_shapes[parent]:
                    if not self._shape_filters_parent(parent_shape):
                        continue
                    for child_shape in self.body_shapes[child]:
                        if not self._shape_filters_parent(child_shape):
                            continue
                        pair = (min(parent_shape, child_shape), max(parent_shape, child_shape))
                        if pair not in filter_pairs:
                            filter_pairs.add(pair)
                            self.add_shape_collision_filter_pair(*pair)

        # Warning filters may raise, so finish rebuilding all references before emitting these.
        for label in removed_curve_labels:
            warnings.warn(
                f"Deformable curve '{label}' is unavailable after collapse_fixed_joints because all "
                "of its segment bodies were removed; pass the relevant fixed joint through "
                "joints_to_keep to preserve the complete deformable object.",
                NewtonWarning,
                stacklevel=2,
            )

        return {
            "body_remap": body_remap,
            "joint_remap": joint_remap,
            "articulation_remap": articulation_remap,
            "body_merged_parent": body_merged_parent,
            "body_merged_transform": body_merged_transform,
            # TODO clean up this data
            "merged_body_data": merged_body_data,
        }

    # muscles
    def add_muscle(
        self, bodies: list[int], positions: list[Vec3], f0: float, lm: float, lt: float, lmax: float, pen: float
    ) -> int:
        """Adds a legacy muscle-tendon activation unit.

        .. deprecated:: 1.9
            Legacy muscles will be removed in a future release. Only
            :class:`~newton.solvers.SolverSemiImplicit` evaluates them, and it
            ignores the muscle parameters, applying a force of magnitude
            ``Control.muscle_activations`` along each waypoint segment. Use
            :class:`~newton.solvers.SolverMuJoCo` muscle actuators instead,
            either imported from MJCF ``<muscle>`` actuators or built in code:
            route a spatial tendon through sites on the waypoint bodies with
            :func:`newton.solvers.mujoco.add_tendon_spatial`, then actuate it
            with :func:`newton.solvers.mujoco.add_actuator_general` using
            :meth:`ActuatorTarget.tendon() <newton.solvers.mujoco.ActuatorTarget.tendon>`
            and ``dyntype``, ``gaintype`` and ``biastype`` set to ``"muscle"``.
            Pass explicit muscle parameters, since MuJoCo rejects the generic
            defaults of :func:`~newton.solvers.mujoco.add_actuator_general` for
            muscles. MuJoCo's ``<muscle>`` defaults are
            ``dynprm=(0.01, 0.04)`` and
            ``gainprm = biasprm = (0.75, 1.05, -1.0, 200.0, 0.5, 1.6, 1.5, 1.3, 1.2)``,
            which hold range, force, scale, lmin, lmax, vmax, fpmax and fvmax.
            A negative force derives the peak force from ``scale``.

        Args:
            bodies: A list of body indices for each waypoint
            positions: A list of positions of each waypoint in the body's local frame
            f0: Force scaling
            lm: Muscle length
            lt: Tendon length
            lmax: Maximally efficient muscle length
            pen: Penalty factor

        Returns:
            The index of the muscle in the model

        """
        warnings.warn(_ADD_MUSCLE_DEPRECATION_MSG, NewtonDeprecationWarning, stacklevel=2)

        n = len(bodies)

        self.muscle_start.append(len(self.muscle_bodies))
        self.muscle_params.append((f0, lm, lt, lmax, pen))
        self.muscle_activations.append(0.0)

        for i in range(n):
            self.muscle_bodies.append(bodies[i])
            self.muscle_points.append(positions[i])

        # return the index of the muscle
        return len(self.muscle_start) - 1

    # region shapes

    def add_shape(
        self,
        *,
        body: int,
        type: int,
        xform: Transform | None = None,
        cfg: ShapeConfig | None = None,
        scale: Vec3 | None = None,
        src: Mesh | Gaussian | Heightfield | Any | None = None,
        is_static: bool = False,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a generic collision shape to the model.

        This is the base method for adding shapes; prefer using specific helpers like :meth:`add_shape_sphere` where possible.

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body (e.g., static world geometry).
            type: The geometry type of the shape (e.g., `GeoType.BOX`, `GeoType.SPHERE`).
            xform: The transform of the shape in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            cfg: The configuration for the shape's physical and collision properties. If `None`, :attr:`default_shape_cfg` is used. Defaults to `None`.
            scale: The scale of the geometry. The interpretation depends on the shape type. Defaults to `(1.0, 1.0, 1.0)` if `None`.
                Negative components are accepted and silently absorbed via ``abs()`` for symmetric primitives
                (sphere, box, capsule, cylinder, ellipsoid, plane, gaussian) since these shapes are point-symmetric.
                Mesh-class shapes (``MESH``, ``CONVEX_MESH``, SDF, hydroelastic) preserve the sign and treat
                ``det(scale) < 0`` as a mirror; the same :class:`Mesh` instance can be shared across shapes with
                different signed scales. Cone and heightfield shapes raise :class:`ValueError` on negative components.
            src: The source geometry data, e.g., a :class:`Mesh` object for `GeoType.MESH`. Defaults to `None`.
            is_static: If `True`, the shape will have zero mass, and its density property in `cfg` will be effectively ignored for mass calculation. Typically used for fixed, non-movable collision geometry. Defaults to `False`.
            color: Optional display RGB color with values in [0, 1]. If `None`, mesh-backed shapes fall back to :attr:`~newton.Mesh.color`; otherwise the per-shape palette sequence is used.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity. Mesh-backed shapes fall back to :attr:`~newton.Mesh.opacity`.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated (e.g., "shape_N"). Defaults to `None`.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            The index of the newly added shape.
        """
        if xform is None:
            xform = wp.transform()
        else:
            xform = wp.transform(*xform)
        if cfg is None:
            cfg = self.default_shape_cfg
        cfg.validate(shape_type=type)
        # Both raw meshes and convex-mesh approximations share the mesh-backed
        # SDF code path; cfg.sdf_* fields belong on Mesh.build_sdf, not the
        # ShapeConfig, so reject them for both shape types up front instead of
        # producing empty texture data later in finalize().
        if type in (GeoType.MESH, GeoType.CONVEX_MESH):
            if (
                cfg.sdf_max_resolution is not None
                or cfg.sdf_target_voxel_size is not None
                or cfg.sdf_narrow_band_range != (-0.1, 0.1)
                or cfg.sdf_texture_format != "uint16"
                or cfg.sdf_padding is not None
            ):
                raise ValueError(
                    "Mesh-backed shapes do not use cfg.sdf_* for SDF generation. "
                    "Build and attach an SDF on the mesh via mesh.build_sdf()."
                )
            if cfg.is_hydroelastic and (src is None or getattr(src, "sdf", None) is None):
                raise ValueError(
                    "Hydroelastic mesh-backed shapes require mesh.sdf. "
                    "Call mesh.build_sdf() before adding a mesh-backed hydroelastic shape."
                )
        if scale is None:
            scale = (1.0, 1.0, 1.0)

        # TODO: Remove this compatibility path with the deprecated attribute.
        site_size_is_display = False
        if cfg.is_site and custom_attributes and "mujoco:site_size_is_display" in custom_attributes:
            warnings.warn(
                "The 'mujoco:site_size_is_display' attribute is deprecated; remove it, "
                "and set scale[2] of a cylinder site to 0.0 directly where it was True.",
                NewtonDeprecationWarning,
                stacklevel=_external_warning_stacklevel(),
            )
            site_size_is_display = bool(custom_attributes["mujoco:site_size_is_display"])

        # Normalize / validate negative scale components by shape type. Symmetric
        # primitives (sphere, box, capsule, cylinder, ellipsoid, plane, gaussian)
        # are point-symmetric and produce identical geometry under sign flip of any
        # scale component, so we silently absorb the sign. Cones are rotationally
        # symmetric around their height axis (+Z, with apex at +half_height), so
        # the radial sign on scale[0] is silently absorbed (scale[2] is unused);
        # a negative half-height (scale[1]) would swap the apex and base and is
        # rejected. Heightfields are not yet supported with mirroring (row/col
        # ordering semantics). Mesh-class shapes carry signed scale natively
        # through the collision pipeline.
        if type in (
            GeoType.SPHERE,
            GeoType.BOX,
            GeoType.CAPSULE,
            GeoType.CYLINDER,
            GeoType.ELLIPSOID,
            GeoType.PLANE,
            GeoType.GAUSSIAN,
        ):
            scale = (abs(float(scale[0])), abs(float(scale[1])), abs(float(scale[2])))
            if type == GeoType.CYLINDER and site_size_is_display:
                scale = (scale[0], scale[1], 0.0)
            if type == GeoType.CYLINDER and scale[2] != 0.0 and scale[2] < scale[1]:
                raise ValueError(f"Cylinder barrel radius must be zero or at least the half-height; got scale={scale}.")
        elif type == GeoType.CONE:
            if float(scale[1]) < 0.0:
                raise ValueError(
                    f"Cone shape requires non-negative height scale (scale[1]); got {tuple(float(s) for s in scale)}. "
                    "A negative height would swap the apex and base."
                )
            scale = (abs(float(scale[0])), float(scale[1]), abs(float(scale[2])))
        elif type == GeoType.HFIELD:
            if any(float(s) < 0.0 for s in scale):
                raise ValueError(
                    f"Heightfield shape requires non-negative scale; got {tuple(float(s) for s in scale)}. "
                    "Mirroring of heightfields is not yet supported."
                )

        if cfg.is_site:
            cfg._validate_site(label or f"shape_{self.shape_count}")

        if cfg.material_id is not None:
            self._validate_material_id(cfg.material_id)

        resolved_opacity = opacity
        if resolved_opacity is None and src is not None:
            resolved_opacity = getattr(src, "opacity", None)
        if resolved_opacity is None:
            resolved_opacity = 1.0
        resolved_opacity = _validate_opacity(resolved_opacity, "Shape opacity")

        # Compute mass properties before mutating the builder so that an invalid shell
        # thickness raises without leaving a partially added shape behind.
        shape_mass_props = None
        if not is_static and cfg.density > 0.0 and body >= 0 and not self.body_lock_inertia[body]:
            shape_mass_props = compute_inertia_shape(type, scale, src, cfg.density, cfg.is_solid, cfg.margin)

        self.shape_body.append(body)
        shape = self.shape_count
        self.body_shapes[body].append(shape)
        self.shape_label.append(label or f"shape_{shape}")
        self.shape_transform.append(xform)
        # Get flags and clear HYDROELASTIC for unsupported shape types (PLANE, HFIELD)
        shape_flags = cfg.flags
        if (shape_flags & ShapeFlags.HYDROELASTIC) and (type == GeoType.PLANE or type == GeoType.HFIELD):
            shape_flags &= (
                ~ShapeFlags.HYDROELASTIC
            )  # Falling back to mesh/primitive collisions for plane and hfield shapes

        resolved_color = ModelBuilder._coerce_shape_color(color)
        if resolved_color is None and src is not None:
            resolved_color = ModelBuilder._coerce_shape_color(getattr(src, "color", None))
        if resolved_color is None:
            resolved_color = ModelBuilder._shape_palette_color(shape)

        self.shape_flags.append(shape_flags)
        self.shape_type.append(type)
        self.shape_scale.append((float(scale[0]), float(scale[1]), float(scale[2])))
        self.shape_source.append(src)
        self.shape_color.append(resolved_color)
        self.shape_opacity.append(resolved_opacity)
        self.shape_margin.append(cfg.margin)
        self.shape_is_solid.append(cfg.is_solid)
        self.shape_material_ke.append(cfg.ke)
        self.shape_material_kd.append(cfg.kd)
        self.shape_material_kf.append(cfg.kf)
        self.shape_material_ka.append(cfg.ka)
        if cfg.material_id is not None or self._shape_material_id is not None:
            self._append_shape_material_id(shape, int(cfg.material_id) if cfg.material_id is not None else -1)
        self.shape_material_mu.append(cfg.mu)
        self.shape_material_mu_static.append(cfg.mu_static)
        self.shape_material_restitution.append(cfg.restitution)
        self.shape_material_mu_torsional.append(cfg.mu_torsional)
        self.shape_material_mu_rolling.append(cfg.mu_rolling)
        self.shape_material_friction_mode.append(int(cfg.friction_mode))
        self.shape_material_kh.append(cfg.kh)
        self.shape_gap.append(cfg.gap if cfg.gap is not None else self.rigid_gap)
        self.shape_collision_group.append(cfg.collision_group)
        self.shape_collision_radius.append(compute_shape_radius(type, scale, src))
        self.shape_world.append(self.current_world)
        self.shape_sdf_narrow_band_range.append(cfg.sdf_narrow_band_range)
        self.shape_sdf_target_voxel_size.append(cfg.sdf_target_voxel_size)
        self.shape_sdf_max_resolution.append(cfg.sdf_max_resolution)
        self.shape_force_sdf.append(cfg.force_sdf)
        self.shape_sdf_texture_format.append(cfg.sdf_texture_format)
        self.shape_sdf_padding.append(cfg.sdf_padding)
        self.shape_collision_filter_parent.append(cfg.collision_filter_parent)

        if cfg.has_shape_collision and cfg.collision_filter_parent:
            self._add_joint_collision_filter_pairs(shape, body)

        if shape_mass_props is not None:
            m, c, inertia = shape_mass_props
            com_body = wp.transform_point(xform, c)
            self._update_body_mass(body, m, inertia, com_body, xform.q)

        # Process custom attributes
        if custom_attributes:
            self._process_custom_attributes(
                entity_index=shape,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.SHAPE,
            )

        return shape

    def _add_joint_collision_filter_pairs(self, shape: int, body: int) -> None:
        """Filter a shape against the shapes of bodies joined to ``body`` by filtering joints.

        Shapes that do not collide or opted out of parent filtering (see
        :meth:`_shape_filters_parent`) are skipped on both sides.
        """
        if not self._shape_filters_parent(shape):
            return
        for parent_body, joint_idx in self.joint_parents.get(body, ()):
            if not self.joint_collision_filter_parent[joint_idx]:
                continue
            world = self.shape_world[shape] if parent_body == -1 else -1
            for parent_shape in self.body_shapes[parent_body]:
                if not self._shape_filters_parent(parent_shape, world):
                    continue
                self.add_shape_collision_filter_pair(parent_shape, shape)
        for child_body, joint_idx in self.joint_children.get(body, ()):
            if not self.joint_collision_filter_parent[joint_idx]:
                continue
            world = self.shape_world[shape] if body == -1 else -1
            for child_shape in self.body_shapes[child_body]:
                if not self._shape_filters_parent(child_shape, world):
                    continue
                self.add_shape_collision_filter_pair(shape, child_shape)

    def add_shape_plane(
        self,
        plane: Vec4 | None = (0.0, 0.0, 1.0, 0.0),
        *,
        xform: Transform | None = None,
        width: float = 10.0,
        length: float = 10.0,
        body: int = -1,
        cfg: ShapeConfig | None = None,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """
        Adds a plane collision shape to the model.

        If `xform` is provided, it directly defines the plane's position and orientation. The plane's collision normal
        is assumed to be along the local Z-axis of this `xform`.
        If `xform` is `None`, it will be derived from the `plane` equation `a*x + b*y + c*z + d = 0`.
        Plane shapes added via this method are always static (massless).

        Args:
            plane: The plane equation `(a, b, c, d)`. If `xform` is `None`, this defines the plane.
                The normal is `(a,b,c)`. If `(a,b,c)` is unit-length, `d` is the negative signed offset from the
                origin along that normal, so `(0.0, 0.0, 1.0, -h)` defines the plane `z = h`. Defaults to
                `(0.0, 0.0, 1.0, 0.0)` (an XY ground plane at Z=0) if `xform` is also `None`.
            xform: The transform of the plane in the world or parent body's frame. If `None`, transform is derived from `plane`. Defaults to `None`.
            width: The visual/collision extent of the plane along its local X-axis. If `0.0`, considered infinite for collision. Defaults to `10.0`.
            length: The visual/collision extent of the plane along its local Y-axis. If `0.0`, considered infinite for collision. Defaults to `10.0`.
            body: The index of the parent body this shape belongs to. Use -1 for world-static planes. Defaults to `-1`.
            cfg: The configuration for the shape's physical and collision properties. If `None`, :attr:`default_shape_cfg` is used. Defaults to `None`.
            color: Optional display RGB color with values in [0, 1]. If `None`, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute values for SHAPE frequency attributes.

        Returns:
            The index of the newly added shape.
        """
        if xform is None:
            assert plane is not None, "Either xform or plane must be provided"
            # compute position and rotation from plane equation
            # For plane equation ax + by + cz + d = 0, the closest point to the origin is
            # -(d/||n||) * (n/||n||), so the signed offset along the normalized normal is -d/||n||.
            normal = np.array(plane[:3])
            norm = np.linalg.norm(normal)
            normal = normal / norm
            d_normalized = plane[3] / norm
            pos = -d_normalized * normal
            # compute rotation from local +Z axis to plane normal; eps=0 special-cases only an exactly
            # anti-parallel (-Z) normal, for which wp.quat_between_vectors returns the identity
            rot = quat_between_vectors_robust(wp.vec3(0.0, 0.0, 1.0), wp.vec3(*normal), 0.0)
            xform = wp.transform(pos, rot)
        if cfg is None:
            cfg = self.default_shape_cfg
        scale = wp.vec3(width, length, 0.0)
        return self.add_shape(
            body=body,
            type=GeoType.PLANE,
            xform=xform,
            cfg=cfg,
            scale=scale,
            is_static=True,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_ground_plane(
        self,
        *,
        height: float = 0.0,
        cfg: ShapeConfig | None = None,
        color: Vec3 | None = _DEFAULT_GROUND_PLANE_COLOR,
        opacity: float | None = None,
        label: str | None = None,
    ) -> int:
        """Adds a ground plane collision shape to the model.

        Args:
            height: The vertical offset of the ground plane along the up-vector axis. Positive values raise the plane, negative values lower it. Defaults to `0.0`.
            cfg: The configuration for the shape's physical and collision properties. If `None`, :attr:`default_shape_cfg` is used. Defaults to `None`.
            color: Optional display RGB color with values in [0, 1]. Defaults to the ground plane color ``(0.125, 0.125, 0.15)``. Pass ``None`` to use the per-shape palette color instead.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.

        Returns:
            The index of the newly added shape.
        """
        return self.add_shape_plane(
            plane=(*self.up_vector, -height),
            width=0.0,
            length=0.0,
            cfg=cfg,
            label=label or "ground_plane",
            color=color,
            opacity=opacity,
        )

    def add_shape_sphere(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        radius: float = 1.0,
        cfg: ShapeConfig | None = None,
        as_site: bool = False,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a sphere collision shape or site to a body.

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body.
            xform: The transform of the sphere in the parent body's local frame. The sphere is centered at this transform's position. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            radius: The radius of the sphere. Defaults to `1.0`.
            cfg: The configuration for the shape's properties. If `None`, uses :attr:`default_shape_cfg` (or :attr:`default_site_cfg` when `as_site=True`). If `as_site=True` and `cfg` is provided, a copy is made and site invariants are enforced via `mark_as_site()`. Defaults to `None`.
            as_site: If `True`, creates a site (non-colliding reference point) instead of a collision shape. Defaults to `False`.
            color: Optional display RGB color with values in [0, 1]. If `None`, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            The index of the newly added shape or site.
        """
        if cfg is None:
            cfg = self.default_site_cfg if as_site else self.default_shape_cfg
        elif as_site:
            cfg = cfg.copy()
            cfg.mark_as_site()

        scale: Vec3 = wp.vec3(radius, 0.0, 0.0)
        return self.add_shape(
            body=body,
            type=GeoType.SPHERE,
            xform=xform,
            cfg=cfg,
            scale=scale,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_shape_ellipsoid(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        rx: float = 1.0,
        ry: float = 0.75,
        rz: float = 0.5,
        cfg: ShapeConfig | None = None,
        as_site: bool = False,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds an ellipsoid collision shape or site to a body.

        The ellipsoid is centered at its local origin as defined by `xform`, with semi-axes
        `rx`, `ry`, `rz` along the local X, Y, Z axes respectively.

        Note:
            Ellipsoid collision is handled by the GJK/MPR collision pipeline,
            which provides accurate collision detection for all convex shape pairs.

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body.
            xform: The transform of the ellipsoid in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            rx: The semi-axis of the ellipsoid along its local X-axis [m]. Defaults to `1.0`.
            ry: The semi-axis of the ellipsoid along its local Y-axis [m]. Defaults to `0.75`.
            rz: The semi-axis of the ellipsoid along its local Z-axis [m]. Defaults to `0.5`.
            cfg: The configuration for the shape's properties. If `None`, uses :attr:`default_shape_cfg` (or :attr:`default_site_cfg` when `as_site=True`). If `as_site=True` and `cfg` is provided, a copy is made and site invariants are enforced via `mark_as_site()`. Defaults to `None`.
            as_site: If `True`, creates a site (non-colliding reference point) instead of a collision shape. Defaults to `False`.
            color: Optional display RGB color with values in [0, 1]. If ``None``, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            The index of the newly added shape or site.

        Example:
            Create an ellipsoid with different semi-axes:

            .. doctest::

                builder = newton.ModelBuilder()
                body = builder.add_body()

                # Add an ellipsoid with semi-axes 1.0, 0.5, 0.25
                builder.add_shape_ellipsoid(
                    body=body,
                    rx=1.0,  # X semi-axis
                    ry=0.5,  # Y semi-axis
                    rz=0.25,  # Z semi-axis
                )

                # A sphere is a special case where rx = ry = rz
                builder.add_shape_ellipsoid(body=body, rx=0.5, ry=0.5, rz=0.5)
        """
        if cfg is None:
            cfg = self.default_site_cfg if as_site else self.default_shape_cfg
        elif as_site:
            cfg = cfg.copy()
            cfg.mark_as_site()

        scale = wp.vec3(rx, ry, rz)
        return self.add_shape(
            body=body,
            type=GeoType.ELLIPSOID,
            xform=xform,
            cfg=cfg,
            scale=scale,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_shape_box(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        hx: float = 0.5,
        hy: float = 0.5,
        hz: float = 0.5,
        cfg: ShapeConfig | None = None,
        as_site: bool = False,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a box collision shape or site to a body.

        The box is centered at its local origin as defined by `xform`.

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body.
            xform: The transform of the box in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            hx: The half-extent of the box along its local X-axis. Defaults to `0.5`.
            hy: The half-extent of the box along its local Y-axis. Defaults to `0.5`.
            hz: The half-extent of the box along its local Z-axis. Defaults to `0.5`.
            cfg: The configuration for the shape's properties. If `None`, uses :attr:`default_shape_cfg` (or :attr:`default_site_cfg` when `as_site=True`). If `as_site=True` and `cfg` is provided, a copy is made and site invariants are enforced via `mark_as_site()`. Defaults to `None`.
            as_site: If `True`, creates a site (non-colliding reference point) instead of a collision shape. Defaults to `False`.
            color: Optional display RGB color with values in [0, 1]. If ``None``, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            The index of the newly added shape or site.
        """
        if cfg is None:
            cfg = self.default_site_cfg if as_site else self.default_shape_cfg
        elif as_site:
            cfg = cfg.copy()
            cfg.mark_as_site()

        scale = wp.vec3(hx, hy, hz)
        return self.add_shape(
            body=body,
            type=GeoType.BOX,
            xform=xform,
            cfg=cfg,
            scale=scale,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_shape_capsule(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        radius: float = 1.0,
        half_height: float = 0.5,
        cfg: ShapeConfig | None = None,
        as_site: bool = False,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a capsule collision shape or site to a body.

        The capsule is centered at its local origin as defined by `xform`. Its length extends along the Z-axis.

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body.
            xform: The transform of the capsule in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            radius: The radius of the capsule's hemispherical ends and its cylindrical segment. Defaults to `1.0`.
            half_height: The half-length of the capsule's central cylindrical segment (excluding the hemispherical ends). Defaults to `0.5`.
            cfg: The configuration for the shape's properties. If `None`, uses :attr:`default_shape_cfg` (or :attr:`default_site_cfg` when `as_site=True`). If `as_site=True` and `cfg` is provided, a copy is made and site invariants are enforced via `mark_as_site()`. Defaults to `None`.
            as_site: If `True`, creates a site (non-colliding reference point) instead of a collision shape. Defaults to `False`.
            color: Optional display RGB color with values in [0, 1]. If ``None``, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            The index of the newly added shape or site.
        """
        if cfg is None:
            cfg = self.default_site_cfg if as_site else self.default_shape_cfg
        elif as_site:
            cfg = cfg.copy()
            cfg.mark_as_site()

        if xform is None:
            xform = wp.transform()
        else:
            xform = wp.transform(*xform)

        scale = wp.vec3(radius, half_height, 0.0)
        return self.add_shape(
            body=body,
            type=GeoType.CAPSULE,
            xform=xform,
            cfg=cfg,
            scale=scale,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_shape_cylinder(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        radius: float = 1.0,
        half_height: float = 0.5,
        barrel_radius: float = 0.0,
        cfg: ShapeConfig | None = None,
        as_site: bool = False,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a cylinder collision shape or site to a body.

        The cylinder is centered at its local origin as defined by `xform`. Its length extends along the Z-axis.

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body.
            xform: The transform of the cylinder in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            radius: The radius of the cylinder at its ends [m]. Defaults to `1.0`.
            half_height: The half-length of the cylinder along the Z-axis [m]. Defaults to `0.5`.
            barrel_radius: The radius of the symmetric circular arc revolved around the Z-axis to form
                the cylinder's side [m]. Use `0.0` for a straight-sided cylinder. Nonzero values must be
                at least `half_height`. Defaults to `0.0`.
            cfg: The configuration for the shape's properties. If `None`, uses :attr:`default_shape_cfg` (or :attr:`default_site_cfg` when `as_site=True`). If `as_site=True` and `cfg` is provided, a copy is made and site invariants are enforced via `mark_as_site()`. Defaults to `None`.
            as_site: If `True`, creates a site (non-colliding reference point) instead of a collision shape. Defaults to `False`.
            color: Optional display RGB color with values in [0, 1]. If ``None``, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute values for SHAPE frequency attributes.

        Returns:
            The index of the newly added shape or site.
        """
        if cfg is None:
            cfg = self.default_site_cfg if as_site else self.default_shape_cfg
        elif as_site:
            cfg = cfg.copy()
            cfg.mark_as_site()

        if xform is None:
            xform = wp.transform()
        else:
            xform = wp.transform(*xform)

        scale = wp.vec3(radius, half_height, barrel_radius)
        return self.add_shape(
            body=body,
            type=GeoType.CYLINDER,
            xform=xform,
            cfg=cfg,
            scale=scale,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_shape_cone(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        radius: float = 1.0,
        half_height: float = 0.5,
        cfg: ShapeConfig | None = None,
        as_site: bool = False,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a cone collision shape to a body.

        The cone's origin is at its geometric center, with the base at -half_height and apex at +half_height along the Z-axis.
        The center of mass is located at -half_height/2 from the origin (1/4 of the total height from the base toward the apex).

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body.
            xform: The transform of the cone in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            radius: The radius of the cone's base. Defaults to `1.0`.
            half_height: The half-height of the cone (distance from the geometric center to either the base or apex). The total height is 2*half_height. Defaults to `0.5`.
            cfg: The configuration for the shape's physical and collision properties. If `None`, :attr:`default_shape_cfg` is used. Defaults to `None`.
            as_site: If `True`, creates a site (non-colliding reference point) instead of a collision shape. Defaults to `False`.
            color: Optional display RGB color with values in [0, 1]. If ``None``, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute values for SHAPE frequency attributes.

        Returns:
            The index of the newly added shape.
        """
        if cfg is None:
            cfg = self.default_site_cfg if as_site else self.default_shape_cfg
        elif as_site:
            cfg = cfg.copy()
            cfg.mark_as_site()

        if xform is None:
            xform = wp.transform()
        else:
            xform = wp.transform(*xform)

        scale = wp.vec3(radius, half_height, 0.0)
        return self.add_shape(
            body=body,
            type=GeoType.CONE,
            xform=xform,
            cfg=cfg,
            scale=scale,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_shape_mesh(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        mesh: Mesh | None = None,
        scale: Vec3 | None = None,
        cfg: ShapeConfig | None = None,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a triangle mesh collision shape to a body.

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body.
            xform: The transform of the mesh in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            mesh: The :class:`Mesh` object containing the vertex and triangle data. Defaults to `None`.
            scale: The scale of the mesh. Defaults to `None`, in which case the scale is `(1.0, 1.0, 1.0)`.
            cfg: The configuration for the shape's physical and collision properties. If `None`, :attr:`default_shape_cfg` is used. Defaults to `None`.
            color: Optional display RGB color with values in [0, 1]. If `None`, falls back to :attr:`~newton.Mesh.color` when available.
            opacity: Optional display opacity with value in [0, 1]. If `None`, falls back to :attr:`~newton.Mesh.opacity` when available.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute values for SHAPE frequency attributes.

        Returns:
            The index of the newly added shape.
        """

        if cfg is None:
            cfg = self.default_shape_cfg
        return self.add_shape(
            body=body,
            type=GeoType.MESH,
            xform=xform,
            cfg=cfg,
            scale=scale,
            src=mesh,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_shape_convex_hull(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        mesh: Mesh | None = None,
        scale: Vec3 | None = None,
        cfg: ShapeConfig | None = None,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a convex hull collision shape to a body.

        Args:
            body: The index of the parent body this shape belongs to. Use -1 for shapes not attached to any specific body.
            xform: The transform of the convex hull in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            mesh: The :class:`Mesh` object containing the vertex data for the convex hull. Defaults to `None`.
            scale: The scale of the convex hull. Defaults to `None`, in which case the scale is `(1.0, 1.0, 1.0)`.
            cfg: The configuration for the shape's physical and collision properties. If `None`, :attr:`default_shape_cfg` is used. Defaults to `None`.
            color: Optional display RGB color with values in [0, 1]. If `None`, falls back to :attr:`~newton.Mesh.color` when available.
            opacity: Optional display opacity with value in [0, 1]. If `None`, falls back to :attr:`~newton.Mesh.opacity` when available.
            label: An optional unique label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute values for SHAPE frequency attributes.

        Returns:
            The index of the newly added shape.
        """

        if cfg is None:
            cfg = self.default_shape_cfg
        return self.add_shape(
            body=body,
            type=GeoType.CONVEX_MESH,
            xform=xform,
            cfg=cfg,
            scale=scale,
            src=mesh,
            label=label,
            color=color,
            opacity=opacity,
            custom_attributes=custom_attributes,
        )

    def add_shape_heightfield(
        self,
        *,
        xform: Transform | None = None,
        heightfield: Heightfield | None = None,
        scale: Vec3 | None = None,
        cfg: ShapeConfig | None = None,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a heightfield (2D elevation grid) collision shape to the model.

        Heightfields are efficient representations of terrain using a 2D grid of elevation values.
        They are always static (``body=-1``) and more memory-efficient than
        equivalent triangle meshes.

        Args:
            xform: The transform of the heightfield in world frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            heightfield: The :class:`Heightfield` object containing the elevation grid data. Defaults to `None`.
            scale: Per-instance scale applied to the heightfield extents (``hx``, ``hy``, ``min_z``, ``max_z``). Lets the same :class:`Heightfield` asset be reused at different sizes across shapes. Defaults to ``None``, which is treated as ``(1.0, 1.0, 1.0)``.
            cfg: The configuration for the shape's physical and collision properties. If `None`, :attr:`default_shape_cfg` is used. Defaults to `None`.
            color: Optional display RGB color with values in [0, 1]. If ``None``, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: An optional label for identifying the shape. If `None`, a default label is automatically generated. Defaults to `None`.
            custom_attributes: Dictionary of custom attribute values for SHAPE frequency attributes.

        Returns:
            The index of the newly added shape.
        """
        if heightfield is None:
            raise ValueError("add_shape_heightfield() requires a Heightfield instance.")
        if cfg is None:
            cfg = self.default_shape_cfg

        return self.add_shape(
            body=-1,
            type=GeoType.HFIELD,
            xform=xform,
            cfg=cfg,
            scale=scale,
            src=heightfield,
            is_static=True,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_shape_gaussian(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        gaussian: Gaussian | None = None,
        scale: Vec3 | None = None,
        cfg: ShapeConfig | None = None,
        collision_proxy: str | Mesh | None = None,
        color: Vec3 | None = None,
        opacity: float | None = None,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a Gaussian splat shape to a body.

        The Gaussian is attached as a ``GeoType.GAUSSIAN`` shape for rendering.
        Collision is handled separately via *collision_proxy*.

        Args:
            body: The index of the parent body this shape belongs to.
                Use ``-1`` for static world geometry.
            xform: Transform in parent body's local frame. Defaults to identity.
            gaussian: The :class:`Gaussian` splat asset.
            scale: 3D scale applied to Gaussian positions. Defaults to ``(1, 1, 1)``.
            cfg: Shape configuration. If ``None``, uses :attr:`default_shape_cfg`
                with ``has_shape_collision=False`` (Gaussians are render-only by
                default).
            collision_proxy: Collision strategy. Options:

                - ``None``: no collision (render-only).
                - ``"convex_hull"``: auto-generate convex hull from Gaussian positions.
                - A :class:`Mesh` instance: use the provided mesh as collision proxy.
            color: Optional display RGB color with values in [0, 1]. If ``None``, uses the per-shape palette color.
            opacity: Optional display opacity with value in [0, 1]. If `None`, uses full opacity.
            label: Optional unique label for identifying the shape.
            custom_attributes: Dictionary of custom attribute values for SHAPE
                frequency attributes.

        Returns:
            The index of the Gaussian shape.
        """
        if gaussian is None:
            raise TypeError("'gaussian' is required when adding a Gaussian shape.")

        if cfg is None:
            cfg = self.default_shape_cfg.copy()
        else:
            cfg = cfg.copy()

        # Gaussian shape is render-only; collisions are represented by optional proxy geometry.
        proxy_cfg_base = cfg.copy()
        cfg.has_shape_collision = False
        cfg.has_particle_collision = False
        cfg.density = 0.0

        # Optionally add a collision proxy alongside the Gaussian shape
        if collision_proxy is not None:
            if isinstance(collision_proxy, str):
                proxy_mesh = gaussian.compute_proxy_mesh(method=collision_proxy)
            elif isinstance(collision_proxy, Mesh):
                proxy_mesh = collision_proxy
            else:
                raise TypeError(f"collision_proxy must be None, a string, or a Mesh, got {type(collision_proxy)}")

            proxy_cfg = proxy_cfg_base.copy()
            proxy_cfg.is_visible = False
            proxy_cfg.has_shape_collision = True
            self.add_shape_convex_hull(
                body=body,
                xform=xform,
                mesh=proxy_mesh,
                scale=scale,
                cfg=proxy_cfg,
                label=f"{label or 'gaussian'}_collision_proxy",
            )

        return self.add_shape(
            body=body,
            type=GeoType.GAUSSIAN,
            xform=xform,
            cfg=cfg,
            scale=scale,
            src=gaussian,
            is_static=True,
            label=label,
            custom_attributes=custom_attributes,
            color=color,
            opacity=opacity,
        )

    def add_site(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        type: int = GeoType.SPHERE,
        scale: Vec3 = (0.01, 0.01, 0.01),
        label: str | None = None,
        visible: bool = False,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a site (non-colliding reference point) to a body.

        Sites are abstract markers that don't participate in physics simulation or collision detection.
        They are useful for:
        - Sensor attachment points (IMU, camera, etc.)
        - Frame of reference definitions
        - Debugging and visualization markers
        - Spatial tendon attachment points (when exported to MuJoCo)

        Args:
            body: The index of the parent body this site belongs to. Use -1 for sites not attached to any specific body (for sites defined a at static world position).
            xform: The transform of the site in the parent body's local frame. If `None`, the identity transform `wp.transform()` is used. Defaults to `None`.
            type: The geometry type for visualization (e.g., `GeoType.SPHERE`, `GeoType.BOX`). Defaults to `GeoType.SPHERE`.
            scale: The scale/size of the site for visualization. Defaults to `(0.01, 0.01, 0.01)`.
            label: An optional unique label for identifying the site. If `None`, a default label is automatically generated. Defaults to `None`.
            visible: If True, the site will be visible for debugging. If False (default), the site is hidden.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            The index of the newly added site (which is stored as a shape internally).

        Example:
            Add an IMU sensor site to a robot torso::

                body = builder.add_body()
                imu_site = builder.add_site(
                    body,
                    xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
                    label="imu_sensor",
                    visible=True,  # Show for debugging
                )
        """
        # Create config for non-colliding site
        cfg = self.default_site_cfg.copy()
        cfg.is_visible = visible

        return self.add_shape(
            body=body,
            type=type,
            xform=xform,
            cfg=cfg,
            scale=scale,
            label=label,
            custom_attributes=custom_attributes,
        )

    def add_light(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        light_type: LightType | int = LightType.DIRECTIONAL,
        color: Vec3 = (1.0, 1.0, 1.0),
        intensity: float = 1.0,
        attenuation: Vec3 = (0.0, 0.0, 1.0),
        cone_angle: float = math.pi / 4.0,
        cone_softness: float = 0.0,
        focus: float = 0.0,
        cast_shadow: bool = True,
        enabled: bool = True,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Add a light rigidly attached to a body or fixed in the current world.

        Lights emit along their local ``-Z`` axis, like ``UsdLux`` lights. Lights
        added inside a world context illuminate only that world. Lights added at
        global scope (world ``-1``) illuminate every world, just as global shapes
        such as the ground appear in every world.

        A surface point with albedo ``a`` and unit normal ``n`` receives
        ``a * color * intensity * max(n · l, 0) * falloff`` from the light, where
        ``l`` points from the surface toward the light. The falloff is 1 for
        directional lights; point and spot lights are scaled by
        ``1 / (c + l * d + q * d²)`` at distance ``d``, and spot lights also by
        their cone.

        Args:
            body: Parent body index (an integer), or ``-1`` for a fixed light.
            xform: Light frame relative to the parent body [m, unitless
                quaternion]; the world pose for ``body == -1``. Defaults to identity,
                which points a directional or spot light along ``-Z``.
            light_type: Light type (see :class:`~newton.LightType`).
            color: Linear RGB color, each component non-negative.
            intensity: Non-negative scale of ``color``. A white directional light
                of intensity 1 lights a surface facing it to its full albedo.
            attenuation: Constant, linear and quadratic distance falloff
                coefficients ``(c, l, q)`` of point and spot lights [unitless, 1/m,
                1/m²], non-negative and not all zero. The default ``(0, 0, 1)`` is
                the physical inverse-square law; ``(1, 0, 0)`` disables the falloff.
            cone_angle: Half-angle of a spot light's cone around its ``-Z`` axis
                [rad], in ``(0, pi]``. Surfaces outside the cone are not lit.
            cone_softness: Fraction of the cone angle over which a spot light fades
                out toward the cone edge, in ``[0, 1]``. ``0`` is a hard edge, like
                ``UsdLux`` ``shaping:cone:softness``.
            focus: Non-negative exponent of a spot light's off-axis cosine falloff,
                like ``UsdLux`` ``shaping:focus`` and the MJCF ``exponent``. ``0``
                lights the cone uniformly.
            cast_shadow: Whether the light casts shadows. A renderer may also need
                shadows enabled in its own settings (see
                :attr:`newton.sensors.SensorCamera.RenderConfig.enable_shadows`).
            enabled: Whether the light illuminates the scene.
            label: Unique label; defaults to ``light_{index}``.
            custom_attributes: Values of declared ``LIGHT``-frequency custom
                attributes.

        Returns:
            The light index.

        Note:
            :class:`~newton.sensors.SensorCamera` renders model lights; the
            viewers (e.g. :class:`~newton.viewer.ViewerGL`) do not use them yet.
        """
        if not self._is_integer_scalar(body):
            raise TypeError(f"Light body must be an integer index, got {type(body).__name__}")
        body = int(body)
        if body < -1 or body >= self.body_count:
            raise ValueError(f"Light body {body} is out of range for a builder with {self.body_count} bodies")
        light_type = LightType(light_type)

        light_color = tuple(float(c) for c in color)
        light_attenuation = tuple(float(c) for c in attenuation)
        if len(light_color) != 3 or len(light_attenuation) != 3:
            raise ValueError("color and attenuation must have three components")
        intensity = float(intensity)
        cone_angle = float(cone_angle)
        cone_softness = float(cone_softness)
        focus = float(focus)
        # Light data is stored as float32: reject values that would overflow there.
        float32_max = float(np.finfo(np.float32).max)
        values = (*light_color, intensity, *light_attenuation, cone_angle, cone_softness, focus)
        if not all(math.isfinite(v) and 0.0 <= v <= float32_max for v in values):
            raise ValueError("Light color, intensity, attenuation, cone and focus must be finite and non-negative")
        if not any(np.float32(c) > 0.0 for c in light_attenuation):
            raise ValueError("At least one attenuation coefficient must be positive in float32")
        if not 0.0 < cone_angle <= math.pi:
            raise ValueError(f"cone_angle must be in (0, pi] radians, got {cone_angle}")
        if cone_softness > 1.0:
            raise ValueError(f"cone_softness must be in [0, 1], got {cone_softness}")
        light_xform = wp.transform() if xform is None else wp.transform(*xform)
        cast_shadow = bool(cast_shadow)
        enabled = bool(enabled)

        # Validate custom attributes before changing any light array.
        for name in custom_attributes or {}:
            attribute = self.custom_attributes.get(name)
            if attribute is None:
                raise AttributeError(
                    f"Custom attribute '{name}' is not defined; declare it with add_custom_attribute()"
                )
            if attribute.frequency != Model.AttributeFrequency.LIGHT:
                frequency = getattr(attribute.frequency, "name", attribute.frequency)
                raise ValueError(f"Custom attribute '{name}' has frequency {frequency}, expected LIGHT")

        light = self.light_count
        self.light_label.append(label or f"light_{light}")
        self.light_world.append(self.body_world[body] if body >= 0 else self.current_world)
        self.light_body.append(body)
        self.light_transform.append(light_xform)
        self.light_type.append(light_type)
        self.light_color.append(light_color)
        self.light_intensity.append(intensity)
        self.light_attenuation.append(light_attenuation)
        self.light_cone_angle.append(cone_angle)
        self.light_cone_softness.append(cone_softness)
        self.light_focus.append(focus)
        self.light_cast_shadow.append(cast_shadow)
        self.light_enabled.append(enabled)
        if custom_attributes:
            self._process_custom_attributes(
                entity_index=light,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.LIGHT,
            )
        return light

    def add_camera(
        self,
        body: int,
        *,
        xform: Transform | None = None,
        lens_type: CameraLensType | int = CameraLensType.PINHOLE,
        fov: float | None = None,
        focal_length: float | None = None,
        horizontal_aperture: float | None = None,
        vertical_aperture: float | None = None,
        horizontal_aperture_offset: float = 0.0,
        vertical_aperture_offset: float = 0.0,
        clipping_range: tuple[float, float] = (0.01, 1.0e6),
        pixel_aspect_ratio: float = 1.0,
        label: str | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Add a camera rigidly attached to a body or fixed in the current world.

        The camera looks along its local ``-Z`` axis with ``+Y`` up and ``+X``
        right (USD, OpenGL and MuJoCo convention). Cameras added inside a world
        context belong to that world. Cameras added at global scope (world ``-1``)
        are rendered once in every world by :class:`~newton.sensors.SensorCamera`,
        just as global shapes such as the ground appear in every world.

        Args:
            body: Parent body index (an integer), or ``-1`` for a fixed camera.
            xform: Camera frame relative to the parent body [m, unitless
                quaternion]; the world pose for ``body == -1``. Defaults to identity.
            lens_type: Lens model. :attr:`~newton.CameraLensType.PINHOLE` projects
                with the intrinsics below. A rendering sensor may replace a camera's
                rays with its own (see :meth:`~newton.sensors.SensorCamera.set_camera_rays`).
            fov: Vertical field of view [rad], in ``(0, pi)``, like MJCF ``fovy``
                (in radians). Mutually exclusive with ``focal_length``. The horizontal
                extent follows the image aspect ratio. Defaults to 45 degrees when no
                intrinsics are given.
            focal_length: Focal length [m]. Requires at least one positive
                aperture; only its ratio to the aperture affects the projection.
            horizontal_aperture: Sensor width [m]. ``None`` or 0 derives it from the
                vertical aperture and the image aspect ratio.
            vertical_aperture: Sensor height [m]. ``None`` or 0 derives it from the
                horizontal aperture and the image aspect ratio. When both apertures
                are set and the image aspect ratio differs, the aperture is expanded
                to it, like USD's default ``expandAperture`` conform policy.
            horizontal_aperture_offset: Horizontal principal-point offset [m].
            vertical_aperture_offset: Vertical principal-point offset [m].
            clipping_range: Near and far clip distance [m]. For rays projected
                from the camera's intrinsics they are depths along the camera's ``-Z``
                axis (planar clipping, as in USD and MJCF); for rays a sensor gives
                the camera explicitly they are distances along each ray. Hits outside
                the range are misses.
            pixel_aspect_ratio: Pixel width over pixel height [unitless]; 1 for
                square pixels. The image resolution is chosen by the sensor that
                renders the camera.
            label: Unique label; defaults to ``camera_{index}``.
            custom_attributes: Values of declared ``CAMERA``-frequency custom
                attributes.

        Returns:
            The camera index.
        """
        if not self._is_integer_scalar(body):
            raise TypeError(f"Camera body must be an integer index, got {type(body).__name__}")
        body = int(body)
        if body < -1 or body >= self.body_count:
            raise ValueError(f"Camera body {body} is out of range for a builder with {self.body_count} bodies")
        lens_type = CameraLensType(lens_type)

        if fov is not None and focal_length is not None:
            raise ValueError("fov and focal_length are mutually exclusive")
        if focal_length is None:
            if horizontal_aperture is not None or vertical_aperture is not None:
                raise ValueError("Apertures require focal_length")
            fov = math.radians(45.0) if fov is None else float(fov)
            if not 0.0 < fov < math.pi:
                raise ValueError(f"fov must be in (0, pi) radians, got {fov}")
            vertical = CAMERA_DEFAULT_VERTICAL_APERTURE
            horizontal = 0.0
            focal_length = 0.5 * vertical / math.tan(0.5 * fov)
        else:
            focal_length = float(focal_length)
            horizontal = float(horizontal_aperture or 0.0)
            vertical = float(vertical_aperture or 0.0)
            if focal_length <= 0.0:
                raise ValueError("focal_length must be positive")
            if horizontal < 0.0 or vertical < 0.0 or (horizontal == 0.0 and vertical == 0.0):
                raise ValueError("Apertures must be non-negative and at least one must be positive")

        camera_xform = wp.transform() if xform is None else wp.transform(*xform)
        aperture_offset = (float(horizontal_aperture_offset), float(vertical_aperture_offset))
        near, far = (float(v) for v in clipping_range)
        pixel_aspect_ratio = float(pixel_aspect_ratio)
        if not pixel_aspect_ratio > 0.0:
            raise ValueError(f"pixel_aspect_ratio must be positive, got {pixel_aspect_ratio}")
        # Camera data is stored as float32: reject values that would overflow or underflow there.
        float32_max = float(np.finfo(np.float32).max)
        values = (focal_length, horizontal, vertical, *aperture_offset, near, far, pixel_aspect_ratio)
        if not all(math.isfinite(v) and abs(v) <= float32_max for v in values):
            raise ValueError("Camera intrinsics and clipping_range must be finite float32 values")
        if any(v > 0.0 and np.float32(v) == 0.0 for v in (focal_length, horizontal, vertical, pixel_aspect_ratio)):
            raise ValueError("Camera focal length, apertures and pixel aspect ratio are too small for float32")
        if not 0.0 <= near < far or not np.float32(near) < np.float32(far):
            raise ValueError(f"clipping_range must satisfy 0 <= near < far, got {clipping_range}")

        # Validate custom attributes before changing any camera array.
        for name in custom_attributes or {}:
            attribute = self.custom_attributes.get(name)
            if attribute is None:
                raise AttributeError(
                    f"Custom attribute '{name}' is not defined; declare it with add_custom_attribute()"
                )
            if attribute.frequency != Model.AttributeFrequency.CAMERA:
                frequency = getattr(attribute.frequency, "name", attribute.frequency)
                raise ValueError(f"Custom attribute '{name}' has frequency {frequency}, expected CAMERA")

        camera = self.camera_count
        self.camera_label.append(label or f"camera_{camera}")
        self.camera_world.append(self.body_world[body] if body >= 0 else self.current_world)
        self.camera_body.append(body)
        self.camera_transform.append(camera_xform)
        self.camera_lens_type.append(lens_type)
        self.camera_focal_length.append(focal_length)
        self.camera_aperture.append((horizontal, vertical))
        self.camera_aperture_offset.append(aperture_offset)
        self.camera_clipping_range.append((near, far))
        self.camera_pixel_aspect_ratio.append(pixel_aspect_ratio)
        if custom_attributes:
            self._process_custom_attributes(
                entity_index=camera,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.CAMERA,
            )
        return camera

    def approximate_meshes(
        self,
        method: Literal["coacd", "vhacd", "bounding_sphere", "bounding_box"] | RemeshingMethod = "convex_hull",
        shape_indices: list[int] | None = None,
        raise_on_failure: bool = False,
        keep_visual_shapes: bool = False,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        **remeshing_kwargs: dict[str, Any],
    ) -> set[int]:
        """Approximates the mesh shapes of the model.

        The following methods are supported:

        +------------------------+-------------------------------------------------------------------------------+
        | Method                 | Description                                                                   |
        +========================+===============================================================================+
        | ``"coacd"``            | Convex decomposition using `CoACD <https://github.com/SarahWeiii/CoACD>`_     |
        +------------------------+-------------------------------------------------------------------------------+
        | ``"vhacd"``            | Convex decomposition using `V-HACD <https://github.com/trimesh/vhacdx>`_      |
        +------------------------+-------------------------------------------------------------------------------+
        | ``"bounding_sphere"``  | Approximate the mesh with a sphere                                            |
        +------------------------+-------------------------------------------------------------------------------+
        | ``"bounding_box"``     | Approximate the mesh with an oriented bounding box                            |
        +------------------------+-------------------------------------------------------------------------------+
        | ``"convex_hull"``      | Approximate the mesh with a convex hull (default)                             |
        +------------------------+-------------------------------------------------------------------------------+
        | ``<remeshing_method>`` | Any remeshing method supported by :func:`newton.utils.remesh_mesh`            |
        +------------------------+-------------------------------------------------------------------------------+

        .. note::

            The ``coacd`` and ``vhacd`` methods require additional dependencies (``coacd`` or ``trimesh`` and ``vhacdx`` respectively) to be installed.
            The convex hull approximation requires ``scipy`` to be installed.
            For ``coacd`` and ``vhacd``, each geometrically connected component
            is decomposed separately and may produce one or more convex shapes,
            each limited to the source mesh's ``maxhullvert`` vertices.
            CoACD decompositions repeat across runs; pass CoACD's ``seed`` through ``remeshing_kwargs`` to change it.
            CoACD searches cuts with ``mcts_nodes=20``, ``mcts_iterations=20``, ``mcts_max_depth=2``, and
            ``merge=False`` unless overridden through ``remeshing_kwargs``. This search produces few, large parts,
            so on dense, smooth meshes the ``maxhullvert`` cap can trim noticeable surface detail; raise the
            source mesh's ``maxhullvert`` to keep it, or pass ``mcts_iterations=5`` and ``mcts_max_depth=1``
            for more, smaller parts.

        The ``raise_on_failure`` parameter controls the behavior when the remeshing fails:
            - If `True`, an exception is raised when the remeshing fails.
            - If `False`, a warning is logged, and the method falls back to the next available method in the order of preference:
                - If convex decomposition via CoACD or V-HACD fails or dependencies are not available, the method will fall back to using the ``convex_hull`` method.
                - If convex hull approximation fails, it will fall back to the ``bounding_box`` method.

        .. important::

            Apply this method to a builder **before** passing it to
            :meth:`~newton.ModelBuilder.replicate` or
            :meth:`~newton.ModelBuilder.add_world`, not to the parent builder
            afterwards. Replication copies mesh *references*, not mesh data, so
            ``N`` worlds share one :class:`~newton.Mesh` object. Approximating
            first simplifies each mesh once and shares the result across all
            replicated worlds; approximating afterwards produces the same shared
            result but processes every replicated shape.

            Shapes that share one source :class:`~newton.Mesh` object receive one
            shared replacement mesh, so copy a shape's
            :attr:`~newton.ModelBuilder.shape_source` entry
            before modifying it for that shape alone.

            Recommended:

            .. code-block:: python

                arm = newton.ModelBuilder()
                # ... populate arm ...
                arm.approximate_meshes(method="convex_hull")

                scene = newton.ModelBuilder()
                scene.replicate(arm, copy_count=N)

        Args:
            method: The method to use for approximating the mesh shapes.
            shape_indices: The indices of the shapes to simplify. Entries that are not ``MESH`` or ``CONVEX_MESH`` shapes are ignored. If `None`, all mesh shapes that have the :attr:`ShapeFlags.COLLIDE_SHAPES` flag set are simplified.
            raise_on_failure: If `True`, raises an exception if the remeshing fails. If `False`, it will log a warning and continue with the fallback method.
            keep_visual_shapes: If `True`, retain the original geometry as visual-only shapes.
            cache_dir: Directory for persistent ``coacd`` and ``vhacd``
                decomposition caching. Created if missing; ``None`` uses
                :attr:`newton.config.cache_dir_meshes`, which defaults to ``None``
                (no disk caching). Set that global setting to a directory to
                enable caching for subsequent calls, including USD imports.
                An explicit directory overrides the global setting. Entries are
                keyed by mesh geometry, effective backend
                settings, backend versions, and cache format version. Corrupt or
                incompatible entries are recomputed; cache I/O failures are logged
                and do not prevent approximation. Other methods ignore this option.
            **remeshing_kwargs: Additional keyword arguments passed to the remeshing function.

        Returns:
            Indices of the shapes that were successfully remeshed.
        """
        remeshing_methods = [*RemeshingMethod.__args__, "coacd", "vhacd", "bounding_sphere", "bounding_box"]
        if method not in remeshing_methods:
            raise ValueError(
                f"Unsupported remeshing method: {method}. Supported methods are: {', '.join(remeshing_methods)}."
            )

        def get_shape_custom_attributes(shape: int) -> dict[str, Any] | None:
            custom_attributes = {
                full_key: custom_attr.values[shape]
                for full_key, custom_attr in self.custom_attributes.items()
                if custom_attr.frequency == Model.AttributeFrequency.SHAPE
                and isinstance(custom_attr.values, dict)
                and shape in custom_attr.values
            }
            return custom_attributes or None

        if shape_indices is None:
            shape_indices = [
                i
                for i, stype in enumerate(self.shape_type)
                if stype == GeoType.MESH and self.shape_flags[i] & ShapeFlags.COLLIDE_SHAPES
            ]
        else:
            # primitives have no mesh source; preserve explicit re-approximation of convex meshes
            shape_indices = [i for i in shape_indices if self.shape_type[i] in (GeoType.MESH, GeoType.CONVEX_MESH)]

        # These methods rewrite shape_type away from MESH; any SDF/hydro state
        # would be silently dropped at finalize. The USD importer intercepts
        # this earlier; this guard catches direct Python API misuse.
        if method in {"coacd", "vhacd", "convex_hull", "bounding_box", "bounding_sphere"}:
            for shape in shape_indices:
                has_sdf_state = (
                    self.shape_sdf_max_resolution[shape] is not None
                    or self.shape_sdf_target_voxel_size[shape] is not None
                    or self.shape_sdf_padding[shape] is not None
                    or bool(self.shape_flags[shape] & ShapeFlags.HYDROELASTIC)
                )
                if has_sdf_state:
                    raise ValueError(
                        f"Shape {shape}: method '{method}' replaces the mesh with non-mesh "
                        f"geometry; SDF / hydroelastic configuration cannot be preserved."
                    )

        if keep_visual_shapes:
            # if keeping visual shapes, first copy input shapes, mark the copies as visual-only,
            # and mark the originals as non-visible.
            # in the rare event that approximation fails, we end up with two identical shapes,
            # one collision-only, one visual-only, but this simplifies the logic below.
            for shape in shape_indices:
                if not (self.shape_flags[shape] & ShapeFlags.VISIBLE):
                    continue

                body = self.shape_body[shape]
                xform = self.shape_transform[shape]
                color = self.shape_color[shape]
                opacity = self.shape_opacity[shape]
                custom_attributes = get_shape_custom_attributes(shape)
                cfg = ModelBuilder.ShapeConfig(
                    density=0.0,  # do not add extra mass / inertia
                    margin=self.shape_margin[shape],
                    is_solid=self.shape_is_solid[shape],
                    has_shape_collision=False,
                    has_particle_collision=False,
                    is_visible=True,
                )
                self.add_shape_mesh(
                    body=body,
                    xform=xform,
                    cfg=cfg,
                    mesh=self.shape_source[shape],
                    color=color,
                    opacity=opacity,
                    label=f"{self.shape_label[shape]}_visual",
                    scale=self.shape_scale[shape],
                    custom_attributes=custom_attributes,
                )

                # disable visibility of the original shape
                self.shape_flags[shape] &= ~ShapeFlags.VISIBLE

        # keep track of remeshed shapes to handle fallbacks
        remeshed_shapes = set()

        if method == "coacd" or method == "vhacd":
            if cache_dir is None:
                cache_dir = config.cache_dir_meshes
            empty_decomposition_shape = None
            decomposition_failed = False
            try:
                if method == "coacd":
                    # convex decomposition using CoACD
                    import coacd
                else:
                    # convex decomposition using V-HACD
                    import trimesh

                decompositions = {}
                # Shapes sharing one source mesh, e.g. USD instances, share its convex replacement and parts.
                replacement_meshes: dict[int, tuple[Mesh, Mesh]] = {}
                part_meshes: dict[tuple[int, int | None], list[Mesh]] = {}
                filtered_shapes_by_shape: dict[int, set[int]] = {}
                convex_parts_by_shape: dict[int, list[int]] = {}
                source_shapes = set(shape_indices)
                # Snapshot source filters before adding convex parts, without materializing compact storage.
                for shape_a, shape_b in self._shape_collision_filter_pairs:
                    if shape_a in source_shapes:
                        filtered_shapes_by_shape.setdefault(shape_a, set()).add(shape_b)
                    if shape_b in source_shapes:
                        filtered_shapes_by_shape.setdefault(shape_b, set()).add(shape_a)

                for shape in shape_indices:
                    mesh: Mesh = self.shape_source[shape]
                    scale = self.shape_scale[shape]
                    cache_write_key = None
                    # Mesh.__hash__ does not include the hull-vertex limit.
                    hash_m = (hash(mesh), mesh.maxhullvert)
                    if hash_m in decompositions:
                        decomposition = decompositions[hash_m]
                    else:
                        settings = (
                            {
                                "threshold": self.default_mesh_approximation_cfg.coacd_threshold,
                                # A two-level cut search finds cuts that need about a third as many
                                # parts as a greedy one-level search at similar accuracy.
                                "mcts_nodes": 20,
                                "mcts_iterations": 20,
                                "mcts_max_depth": 2,
                                "merge": False,
                            }
                            if method == "coacd"
                            else {"maxNumVerticesPerCH": mesh.maxhullvert}
                        )
                        settings.update(remeshing_kwargs)
                        cache_key = _convex_cache.hash_inputs(mesh, method, settings) if cache_dir is not None else None
                        decomposition = _convex_cache.try_load(cache_dir, cache_key) if cache_key is not None else None
                        if decomposition is None:
                            decomposition = []
                            # Decomposition backends may merge disconnected convex parts into one hull.
                            for component_vertices, component_faces in split_mesh_components(mesh):
                                if method == "coacd":
                                    cmesh = coacd.Mesh(component_vertices, component_faces)
                                    # Cap with Qhull rather than CoACD's decimation, which is orders of magnitude slower.
                                    decomposition.extend(
                                        remesh_convex_hull(v, maxhullvert=mesh.maxhullvert)
                                        if 0 < mesh.maxhullvert < len(v)
                                        else (v, f)
                                        for v, f in coacd.run_coacd(cmesh, **settings)
                                    )
                                else:
                                    tmesh = trimesh.Trimesh(component_vertices, component_faces)
                                    component_decomposition = trimesh.decomposition.convex_decomposition(
                                        tmesh, **settings
                                    )
                                    decomposition.extend((d["vertices"], d["faces"]) for d in component_decomposition)
                            cache_write_key = cache_key
                        decompositions[hash_m] = decomposition
                    if len(decomposition) == 0:
                        if raise_on_failure:
                            empty_decomposition_shape = shape
                            break
                        warnings.warn(
                            f"Remeshing with method '{method}' failed for shape {shape}: the backend returned no "
                            "convex parts. Falling back to convex_hull.",
                            NewtonWarning,
                            stacklevel=2,
                        )
                        decomposition_failed = True
                        continue
                    # note we need to copy the mesh to avoid modifying the original mesh
                    cached_replacement = replacement_meshes.get(id(mesh))
                    if cached_replacement is None:
                        replacement_mesh = mesh.copy(vertices=decomposition[0][0], indices=decomposition[0][1])
                        # Decomposition outputs do not provide attributes remapped to the new vertices.
                        replacement_mesh._normals = None
                        replacement_mesh._uvs = None
                        # Keep the source alive so its id cannot be reused by a new mesh.
                        replacement_meshes[id(mesh)] = (mesh, replacement_mesh)
                    else:
                        replacement_mesh = cached_replacement[1]
                    self.shape_source[shape] = replacement_mesh
                    # mark as convex mesh type
                    self.shape_type[shape] = GeoType.CONVEX_MESH
                    if len(decomposition) > 1:
                        body = self.shape_body[shape]
                        xform = self.shape_transform[shape]
                        color = self.shape_color[shape]
                        opacity = self.shape_opacity[shape]
                        custom_attributes = get_shape_custom_attributes(shape)
                        filtered_shapes = sorted(
                            filtered_shape
                            for filtered_shape in filtered_shapes_by_shape.get(shape, ())
                            if self.shape_body[filtered_shape] != body
                        )
                        cfg = ModelBuilder.ShapeConfig(
                            ke=self.shape_material_ke[shape],
                            kd=self.shape_material_kd[shape],
                            kf=self.shape_material_kf[shape],
                            ka=self.shape_material_ka[shape],
                            mu=self.shape_material_mu[shape],
                            material_id=(
                                self._shape_material_id[shape]
                                if self._shape_material_id is not None and self._shape_material_id[shape] >= 0
                                else None
                            ),
                            mu_static=self.shape_material_mu_static[shape],
                            restitution=self.shape_material_restitution[shape],
                            mu_torsional=self.shape_material_mu_torsional[shape],
                            mu_rolling=self.shape_material_mu_rolling[shape],
                            friction_mode=ShapeFrictionMode(self.shape_material_friction_mode[shape]),
                            kh=self.shape_material_kh[shape],
                            margin=self.shape_margin[shape],
                            is_solid=self.shape_is_solid[shape],
                            force_sdf=self.shape_force_sdf[shape],
                        )
                        cfg.flags = self.shape_flags[shape]
                        cfg.density = 0.0  # do not add extra mass / inertia
                        cfg.gap = self.shape_gap[shape]
                        cfg.collision_group = self.shape_collision_group[shape]
                        # The parts take part in parent filtering like their source shape. add_shape then
                        # adds their direct parent-child pairs again; finalize() dedupes the pairs.
                        cfg.collision_filter_parent = self.shape_collision_filter_parent[shape]
                        parts = part_meshes.get(hash_m)
                        if parts is None:
                            parts = [
                                Mesh(vertices, indices, maxhullvert=mesh.maxhullvert)
                                for vertices, indices in decomposition[1:]
                            ]
                            part_meshes[hash_m] = parts
                        for i, part in enumerate(parts, 1):
                            # add additional convex parts as convex meshes
                            extra_shape = self.add_shape_convex_hull(
                                body=body,
                                xform=xform,
                                mesh=part,
                                scale=scale,
                                cfg=cfg,
                                color=color,
                                opacity=opacity,
                                label=f"{self.shape_label[shape]}_convex_{i}",
                                custom_attributes=custom_attributes,
                            )
                            for filtered_shape in filtered_shapes:
                                self.add_shape_collision_filter_pair(filtered_shape, extra_shape)
                                for filtered_part in convex_parts_by_shape.get(filtered_shape, ()):
                                    self.add_shape_collision_filter_pair(filtered_part, extra_shape)
                            convex_parts_by_shape.setdefault(shape, []).append(extra_shape)
                    remeshed_shapes.add(shape)
                    if cache_write_key is not None:
                        _convex_cache.write(cache_dir, cache_write_key, decomposition)
            except Exception as e:
                if raise_on_failure:
                    raise RuntimeError(f"Remeshing with method '{method}' failed.") from e
                else:
                    warnings.warn(
                        f"Remeshing with method '{method}' failed: {e}. Falling back to convex_hull.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    method = "convex_hull"
                    # kwargs were addressed to the failed decomposition method
                    remeshing_kwargs = {}
            if empty_decomposition_shape is not None:
                raise RuntimeError(
                    f"Remeshing with method '{method}' failed for shape {empty_decomposition_shape}: "
                    "the backend returned no convex parts."
                )
            if decomposition_failed:
                method = "convex_hull"
                # kwargs were addressed to the failed decomposition method
                remeshing_kwargs = {}

        if method in RemeshingMethod.__args__:
            # remeshing of the individual meshes
            remeshed = {}
            # Shapes sharing one source mesh, e.g. USD instances, share its remeshed replacement.
            replacements: dict[int, tuple[Mesh, Mesh]] = {}
            remesh_failed = False
            for shape in shape_indices:
                if shape in remeshed_shapes:
                    # already remeshed with coacd or vhacd
                    continue
                mesh: Mesh = self.shape_source[shape]
                cached_replacement = replacements.get(id(mesh))
                if cached_replacement is not None:
                    self.shape_source[shape] = cached_replacement[1]
                    if method == "convex_hull":
                        self.shape_type[shape] = GeoType.CONVEX_MESH
                    remeshed_shapes.add(shape)
                    continue
                # Mesh.__hash__ does not include the hull-vertex limit.
                hash_m = (hash(mesh), mesh.maxhullvert)
                rmesh = remeshed.get(hash_m, None)
                if rmesh is None:
                    try:
                        rmesh = remesh_mesh(mesh, method=method, inplace=False, **remeshing_kwargs)
                        remeshed[hash_m] = rmesh
                    except Exception as e:
                        if raise_on_failure:
                            raise RuntimeError(f"Remeshing with method '{method}' failed for shape {shape}.") from e
                        else:
                            warnings.warn(
                                f"Remeshing with method '{method}' failed for shape {shape}: {e}. Falling back to bounding_box.",
                                NewtonWarning,
                                stacklevel=2,
                            )
                            remesh_failed = True
                            continue
                # note we need to copy the mesh to avoid modifying the original mesh
                replacement = mesh.copy(vertices=rmesh.vertices, indices=rmesh.indices)
                # Keep the source alive so its id cannot be reused by a new mesh.
                replacements[id(mesh)] = (mesh, replacement)
                self.shape_source[shape] = replacement
                # mark convex_hull result as convex mesh type for efficient collision detection
                if method == "convex_hull":
                    self.shape_type[shape] = GeoType.CONVEX_MESH
                remeshed_shapes.add(shape)
            if remesh_failed:
                # route the shapes that failed (not in remeshed_shapes) into the fallback below
                method = "bounding_box"

        if method == "bounding_box":
            for shape in shape_indices:
                if shape in remeshed_shapes:
                    continue
                mesh: Mesh = self.shape_source[shape]
                scale = self.shape_scale[shape]
                vertices = mesh.vertices * np.array([*scale])
                tf, scale = compute_inertia_obb(vertices)
                self.shape_type[shape] = GeoType.BOX
                self.shape_source[shape] = None
                self.shape_scale[shape] = scale
                shape_tf = self.shape_transform[shape]
                self.shape_transform[shape] = shape_tf * tf
                remeshed_shapes.add(shape)
        elif method == "bounding_sphere":
            for shape in shape_indices:
                if shape in remeshed_shapes:
                    continue
                mesh: Mesh = self.shape_source[shape]
                scale = self.shape_scale[shape]
                scale_array = np.asarray(scale, dtype=np.float32)
                vertices = np.asarray(mesh.vertices, dtype=np.float32) * scale_array
                center = np.mean(vertices, axis=0, dtype=np.float32)
                radius = float(np.max(np.linalg.norm(vertices - center, axis=1).astype(np.float32, copy=False)))
                self.shape_type[shape] = GeoType.SPHERE
                self.shape_source[shape] = None
                self.shape_scale[shape] = (radius, 0.0, 0.0)
                tf = wp.transform(center, wp.quat_identity())
                shape_tf = self.shape_transform[shape]
                self.shape_transform[shape] = shape_tf * tf
                remeshed_shapes.add(shape)

        # Hide approximated primitives on bodies that have other visible shapes.
        # Primitives (box, sphere) can't carry visual materials, so they should
        # not be visible when the body already has dedicated visual geometry.
        visible_count_per_body = Counter(
            self.shape_body[i] for i in range(len(self.shape_body)) if self.shape_flags[i] & ShapeFlags.VISIBLE
        )
        for shape in remeshed_shapes:
            if self.shape_type[shape] in (GeoType.MESH, GeoType.CONVEX_MESH):
                continue
            if not (self.shape_flags[shape] & ShapeFlags.VISIBLE):
                continue
            body = self.shape_body[shape]
            if visible_count_per_body.get(body, 0) > 1:
                self.shape_flags[shape] &= ~ShapeFlags.VISIBLE
                visible_count_per_body[body] -= 1

        return remeshed_shapes

    def _add_rod_object(
        self,
        rod: Rod,
        *,
        cfg: ShapeConfig | None,
        total_mass: float | None,
        stretch_stiffness: float | None,
        stretch_damping: float | None,
        shear_stiffness: float | None,
        shear_damping: float | None,
        bend_stiffness: float | None,
        bend_damping: float | None,
        twist_stiffness: float | None,
        twist_damping: float | None,
        label: str | None,
        wrap_in_articulation: bool,
        junction_collision_filter: bool,
        color: Vec3 | None,
        warn_deprecated_body_frame_origin: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Add a Rod object through the established chain or graph path."""
        radius = rod._resolve_radius()
        if radius is None:
            radius = 0.1

        self._validate_rod_stiffness_inputs(
            "add_rod",
            stretch_stiffness=stretch_stiffness,
            shear_stiffness=shear_stiffness,
            bend_stiffness=bend_stiffness,
            twist_stiffness=twist_stiffness,
        )

        rod_points, rod_edges, rod_frames = rod._normalize_and_validate_geometry()
        rest_positions, rest_quaternions = rod._normalize_and_validate_rest_geometry(rod_points, rod_edges)
        uses_chain_assembly = len(rod_edges) >= 2 and Rod._is_ordered_chain_topology(len(rod_points), rod_edges)

        stretch_rigidity: float | None = None
        shear_rigidity: float | None = None
        bend_rigidity: float | None = None
        twist_rigidity: float | None = None
        section_rigidities = rod._resolve_section_rigidities()
        if section_rigidities is not None:
            stretch_rigidity, shear_rigidity, bend_rigidity, twist_rigidity = section_rigidities
            if stretch_stiffness is not None:
                stretch_rigidity = None
            if shear_stiffness is not None:
                shear_rigidity = None
            if bend_stiffness is not None:
                bend_rigidity = None
            if twist_stiffness is not None:
                twist_rigidity = None
            # Zero rigidity is topology-independent; positive gains require a unique joint pairing.
            if any(
                rigidity is not None and rigidity > 0.0
                for rigidity in (stretch_rigidity, shear_rigidity, bend_rigidity, twist_rigidity)
            ):
                self._validate_rod_rigidity_topology(
                    len(rod_points),
                    rod_edges,
                    wrap_in_articulation=wrap_in_articulation,
                )

        rod_positions: list[Vec3] = [axis_to_vec3(point) for point in rod_points]
        rod_quaternions: list[Quat] = [
            wp.quat(float(frame[0]), float(frame[1]), float(frame[2]), float(frame[3])) for frame in rod_frames
        ]

        if uses_chain_assembly:
            link_bodies, link_joints = self._add_rod_chain(
                rod_positions,
                rest_positions=rest_positions,
                rest_quaternions=rest_quaternions,
                rest_straight=rod.rest_straight,
                quaternions=rod_quaternions,
                radius=radius,
                cfg=cfg,
                total_mass=total_mass,
                stretch_stiffness=stretch_stiffness,
                stretch_damping=stretch_damping,
                shear_stiffness=shear_stiffness,
                shear_damping=shear_damping,
                bend_stiffness=bend_stiffness,
                bend_damping=bend_damping,
                twist_stiffness=twist_stiffness,
                twist_damping=twist_damping,
                closed=rod.closed,
                label=label,
                wrap_in_articulation=wrap_in_articulation,
                color=color,
                warn_deprecated_body_frame_origin=warn_deprecated_body_frame_origin,
            )
        else:
            link_bodies, link_joints = self._add_rod_graph(
                node_positions=rod_positions,
                rest_node_positions=rest_positions,
                rest_quaternions=rest_quaternions,
                edges=[(int(edge[0]), int(edge[1])) for edge in rod_edges],
                radius=radius,
                cfg=cfg,
                total_mass=total_mass,
                stretch_stiffness=stretch_stiffness,
                stretch_damping=stretch_damping,
                shear_stiffness=shear_stiffness,
                shear_damping=shear_damping,
                bend_stiffness=bend_stiffness,
                bend_damping=bend_damping,
                twist_stiffness=twist_stiffness,
                twist_damping=twist_damping,
                label=label,
                wrap_in_articulation=wrap_in_articulation,
                quaternions=rod_quaternions,
                junction_collision_filter=junction_collision_filter,
                color=color,
                warn_deprecated_body_frame_origin=warn_deprecated_body_frame_origin,
            )

        # Material rigidities are discretized using structural-rest lengths.
        rest_points = rod_points if rest_positions is None else np.asarray(rest_positions)
        if uses_chain_assembly and rod.closed:
            rest_points = rest_points.copy()
            rest_points[-1] = rest_points[0]
        segment_vectors = rest_points[rod_edges[:, 1]] - rest_points[rod_edges[:, 0]]
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        self._set_joint_rod_stiffnesses_from_rigidities(
            segment_lengths,
            link_bodies,
            link_joints,
            stretch_rigidity=stretch_rigidity,
            shear_rigidity=shear_rigidity,
            bend_rigidity=bend_rigidity,
            twist_rigidity=twist_rigidity,
        )
        return link_bodies, link_joints

    def _add_rod_chain(
        self,
        positions: list[Vec3],
        *,
        quaternions: list[Quat],
        rest_positions: list[Vec3] | np.ndarray | None = None,
        rest_quaternions: list[Quat] | np.ndarray | None = None,
        rest_straight: bool = False,
        radius: float,
        cfg: ShapeConfig | None,
        total_mass: float | None,
        stretch_stiffness: float | None,
        stretch_damping: float | None,
        shear_stiffness: float | None,
        shear_damping: float | None,
        bend_stiffness: float | None,
        bend_damping: float | None,
        twist_stiffness: float | None,
        twist_damping: float | None,
        closed: bool,
        label: str | None,
        wrap_in_articulation: bool,
        color: Vec3 | None,
        warn_deprecated_body_frame_origin: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Add an ordered point chain through the established graph path."""
        if cfg is None:
            cfg = self.default_shape_cfg

        # Stretch defaults to the cable/rod axial stiffness used by VBD examples.
        stretch_stiffness = 1.0e5 if stretch_stiffness is None else stretch_stiffness
        stretch_damping = 0.0 if stretch_damping is None else stretch_damping

        # Bend defaults: 0.0 (users must explicitly set for bending resistance)
        bend_stiffness = 0.0 if bend_stiffness is None else bend_stiffness
        bend_damping = 0.0 if bend_damping is None else bend_damping

        num_segments = len(positions) - 1

        rest_positions_wp = (
            positions if rest_positions is None else [axis_to_vec3(position) for position in rest_positions]
        )

        if closed:
            rest_positions_wp[-1] = rest_positions_wp[0]

        # Build linear graph edges: (0, 1), (1, 2), ..., (N-1, N)
        # Note: positions has N+1 elements for N segments.
        edges = [(i, i + 1) for i in range(num_segments)]

        # The graph builder creates the bodies, internal joints, and optional articulation.
        link_bodies, link_joints = self._add_rod_graph(
            node_positions=positions,
            edges=edges,
            rest_node_positions=rest_positions_wp if rest_positions is not None else None,
            radius=radius,
            cfg=cfg,
            total_mass=total_mass,
            stretch_stiffness=stretch_stiffness,
            stretch_damping=stretch_damping,
            shear_stiffness=shear_stiffness,
            shear_damping=shear_damping,
            bend_stiffness=bend_stiffness,
            bend_damping=bend_damping,
            twist_stiffness=twist_stiffness,
            twist_damping=twist_damping,
            label=label,
            wrap_in_articulation=wrap_in_articulation,
            quaternions=quaternions,
            rest_quaternions=rest_quaternions,
            junction_collision_filter=True,
            color=color,
            warn_deprecated_body_frame_origin=warn_deprecated_body_frame_origin,
        )

        # For closed loops, add one extra loop-closing rod joint that is intentionally
        # *not* part of an articulation (articulations must be trees/forests).
        if closed:
            if not wrap_in_articulation:
                warnings.warn(
                    "add_rod: wrap_in_articulation=False requires the caller to wrap joints via add_articulation() "
                    "before finalize; closed=True also adds a loop-closing joint that must remain outside any "
                    "articulation.",
                    NewtonWarning,
                    stacklevel=_external_warning_stacklevel(),
                )

            if link_bodies:
                first_body = link_bodies[0]
                last_body = link_bodies[-1]

                # Connect the end of the last segment to the start of the first segment.
                L_last = float(wp.length(rest_positions_wp[-1] - rest_positions_wp[-2]))
                min_segment_length = 1.0e-9
                if L_last <= min_segment_length:
                    L_last = min_segment_length

                L_first = float(wp.length(rest_positions_wp[1] - rest_positions_wp[0]))
                if L_first <= min_segment_length:
                    L_first = min_segment_length

                parent_xform = wp.transform(wp.vec3(0.0, 0.0, 0.5 * L_last), wp.quat_identity())
                child_xform = wp.transform(wp.vec3(0.0, 0.0, -0.5 * L_first), wp.quat_identity())

                def _closed_rest_quaternion(segment: int) -> wp.quat:
                    rest_dir, _ = self._rod_segment_direction(
                        rest_positions_wp[segment], rest_positions_wp[segment + 1]
                    )
                    if rest_quaternions is not None:
                        return self._rod_frame_for_direction(
                            "add_rod",
                            f"rest_quaternions[{segment}]",
                            rest_quaternions[segment],
                            rest_dir,
                        )

                    initial_dir, _ = self._rod_segment_direction(positions[segment], positions[segment + 1])
                    initial_q = self._rod_frame_for_direction(
                        "add_rod",
                        f"quaternions[{segment}]",
                        quaternions[segment],
                        initial_dir,
                    )
                    return self._transport_rod_frame(
                        "add_rod",
                        f"derived rest quaternion at segment {segment}",
                        initial_q,
                        initial_dir,
                        rest_dir,
                    )

                q_wp_rest = _closed_rest_quaternion(num_segments - 1) * wp.transform_get_rotation(parent_xform)
                q_wc_rest = _closed_rest_quaternion(0) * wp.transform_get_rotation(child_xform)
                loop_rest_rotation = wp.quat_inverse(q_wp_rest) * q_wc_rest

                loop_joint_label = f"{label}_cable_{len(link_joints) + 1}" if label else None
                j_loop = self.add_joint_rod(
                    parent=last_body,
                    child=first_body,
                    parent_xform=parent_xform,
                    child_xform=child_xform,
                    rest_rotation=loop_rest_rotation,
                    bend_stiffness=bend_stiffness,
                    bend_damping=bend_damping,
                    twist_stiffness=twist_stiffness,
                    twist_damping=twist_damping,
                    stretch_stiffness=stretch_stiffness,
                    stretch_damping=stretch_damping,
                    shear_stiffness=shear_stiffness,
                    shear_damping=shear_damping,
                    label=loop_joint_label,
                    collision_filter_parent=True,
                    enabled=True,
                )
                link_joints.append(j_loop)

        if rest_straight:
            # Straight rest uses the identity quaternion in each joint's rest coordinates.
            for joint in link_joints:
                q_start = self.joint_q_start[joint]
                self.joint_rest_q[q_start + 3 : q_start + 7] = [0.0, 0.0, 0.0, 1.0]

        return link_bodies, link_joints

    def add_rod(
        self,
        *,
        rod: Rod,
        cfg: ShapeConfig | None = None,
        total_mass: float | None = None,
        stretch_stiffness: float | None = None,
        stretch_damping: float | None = None,
        shear_stiffness: float | None = None,
        shear_damping: float | None = None,
        bend_stiffness: float | None = None,
        bend_damping: float | None = None,
        twist_stiffness: float | None = None,
        twist_damping: float | None = None,
        label: str | None = None,
        wrap_in_articulation: bool = True,
        color: Vec3 | None = None,
        body_frame_origin: Literal["com"] = _DEPRECATED_BODY_FRAME_ORIGIN_UNSET,
        junction_collision_filter: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Adds a rod composed of capsule bodies connected by rod joints.

        Uses the geometry, frames, topology, and optional constitutive data
        stored on a :class:`newton.Rod`, which may represent an ordered chain
        or an explicit graph.

        The remaining arguments configure assembly. Each segment becomes a
        capsule body, and incident segments are connected by rod joints with
        a relative pose and twist plus stretch, shear, bend, and twist response.

        Supplied initial and rest frames must align local ``+Z`` with their
        segment tangent (dot product at least ``0.999``). Accepted frames are
        normalized and minimally rotated to align while preserving roll.

        Args:
            rod: Initial/rest geometry, frame, topology, and constitutive-data source.
            cfg: Shape configuration for the capsules. If None, :attr:`default_shape_cfg` is used.
            total_mass: Optional total rod mass [kg], distributed in proportion to each segment's
                rest volume (equivalently, rest length for the uniform cross section).
                Overrides ``cfg.density``. Must be finite and nonnegative; zero sets every
                segment's mass and inertia to zero without setting the kinematic body flag.
                If None, mass is derived from density.
            stretch_stiffness: Per-joint rod stretch stiffness, stored directly as ``target_ke`` [N/m].
                If None, it is derived locally from Rod material or section rigidity;
                otherwise it defaults to 1.0e5.
            stretch_damping: Stretch damping [N·s/m] for the rod joints (applied per-joint; not length-normalized). If None,
                defaults to 0.0.
            shear_stiffness: Optional per-joint transverse shear stiffness [N/m]. If None, defaults to
                the locally derived Rod shear stiffness, or to
                ``stretch_stiffness`` otherwise.
            shear_damping: Optional per-joint transverse shear damping [N·s/m]. If None, defaults to
                ``stretch_damping`` only when both ``shear_stiffness`` and ``shear_damping`` are None. Otherwise defaults to 0.0.
            bend_stiffness: Per-joint rod bend stiffness, stored directly as ``target_ke`` [N·m/rad].
                If None, it is derived locally from Rod material or section rigidity;
                otherwise it defaults to 0.0.
            bend_damping: Bend damping [N·m·s/rad] for the rod joints (applied per-joint; not length-normalized). If None,
                defaults to 0.0.
            twist_stiffness: Optional per-joint rod twist stiffness [N·m/rad]. If None, defaults to
                the locally derived Rod twist stiffness, or to
                ``bend_stiffness`` otherwise.
            twist_damping: Optional per-joint rod twist damping [N·m·s/rad]. If None, defaults to ``bend_damping``
                only when both ``twist_stiffness`` and ``twist_damping`` are None. Otherwise defaults to 0.0.
            label: Optional label prefix for bodies, shapes, joints, and articulations.
                The same name is appended to :attr:`curve_label` for this rod; if None,
                a generated ``curve_N`` label is used. See :ref:`deformable-objects`.
                Generated joint labels retain
                the historical ``{label}_cable_{n}`` form for compatibility.
            wrap_in_articulation: Whether Newton automatically creates
                articulations for the generated tree joints. Defaults to True.
                See the Articulations section below.
            color: Optional display RGB color with values in ``[0, 1]`` applied to all generated
                capsule shapes. If None, the rod uses the default rod color.
            body_frame_origin: Deprecated; omit it. Explicit ``"com"`` uses the default
                body origin at the initial segment midpoint and emits a
                :class:`~newton.NewtonDeprecationWarning`. The ``"start"``
                origin, deprecated in 1.8, has been removed and raises
                :class:`ValueError`; for manually authored body-local anchors, subtract
                the old ``body_com`` offset.

                .. deprecated:: 1.9
            junction_collision_filter: Whether to suppress self-collisions
                between incident, non-jointed segments at graph junctions.
                Has no effect for an ordered chain.

        Returns:
            A pair ``(body_indices, joint_indices)``. Bodies follow segment
            order. An open ordered chain has one fewer joint than segments; a
            closed ordered chain has one joint per segment. Graph joint count
            depends on topology and articulation wrapping. Automatically
            generated root joints are not included in ``joint_indices``.

        Articulations:
            With ``wrap_in_articulation=True`` (the default), Newton creates a
            free joint to the world and places it with an ordered chain's
            non-closure joints in one articulation. A closed chain's
            loop-closing joint remains outside it. For an explicit graph,
            Newton creates one free-rooted, articulation-safe spanning tree per
            connected component; cyclic adjacency joints are omitted. With
            ``wrap_in_articulation=False``, Newton creates no root joints or
            articulations. Before :meth:`finalize <ModelBuilder.finalize>`,
            callers must place the tree or forest joints in articulations.
            Loop-closing joints whose child is already reachable through those
            articulations may remain outside them.

        Raises:
            TypeError: If ``rod`` is not a :class:`newton.Rod`.
            ValueError: If initial/rest positions or frames have incompatible lengths,
                non-finite or too-short edges, or invalid frame alignment.
            ValueError: If the structural-rest centerline of a closed chain does not close.
            ValueError: If the Rod uses ``rest_straight`` with explicit rest inputs or a graph.
            ValueError: If ``body_frame_origin`` is passed with a value other than ``"com"``.
            ValueError: If ``total_mass`` is negative or non-finite.
            ValueError: If a hollow rod with positive assigned mass has a negative or non-finite
                wall thickness ``cfg.margin``, or one at least as large as the stored radius.
                A positive ``total_mass`` also requires nonzero hollow wall thickness.
            ValueError: If automatic section-rigidity discretization is requested
                for branching topology or for a wrapped explicit cycle.

        Note:
            - Bend defaults are 0.0 (no bending resistance unless specified). Stretch defaults to 1.0e5;
              pass a larger value when neighboring capsules should remain nearly inextensible.
            - Direct stiffness and damping values are applied unchanged to every generated joint.
            - For a material- or section-rigidity-defined :class:`newton.Rod`,
              stiffness is derived per generated joint as ``R / L_dual``, where
              ``R`` is the corresponding section rigidity and ``L_dual`` is the
              mean rest length of the two adjacent segments. Explicit stiffness
              arguments override the derived value per mode.
            - Each segment is implemented as a capsule primitive. ``half_height`` is the half-length of
              the cylindrical centerline, excluding the hemispherical caps.
            - Density-based mass is ``cfg.density * area * rest_length`` per segment, excluding the
              overlapping caps. ``area`` is the circular cross section ``pi * radius**2``, as in USD
              cable import, or for hollow rods the tube wall of thickness ``cfg.margin``.
            - Inertia uses the solid-cylinder or open-tube tensor at each segment's assigned mass
              and rest length, as in USD cable import for solid sections. Collision geometry and
              the caller's ``cfg`` are unchanged.
            - The body origin and COM coincide at the segment midpoint, and centerline endpoints are at
              local ``(0, 0, -half_height)`` and ``(0, 0, half_height)``.
        """
        if not isinstance(rod, Rod):
            raise TypeError(f"add_rod: rod must be a Rod, got {type(rod).__name__}")
        if body_frame_origin is not _DEPRECATED_BODY_FRAME_ORIGIN_UNSET:
            if body_frame_origin == "start":
                raise ValueError(
                    'add_rod: body_frame_origin="start" was deprecated in Newton 1.8 and has been removed. '
                    'Omit the argument to use the "com" origin. For manually authored body-local anchors, '
                    "subtract the old body_com offset."
                )
            if body_frame_origin != "com":
                raise ValueError(
                    f"add_rod: body_frame_origin={body_frame_origin!r} is not supported; omit the argument."
                )

        start_body = self.body_count
        start_joint = self.joint_count
        result = self._add_rod_object(
            rod,
            cfg=cfg,
            total_mass=total_mass,
            stretch_stiffness=stretch_stiffness,
            stretch_damping=stretch_damping,
            shear_stiffness=shear_stiffness,
            shear_damping=shear_damping,
            bend_stiffness=bend_stiffness,
            bend_damping=bend_damping,
            twist_stiffness=twist_stiffness,
            twist_damping=twist_damping,
            label=label,
            wrap_in_articulation=wrap_in_articulation,
            junction_collision_filter=junction_collision_filter,
            color=color,
            warn_deprecated_body_frame_origin=body_frame_origin is not _DEPRECATED_BODY_FRAME_ORIGIN_UNSET,
        )
        self._record_curve_deformable_object(label, (start_body, self.body_count), (start_joint, self.joint_count))
        return result

    def _set_rod_segment_mass(self, body: int, mass: float) -> None:
        """Assign mass and cylinder or open-tube inertia to a generated single-capsule rod segment."""
        inertia = wp.mat33(0.0)
        if mass > 0.0:
            shape = self.body_shapes[body][0]
            scale = self.shape_scale[shape]
            radius, half_height = float(scale[0]), float(scale[1])
            inner_radius = 0.0
            if not self.shape_is_solid[shape]:
                thickness = _validate_hollow_thickness("capsule", self.shape_margin[shape], (("radius", radius),))
                inner_radius = radius - thickness
            # Use assigned mass directly: subtracting shell tensors loses precision for thin walls.
            radial_sum = radius * radius + inner_radius * inner_radius
            transverse = mass * (radial_sum / 4.0 + half_height * half_height / 3.0)
            axial = mass * radial_sum / 2.0
            inertia = wp.mat33(transverse, 0.0, 0.0, 0.0, transverse, 0.0, 0.0, 0.0, axial)
        self.body_mass[body] = mass
        self.body_inv_mass[body] = 1.0 / mass if mass > 0.0 else 0.0
        self.body_inertia[body] = inertia
        self.body_inv_inertia[body] = _inverse_inertia(inertia) if mass > 0.0 else wp.mat33(0.0)

    def _add_rod_graph(
        self,
        node_positions: list[Vec3],
        edges: list[tuple[int, int]],
        *,
        rest_node_positions: list[Vec3] | np.ndarray | None = None,
        rest_quaternions: list[Quat] | np.ndarray | None = None,
        radius: float,
        cfg: ShapeConfig | None,
        total_mass: float | None = None,
        stretch_stiffness: float | None,
        stretch_damping: float | None,
        shear_stiffness: float | None,
        shear_damping: float | None,
        bend_stiffness: float | None,
        bend_damping: float | None,
        twist_stiffness: float | None,
        twist_damping: float | None,
        label: str | None,
        wrap_in_articulation: bool,
        quaternions: list[Quat] | None,
        junction_collision_filter: bool,
        color: Vec3 | None,
        articulation_root_node: int | None = None,
        articulation_root_joint_factory: Callable[[int, Transform], int] | None = None,
        warn_deprecated_body_frame_origin: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Build a rod graph, optionally using an importer-provided articulation root joint."""
        if cfg is None:
            cfg = self.default_shape_cfg
        if total_mass is not None and (not math.isfinite(total_mass) or total_mass < 0.0):
            raise ValueError("add_rod: total_mass must be finite and >= 0")

        # Stretch defaults to the cable/rod axial stiffness used by VBD examples.
        stretch_stiffness = 1.0e5 if stretch_stiffness is None else stretch_stiffness
        stretch_damping = 0.0 if stretch_damping is None else stretch_damping

        # Bend defaults: 0.0 (users must explicitly set for bending resistance)
        bend_stiffness = 0.0 if bend_stiffness is None else bend_stiffness
        bend_damping = 0.0 if bend_damping is None else bend_damping

        self._validate_rod_stiffness_inputs(
            "add_rod",
            stretch_stiffness=stretch_stiffness,
            shear_stiffness=shear_stiffness,
            bend_stiffness=bend_stiffness,
            twist_stiffness=twist_stiffness,
        )
        if len(node_positions) < 2:
            raise ValueError("add_rod: node_positions must contain at least 2 nodes")
        if len(edges) < 1:
            raise ValueError("add_rod: edges must contain at least 1 edge")

        num_nodes = len(node_positions)
        num_edges = len(edges)
        if articulation_root_node is not None:
            if articulation_root_joint_factory is None:
                raise ValueError("add_rod: articulation_root_node requires an articulation root joint factory")
            if articulation_root_node < 0 or articulation_root_node >= num_nodes:
                raise ValueError(
                    f"add_rod: articulation_root_node must be in [0, {num_nodes}), got {articulation_root_node}"
                )
        if quaternions is not None and len(quaternions) != num_edges:
            raise ValueError(
                f"add_rod: quaternions must have {num_edges} elements for {num_edges} edges, "
                f"got {len(quaternions)} quaternions"
            )
        if rest_quaternions is not None and len(rest_quaternions) != num_edges:
            raise ValueError(
                f"add_rod: rest_quaternions must have {num_edges} elements for {num_edges} edges, "
                f"got {len(rest_quaternions)} quaternions"
            )

        # Guard against near-zero lengths: edge length is used for capsule geometry and joint anchors.
        min_segment_length = 1.0e-9

        # Coerce all input node positions to wp.vec3 so arithmetic (p1 - p0), wp.length, wp.normalize
        # always operate on Warp vector types even if the caller passed tuples/lists.
        node_positions_wp: list[wp.vec3] = [axis_to_vec3(p) for p in node_positions]
        has_separate_rest_positions = rest_node_positions is not None
        rest_node_positions_wp = (
            node_positions_wp
            if rest_node_positions is None
            else [axis_to_vec3(position) for position in rest_node_positions]
        )
        if len(rest_node_positions_wp) != num_nodes:
            raise ValueError(
                f"add_rod: rest_node_positions must have {num_nodes} elements to match node_positions, "
                f"got {len(rest_node_positions_wp)}"
            )

        # Build per-node incidence for spanning-tree traversal.
        node_incidence: list[list[int]] = [[] for _ in range(num_nodes)]

        # Per-edge data
        edge_u: list[int] = []
        edge_v: list[int] = []
        edge_len: list[float] = []
        edge_rest_q: list[wp.quat] = []
        edge_body_q: list[wp.transform] = []
        edge_bodies: list[int] = []
        rod_color = color if color is not None else ModelBuilder._DEFAULT_ROD_COLOR

        # Validate all edge geometry and frames before adding bodies.
        for e_idx, (u, v) in enumerate(edges):
            if u < 0 or u >= num_nodes or v < 0 or v >= num_nodes:
                raise ValueError(f"add_rod: edge {e_idx} has invalid node indices ({u}, {v}) for {num_nodes} nodes")
            if u == v:
                raise ValueError(f"add_rod: edge {e_idx} connects a node to itself ({u} -> {v})")

            p0 = node_positions_wp[u]
            p1 = node_positions_wp[v]
            seg_dir, seg_length = self._rod_segment_direction(p0, p1)
            if not math.isfinite(seg_length) or seg_length <= min_segment_length:
                raise ValueError(
                    f"add_rod: edge {e_idx} has a too-small or non-finite length "
                    f"(length={seg_length:.3e}); segment length must be finite and > {min_segment_length:.1e}"
                )

            initial_argument = (
                f"quaternions[{e_idx}]" if quaternions is not None else f"derived quaternion at edge {e_idx}"
            )
            q = self._rod_frame_for_direction(
                "add_rod",
                initial_argument,
                None if quaternions is None else quaternions[e_idx],
                seg_dir,
            )

            if has_separate_rest_positions:
                rest_seg_dir, rest_seg_length = self._rod_segment_direction(
                    rest_node_positions_wp[u], rest_node_positions_wp[v]
                )
                if not math.isfinite(rest_seg_length) or rest_seg_length <= min_segment_length:
                    raise ValueError(
                        f"add_rod: rest edge {e_idx} has a too-small or non-finite length "
                        f"(length={rest_seg_length:.3e}); rest segment length must be finite and "
                        f"> {min_segment_length:.1e}"
                    )
            else:
                rest_seg_dir = seg_dir
                rest_seg_length = seg_length

            if rest_quaternions is not None:
                q_rest = self._rod_frame_for_direction(
                    "add_rod",
                    f"rest_quaternions[{e_idx}]",
                    rest_quaternions[e_idx],
                    rest_seg_dir,
                )
            elif has_separate_rest_positions:
                q_rest = self._transport_rod_frame(
                    "add_rod",
                    f"derived rest quaternion at edge {e_idx}",
                    q,
                    seg_dir,
                    rest_seg_dir,
                )
            else:
                q_rest = q
            edge_rest_q.append(q_rest)

            # Place the body origin at the initial segment center so origin and COM coincide.
            initial_center = wp.vec3(*(0.5 * (float(p0[i]) + float(p1[i])) for i in range(3)))

            edge_u.append(u)
            edge_v.append(v)
            edge_len.append(rest_seg_length)
            edge_body_q.append(wp.transform(initial_center, q))

            node_incidence[u].append(e_idx)
            node_incidence[v].append(e_idx)

        cfg.validate(shape_type=GeoType.CAPSULE)
        if cfg.is_site:
            shape_label = f"{label}_edge_capsule_0" if label else f"shape_{self.shape_count}"
            cfg._validate_site(shape_label)

        # Assigned rod mass replaces the primitive contribution; leave the caller's config intact.
        segment_cfg = replace(cfg, density=0.0)
        # Resolve mass per rest length in Python precision, including NumPy scalar inputs.
        linear_density = (
            float(total_mass) / sum(edge_len) if total_mass is not None else float(cfg.density) * math.pi * radius**2
        )
        if linear_density > 0.0 and not cfg.is_solid:
            if total_mass is not None and cfg.margin == 0.0:
                raise ValueError("add_rod: positive total_mass requires positive hollow wall thickness")
            # Validate the stored float32 radius before adding bodies; zero thickness warns and leaves zero mass.
            _validate_hollow_thickness("capsule", cfg.margin, (("radius", np.float32(radius)),))
            if total_mass is None:
                # Hollow density mass covers the tube wall of thickness ``cfg.margin``.
                thickness_ratio = float(cfg.margin) / radius
                linear_density *= thickness_ratio * (2.0 - thickness_ratio)

        # Warn after validation but before mutating the builder.
        if warn_deprecated_body_frame_origin:
            warnings.warn(
                'add_rod(body_frame_origin="com") is deprecated as of Newton 1.9 and has no effect; '
                "omit the argument. Rod body frames are always centered at the segment midpoint.",
                NewtonDeprecationWarning,
                stacklevel=_external_warning_stacklevel(),
            )

        # Create all edge bodies first.
        for e_idx, body_q in enumerate(edge_body_q):
            body_label = f"{label}_edge_body_{e_idx}" if label else None
            shape_label = f"{label}_edge_capsule_{e_idx}" if label else None

            body_id = self.add_link(xform=body_q, label=body_label)

            self.add_shape_capsule(
                body_id,
                radius=radius,
                half_height=0.5 * edge_len[e_idx],
                cfg=segment_cfg,
                label=shape_label,
                color=rod_color,
            )
            self._set_rod_segment_mass(body_id, linear_density * edge_len[e_idx])

            edge_bodies.append(body_id)

        _identity_rotation = wp.quat_identity()
        _reverse_tangent_rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.pi)

        def _edge_anchor_xform(e_idx: int, node_idx: int, reverse_tangent: bool = False) -> wp.transform:
            if node_idx == edge_u[e_idx]:
                z = -0.5 * edge_len[e_idx]
            elif node_idx == edge_v[e_idx]:
                z = 0.5 * edge_len[e_idx]
            else:
                raise RuntimeError("add_rod: internal error (node not incident to edge)")
            rotation = _reverse_tangent_rotation if reverse_tangent else _identity_rotation
            return wp.transform(wp.vec3(0.0, 0.0, float(z)), rotation)

        def _edge_rest_rotation(
            parent_edge: int,
            child_edge: int,
            parent_reversed: bool = False,
            child_reversed: bool = False,
        ) -> wp.quat:
            # Anchor rotations are identity or a fixed half-turn; skip identity products.
            q_wp_rest = edge_rest_q[parent_edge]
            q_wc_rest = edge_rest_q[child_edge]
            if parent_reversed:
                q_wp_rest = q_wp_rest * _reverse_tangent_rotation
            if child_reversed:
                q_wc_rest = q_wc_rest * _reverse_tangent_rotation
            return wp.quat_inverse(q_wp_rest) * q_wc_rest

        joint_counter = 0
        jointed_body_pairs: set[tuple[int, int]] = set()

        def _remember_jointed_pair(parent_body: int, child_body: int) -> None:
            # Canonical order so lookups are symmetric.
            if parent_body <= child_body:
                jointed_body_pairs.add((parent_body, child_body))
            else:
                jointed_body_pairs.add((child_body, parent_body))

        def _build_joints_star() -> list[int]:
            """Builds joints by connecting incident edges directly at each node."""
            nonlocal joint_counter
            all_joints: list[int] = []

            # No articulation constraints: connect incident edges directly at each node.
            # This preserves cycles (rings/loops) but can create multi-parent relationships, which is
            # fine when not wrapping into an articulation.
            for node_idx in range(num_nodes):
                inc = node_incidence[node_idx]
                if len(inc) < 2:
                    continue

                # Deterministic parent choice: use the first edge in incidence list.
                # Since node_incidence is built by iterating edges in order (0, 1, 2...),
                # this implicitly picks the edge with the lowest index as the parent.
                parent_edge = inc[0]
                parent_body = edge_bodies[parent_edge]
                parent_xform = _edge_anchor_xform(parent_edge, node_idx)

                for child_edge in inc[1:]:
                    child_body = edge_bodies[child_edge]
                    if parent_body == child_body:
                        raise RuntimeError("add_rod: internal error (self-connection)")

                    child_xform = _edge_anchor_xform(child_edge, node_idx)

                    joint_counter += 1
                    joint_label = f"{label}_cable_{joint_counter}" if label else None

                    j = self.add_joint_rod(
                        parent=parent_body,
                        child=child_body,
                        parent_xform=parent_xform,
                        child_xform=child_xform,
                        rest_rotation=_edge_rest_rotation(parent_edge, child_edge),
                        bend_stiffness=bend_stiffness,
                        bend_damping=bend_damping,
                        twist_stiffness=twist_stiffness,
                        twist_damping=twist_damping,
                        stretch_stiffness=stretch_stiffness,
                        stretch_damping=stretch_damping,
                        shear_stiffness=shear_stiffness,
                        shear_damping=shear_damping,
                        label=joint_label,
                        collision_filter_parent=True,
                        enabled=True,
                    )
                    all_joints.append(j)
                    _remember_jointed_pair(parent_body, child_body)
            return all_joints

        def _build_joints_forest() -> list[int]:
            """Builds joints using a spanning-forest traversal to ensure articulation-safe (tree) topology."""
            nonlocal joint_counter
            all_joints: list[int] = []
            visited = [False] * num_edges
            component_index = 0

            start_edges = list(range(num_edges))
            if articulation_root_node is not None:
                root_edges = node_incidence[articulation_root_node]
                if not root_edges:
                    raise ValueError(f"add_rod: articulation_root_node {articulation_root_node} has no incident edge")
                start_edges.remove(root_edges[0])
                start_edges.insert(0, root_edges[0])

            for start_edge in start_edges:
                if visited[start_edge]:
                    continue

                # BFS over edges
                queue: deque[int] = deque([start_edge])
                visited[start_edge] = True
                use_imported_root = articulation_root_joint_factory is not None and component_index == 0
                if not use_imported_root:
                    root_label = None
                    if label:
                        root_label = (
                            f"{label}_free_joint_{component_index}" if component_index > 0 else f"{label}_free_joint"
                        )
                    root_joint = self.add_joint_free(child=edge_bodies[start_edge], label=root_label)
                else:
                    assert articulation_root_joint_factory is not None
                    root_node = articulation_root_node if articulation_root_node is not None else edge_u[start_edge]
                    root_joint = articulation_root_joint_factory(
                        edge_bodies[start_edge],
                        _edge_anchor_xform(
                            start_edge,
                            root_node,
                            reverse_tangent=root_node == edge_v[start_edge],
                        ),
                    )
                component_joints: list[int] = [root_joint]
                component_edges: list[int] = []

                while queue:
                    parent_edge = queue.popleft()
                    component_edges.append(parent_edge)
                    parent_body = edge_bodies[parent_edge]

                    for shared_node in (edge_u[parent_edge], edge_v[parent_edge]):
                        for child_edge in node_incidence[shared_node]:
                            if child_edge == parent_edge or visited[child_edge]:
                                continue

                            child_body = edge_bodies[child_edge]
                            if parent_body == child_body:
                                raise RuntimeError("add_rod: internal error (self-connection)")

                            # Anchors at the shared node on each edge body
                            parent_reversed = shared_node == edge_u[parent_edge]
                            child_reversed = shared_node == edge_v[child_edge]
                            parent_xform = _edge_anchor_xform(
                                parent_edge,
                                shared_node,
                                reverse_tangent=parent_reversed,
                            )
                            child_xform = _edge_anchor_xform(
                                child_edge,
                                shared_node,
                                reverse_tangent=child_reversed,
                            )

                            joint_counter += 1
                            joint_label = f"{label}_cable_{joint_counter}" if label else None

                            j = self.add_joint_rod(
                                parent=parent_body,
                                child=child_body,
                                parent_xform=parent_xform,
                                child_xform=child_xform,
                                rest_rotation=_edge_rest_rotation(
                                    parent_edge, child_edge, parent_reversed, child_reversed
                                ),
                                bend_stiffness=bend_stiffness,
                                bend_damping=bend_damping,
                                twist_stiffness=twist_stiffness,
                                twist_damping=twist_damping,
                                stretch_stiffness=stretch_stiffness,
                                stretch_damping=stretch_damping,
                                shear_stiffness=shear_stiffness,
                                shear_damping=shear_damping,
                                label=joint_label,
                                collision_filter_parent=True,
                                enabled=True,
                            )

                            component_joints.append(j)
                            all_joints.append(j)
                            _remember_jointed_pair(parent_body, child_body)
                            visited[child_edge] = True
                            queue.append(child_edge)

                # If the original node-edge graph contains a cycle, we cannot "close" it with extra
                # joints while keeping an articulation tree. Warn so callers don't assume rings/loops
                # are preserved under `wrap_in_articulation=True`.
                if component_edges:
                    component_nodes: set[int] = set()
                    for e_idx in component_edges:
                        component_nodes.add(edge_u[e_idx])
                        component_nodes.add(edge_v[e_idx])

                    # Undirected graph cycle condition: E > V - 1 (for any connected component).
                    if len(component_edges) > max(0, len(component_nodes) - 1):
                        warnings.warn(
                            "Rod graph contains a cycle (closed loop). "
                            "With wrap_in_articulation=True, joints are built as a tree/forest, so "
                            "cycles are not closed. Use wrap_in_articulation=False to retain every "
                            "cycle adjacency joint.",
                            NewtonWarning,
                            stacklevel=_external_warning_stacklevel(),
                        )

                # Wrap the connected component into an articulation.
                if label:
                    art_label = (
                        f"{label}_articulation_{component_index}" if component_index > 0 else f"{label}_articulation"
                    )
                else:
                    art_label = None
                if use_imported_root:
                    self._finalize_imported_articulation(
                        component_joints,
                        parent_body=self.joint_parent[root_joint],
                        articulation_label=art_label,
                    )
                else:
                    self.add_articulation(component_joints, label=art_label)

                component_index += 1

            return all_joints

        if not wrap_in_articulation:
            all_joints = _build_joints_star()
        else:
            all_joints = _build_joints_forest()

        if junction_collision_filter:
            # Filter collisions among *non-jointed* sibling bodies incident to each junction node
            # (degree >= 3). Jointed parent/child pairs are already filtered by
            # add_joint_rod(collision_filter_parent=True).
            for inc in node_incidence:
                if len(inc) < 3:
                    continue
                bodies_set = {edge_bodies[e_idx] for e_idx in inc}
                if len(bodies_set) < 2:
                    continue
                bodies = sorted(bodies_set)

                for i in range(len(bodies)):
                    for j in range(i + 1, len(bodies)):
                        bi = bodies[i]
                        bj = bodies[j]
                        if (bi, bj) in jointed_body_pairs:
                            # Already filtered by add_joint_rod(collision_filter_parent=True).
                            continue
                        for si in self.body_shapes.get(bi, []):
                            if not self.shape_flags[si] & ShapeFlags.COLLIDE_SHAPES:
                                continue
                            for sj in self.body_shapes.get(bj, []):
                                if not self.shape_flags[sj] & ShapeFlags.COLLIDE_SHAPES:
                                    continue
                                self.add_shape_collision_filter_pair(int(si), int(sj))

        return edge_bodies, all_joints

    # endregion

    # particles
    @deprecate_nonkeyword_arguments
    def add_particle(
        self,
        pos: Vec3,
        vel: Vec3,
        mass: float,
        *,
        radius: float | None = None,
        flags: int = ParticleFlags.ACTIVE,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a single particle to the model.

        Args:
            pos: The initial position of the particle.
            vel: The initial velocity of the particle.
            mass: The mass of the particle.
            radius: The radius of the particle used in collision handling. If None, the radius is set to the default value (:attr:`default_particle_radius`).
            flags: The flags that control the dynamical behavior of the particle, see :class:`newton.ParticleFlags`.
            custom_attributes: Dictionary of custom attribute names to values.

        Note:
            Set the mass equal to zero to create a fixed particle that is not subject to dynamics.
            To drive a particle to prescribed positions, set :attr:`~newton.ParticleFlags.KINEMATIC`
            in ``flags`` and write :attr:`~newton.Control.particle_target_q`.

        Returns:
            The index of the particle in the system.
        """
        self.particle_q.append(pos)
        self.particle_qd.append(vel)
        self.particle_mass.append(mass)
        if radius is None:
            radius = self.default_particle_radius
        self.particle_radius.append(radius)
        self.particle_flags.append(flags)
        self.particle_world.append(self.current_world)

        particle_id = self.particle_count - 1

        # Process custom attributes
        if custom_attributes:
            self._process_custom_attributes(
                entity_index=particle_id,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.PARTICLE,
            )

        return particle_id

    @deprecate_nonkeyword_arguments
    def add_particles(
        self,
        pos: list[Vec3],
        vel: list[Vec3],
        mass: list[float],
        *,
        radius: list[float] | None = None,
        flags: list[int] | None = None,
        custom_attributes: dict[str, Any] | None = None,
        label: str | None = None,
    ):
        """Adds a group of particles to the model.

        Args:
            pos: The initial positions of the particles.
            vel: The initial velocities of the particles.
            mass: The mass of the particles.
            radius: The radius of the particles used in collision handling. If None, the radius is set to the default value (:attr:`default_particle_radius`).
            flags: The flags that control the dynamical behavior of the particles, see :class:`newton.ParticleFlags`.
            custom_attributes: Dictionary of custom attribute names to lists of values (one value for each particle).
            label: Optional name that records the added particles as one point set in
                :attr:`point_set_label`. If None, no point set is recorded, so other
                constructors can add particles without creating one.
                See :ref:`deformable-objects`.

                .. experimental::

                   Point-set recording may change without notice.

        Note:
            Set the mass equal to zero to create a fixed particle that is not subject to dynamics.
            To drive a particle to prescribed positions, set :attr:`~newton.ParticleFlags.KINEMATIC`
            in ``flags`` and write :attr:`~newton.Control.particle_target_q`.

        Raises:
            ValueError: If a particle input or custom attribute list has a mismatched length.
        """
        particle_count = len(pos)
        required_inputs = (
            ("vel", vel),
            ("mass", mass),
        )
        optional_inputs = (
            ("radius", radius),
            ("flags", flags),
        )
        for name, values in required_inputs:
            if values is None or len(values) != particle_count:
                actual_count = "None" if values is None else len(values)
                raise ValueError(
                    f"{name} length mismatch: expected {particle_count} values to match pos, got {actual_count}"
                )
        for name, values in optional_inputs:
            if values is not None and len(values) != particle_count:
                raise ValueError(
                    f"{name} length mismatch: expected {particle_count} values to match pos, got {len(values)}"
                )

        particle_start = self.particle_count

        self.particle_q.extend(pos)
        self.particle_qd.extend(vel)
        self.particle_mass.extend(mass)
        if radius is None:
            radius = [self.default_particle_radius] * particle_count
        if flags is None:
            flags = [ParticleFlags.ACTIVE] * particle_count
        self.particle_radius.extend(radius)
        self.particle_flags.extend(flags)
        # Maintain world assignment for bulk particle creation
        self.particle_world.extend([self.current_world] * particle_count)

        # Process custom attributes
        if custom_attributes and particle_count:
            particle_indices = list(range(particle_start, particle_start + particle_count))
            self._process_custom_attributes(
                entity_index=particle_indices,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.PARTICLE,
            )

        if label is not None:
            self._record_point_set_deformable_object(label, (particle_start, self.particle_count))

    def add_attachment_particle_body(
        self,
        particle: int,
        body: int,
        *,
        body_point: Vec3 | None = None,
        stiffness: float = 1.0e4,
        damping: float = 0.0,
        enabled: bool = True,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds an attachment between a rigid body and a particle.

        The attachment pulls the particle toward a body-local anchor and
        transfers equal-and-opposite forces between both endpoints in
        :class:`~newton.solvers.SolverVBD`. The constraint is translational;
        a single particle does not define an orientation. Finite-stiffness
        attachments whose endpoints are owned by different solvers are
        coupled by
        :class:`~newton.solvers.experimental.coupled.SolverCoupledADMM` instead.
        See :ref:`Particle-body attachments`.

        Args:
            particle: Index of the attached particle.
            body: Index of the rigid body.
            body_point: Attachment point in the body's local frame [m]. If
                ``None``, the body origin is used.
            stiffness: Attachment stiffness [N/m]. Use ``math.inf`` for a hard
                point constraint in :class:`~newton.solvers.SolverVBD`.
            damping: Attachment damping [N·s/m]. Ignored for hard attachments.
            enabled: Whether the attachment is active.
            custom_attributes: Dictionary of custom attribute names to values.

        Returns:
            Index of the attachment.

        Raises:
            IndexError: If ``particle`` or ``body`` is out of range.
            ValueError: If the endpoints belong to different worlds, a
                coefficient is negative or NaN, a finite coefficient cannot be
                represented in float32, or ``damping`` or ``body_point`` is not
                finite.
        """
        if body < 0 or body >= self.body_count:
            raise IndexError(f"Body index {body} is out of range for {self.body_count} bodies")
        if particle < 0 or particle >= self.particle_count:
            raise IndexError(f"Particle index {particle} is out of range for {self.particle_count} particles")
        if math.isnan(stiffness) or stiffness < 0.0:
            raise ValueError("Attachment stiffness must be nonnegative or positive infinity")
        if math.isfinite(stiffness) and stiffness > float(np.finfo(np.float32).max):
            raise ValueError("Finite attachment stiffness must be representable in float32")
        if not math.isfinite(damping) or damping < 0.0:
            raise ValueError("Attachment damping must be finite and nonnegative")
        if damping > float(np.finfo(np.float32).max):
            raise ValueError("Attachment damping must be representable in float32")
        resolved_body_point = wp.vec3() if body_point is None else axis_to_vec3(body_point)
        if not all(math.isfinite(c) for c in resolved_body_point):
            raise ValueError(f"Attachment body_point must be finite, got {tuple(resolved_body_point)}")

        body_world = self.body_world[body]
        particle_world = self.particle_world[particle]
        if body_world >= 0 and particle_world >= 0 and body_world != particle_world:
            raise ValueError(
                f"Attachment endpoints belong to different worlds: body {body_world}, particle {particle_world}"
            )
        # An endpoint outside any world context (-1) adopts the world of the other endpoint.
        world = body_world if body_world >= 0 else particle_world

        attachment = self.attachment_particle_body_count
        self.attachment_particle_body_body.append(int(body))
        self.attachment_particle_body_particle.append(int(particle))
        self.attachment_particle_body_body_point.append(resolved_body_point)
        self.attachment_particle_body_stiffness.append(float(stiffness))
        self.attachment_particle_body_damping.append(float(damping))
        self.attachment_particle_body_enabled.append(bool(enabled))
        self.attachment_particle_body_world.append(world)

        if custom_attributes:
            self._process_custom_attributes(
                entity_index=attachment,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.ATTACHMENT_PARTICLE_BODY,
            )
        return attachment

    @deprecate_nonkeyword_arguments
    def add_spring(
        self,
        i: int,
        j: int,
        ke: float,
        kd: float,
        control: float,
        *,
        custom_attributes: dict[str, Any] | None = None,
    ):
        """Adds a spring between two particles in the system

        Args:
            i: The index of the first particle
            j: The index of the second particle
            ke: The elastic stiffness of the spring
            kd: The damping coefficient of the spring [N·s/m].
            control: The actuation level of the spring
            custom_attributes: Dictionary of custom attribute names to values.

        Note:
            The spring is created with a rest-length based on the distance
            between the particles in their initial configuration.

        """
        self.spring_indices.append(i)
        self.spring_indices.append(j)
        self.spring_stiffness.append(ke)
        self.spring_damping.append(kd)
        self.spring_control.append(control)

        # compute rest length
        p = np.asarray(self.particle_q[i], dtype=np.float32)
        q = np.asarray(self.particle_q[j], dtype=np.float32)

        delta = np.subtract(p, q)
        l = np.sqrt(np.dot(delta, delta))

        self.spring_rest_length.append(l)

        # Process custom attributes
        if custom_attributes:
            spring_index = len(self.spring_rest_length) - 1
            self._process_custom_attributes(
                entity_index=spring_index,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.SPRING,
            )

    def add_triangle(
        self,
        i: int,
        j: int,
        k: int,
        *,
        tri_ke: float | None = None,
        tri_ka: float | None = None,
        tri_kd: float | None = None,
        tri_drag: float | None = None,
        tri_lift: float | None = None,
        color: Vec3 | None = None,
        opacity: float | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> float:
        """Adds a triangular FEM element between three particles in the system.

        Triangles are modeled as viscoelastic elements with elastic stiffness and damping
        parameters specified on the model. See :attr:`~newton.Model.tri_materials`.

        Args:
            i: The index of the first particle.
            j: The index of the second particle.
            k: The index of the third particle.
            tri_ke: The elastic stiffness of the triangle. If None, the default value (:attr:`default_tri_ke`) is used.
            tri_ka: The area stiffness of the triangle. If None, the default value (:attr:`default_tri_ka`) is used.
            tri_kd: The damping coefficient of the triangle. If None, the default value (:attr:`default_tri_kd`) is used.
            tri_drag: The drag coefficient of the triangle. If None, the default value (:attr:`default_tri_drag`) is used.
            tri_lift: The lift coefficient of the triangle. If None, the default value (:attr:`default_tri_lift`) is used.
            color: Display color in [0, 1]. If None, the default triangle color is used.
            opacity: Display opacity in [0, 1]. If None, the triangle is fully opaque.
            custom_attributes: Dictionary of custom attribute names to values.

        Return:
            The area of the triangle

        Note:
            The triangle is created with a rest-length based on the distance
            between the particles in their initial configuration.
        """
        tri_ke = tri_ke if tri_ke is not None else self.default_tri_ke
        tri_ka = tri_ka if tri_ka is not None else self.default_tri_ka
        tri_kd = tri_kd if tri_kd is not None else self.default_tri_kd
        tri_drag = tri_drag if tri_drag is not None else self.default_tri_drag
        tri_lift = tri_lift if tri_lift is not None else self.default_tri_lift
        resolved_color = _validate_color(
            self._DEFAULT_TRI_COLOR if color is None else color,
            "Triangle color",
        )
        resolved_opacity = _validate_opacity(1.0 if opacity is None else opacity, "Triangle opacity")

        # compute basis for 2D rest pose
        p = _as_vec3(self.particle_q[i])
        q = _as_vec3(self.particle_q[j])
        r = _as_vec3(self.particle_q[k])

        qp = q - p
        rp = r - p

        # construct basis aligned with the triangle
        n = wp.normalize(wp.cross(qp, rp))
        e1 = wp.normalize(qp)
        e2 = wp.normalize(wp.cross(n, e1))

        R = np.array((e1, e2))
        M = np.array((qp, rp))

        D = R @ M.T

        area = np.linalg.det(D) / 2.0

        if area <= 0.0:
            logger.warning("inverted or degenerate triangle element")
            return 0.0
        else:
            inv_D = np.linalg.inv(D)

            self.tri_indices.append((i, j, k))
            self.tri_poses.append(inv_D.tolist())
            self.tri_activations.append(0.0)
            self.tri_materials.append((tri_ke, tri_ka, tri_kd, tri_drag, tri_lift))
            self.tri_areas.append(area)
            self.tri_color.append(resolved_color)
            self.tri_opacity.append(resolved_opacity)

            # Process custom attributes
            if custom_attributes:
                tri_index = len(self.tri_indices) - 1
                self._process_custom_attributes(
                    entity_index=tri_index,
                    custom_attrs=custom_attributes,
                    expected_frequency=Model.AttributeFrequency.TRIANGLE,
                )
            return area

    def add_triangles(
        self,
        i: list[int] | np.ndarray,
        j: list[int] | np.ndarray,
        k: list[int] | np.ndarray,
        *,
        tri_ke: list[float] | None = None,
        tri_ka: list[float] | None = None,
        tri_kd: list[float] | None = None,
        tri_drag: list[float] | None = None,
        tri_lift: list[float] | None = None,
        color: Vec3 | list[Vec3] | np.ndarray | None = None,
        opacity: float | list[float] | np.ndarray | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> list[float]:
        """Adds triangular FEM elements between groups of three particles in the system.

        Triangles are modeled as viscoelastic elements with elastic stiffness and damping
        Parameters specified on the model. See model.tri_ke, model.tri_kd.

        Args:
            i: The indices of the first particle
            j: The indices of the second particle
            k: The indices of the third particle
            tri_ke: The elastic stiffness of the triangles. If None, the default value (:attr:`default_tri_ke`) is used.
            tri_ka: The area stiffness of the triangles. If None, the default value (:attr:`default_tri_ka`) is used.
            tri_kd: The damping coefficient of the triangles. If None, the default value (:attr:`default_tri_kd`) is used.
            tri_drag: The drag coefficient of the triangles. If None, the default value (:attr:`default_tri_drag`) is used.
            tri_lift: The lift coefficient of the triangles. If None, the default value (:attr:`default_tri_lift`) is used.
            color: Display color in [0, 1]. If a single RGB value, applied to all
                triangles. If array-like, RGB values are applied per triangle.
            opacity: Display opacity in [0, 1]. If scalar, applied to all triangles.
                If array-like, values are applied per triangle.
            custom_attributes: Dictionary of custom attribute names to values.

        Return:
            The areas of the triangles

        Note:
            A triangle is created with a rest-length based on the distance
            between the particles in their initial configuration.

        """
        q_ = np.asarray(self.particle_q)
        p = q_[i]
        qp = q_[j] - p
        rp = q_[k] - p
        D, areas = _triangle_rest_geometry(qp, rp)
        areas[areas < 0.0] = 0.0
        valid_inds = (areas > 0.0).nonzero()[0]
        if len(valid_inds) < len(areas):
            logger.warning("inverted or degenerate triangle elements")

        filtered_custom_attributes = None
        if custom_attributes:
            filtered_custom_attributes = {}
            for key, value in custom_attributes.items():
                is_sequence = isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim != 0)
                if is_sequence:
                    if len(value) != len(areas):
                        raise ValueError(f"Expected {len(areas)} values, got {len(value)}")
                    filtered_custom_attributes[key] = [value[index] for index in valid_inds]
                else:
                    filtered_custom_attributes[key] = value

        D[areas == 0.0] = np.eye(2)[None, ...]
        inv_D = np.linalg.inv(D)

        i_ = np.asarray(i)
        j_ = np.asarray(j)
        k_ = np.asarray(k)

        inds = np.concatenate((i_[valid_inds, None], j_[valid_inds, None], k_[valid_inds, None]), axis=-1)

        color_arr = _broadcast_triangle_colors(color, len(areas), self._DEFAULT_TRI_COLOR)
        opacity_arr = _broadcast_triangle_opacities(opacity, len(areas))

        tri_start = len(self.tri_indices)
        self.tri_indices.extend(inds.tolist())
        self.tri_poses.extend(inv_D[valid_inds].tolist())
        self.tri_activations.extend([0.0] * len(valid_inds))

        def init_if_none(arr, defaultValue):
            if arr is None:
                return [defaultValue] * len(areas)
            return arr

        tri_ke = init_if_none(tri_ke, self.default_tri_ke)
        tri_ka = init_if_none(tri_ka, self.default_tri_ka)
        tri_kd = init_if_none(tri_kd, self.default_tri_kd)
        tri_drag = init_if_none(tri_drag, self.default_tri_drag)
        tri_lift = init_if_none(tri_lift, self.default_tri_lift)

        self.tri_materials.extend(
            zip(
                np.array(tri_ke)[valid_inds],
                np.array(tri_ka)[valid_inds],
                np.array(tri_kd)[valid_inds],
                np.array(tri_drag)[valid_inds],
                np.array(tri_lift)[valid_inds],
                strict=False,
            )
        )
        self.tri_color.extend(color_arr[valid_inds].tolist())
        self.tri_opacity.extend(opacity_arr[valid_inds].tolist())
        areas_list = areas.tolist()
        self.tri_areas.extend(areas[valid_inds].tolist())

        # Process custom attributes
        if filtered_custom_attributes and len(valid_inds) > 0:
            tri_indices = list(range(tri_start, tri_start + len(valid_inds)))
            self._process_custom_attributes(
                entity_index=tri_indices,
                custom_attrs=filtered_custom_attributes,
                expected_frequency=Model.AttributeFrequency.TRIANGLE,
            )
        return areas_list

    @deprecate_nonkeyword_arguments
    def add_tetrahedron(
        self,
        i: int,
        j: int,
        k: int,
        l: int,
        *,
        k_mu: float = 1.0e3,
        k_lambda: float = 1.0e3,
        k_damp: float = 0.0,
        custom_attributes: dict[str, Any] | None = None,
    ) -> float:
        """Adds a tetrahedral FEM element between four particles in the system.

        Tetrahedra are modeled as viscoelastic elements with a NeoHookean energy
        density based on [Smith et al. 2018].

        Args:
            i: The index of the first particle
            j: The index of the second particle
            k: The index of the third particle
            l: The index of the fourth particle
            k_mu: The first elastic Lame parameter
            k_lambda: The second elastic Lame parameter
            k_damp: The element's viscous damping coefficient [Pa·s].
            custom_attributes: Dictionary of custom attribute names to values.

        Return:
            The volume of the tetrahedron

        Note:
            The tetrahedron is created with a rest-pose based on the particle's initial configuration

        """
        p = np.array(self.particle_q[i])
        q = np.array(self.particle_q[j])
        r = np.array(self.particle_q[k])
        s = np.array(self.particle_q[l])

        qp = q - p
        rp = r - p
        sp = s - p

        Dm, volume = _tet_rest_geometry(qp, rp, sp)

        if volume <= 0.0:
            logger.warning("inverted tetrahedral element")
        else:
            inv_Dm = np.linalg.inv(Dm)

            self.tet_indices.append((i, j, k, l))
            self.tet_poses.append(inv_Dm.tolist())
            self.tet_activations.append(0.0)
            self.tet_materials.append((k_mu, k_lambda, k_damp))

            # Process custom attributes
            if custom_attributes:
                tet_index = len(self.tet_indices) - 1
                self._process_custom_attributes(
                    entity_index=tet_index,
                    custom_attrs=custom_attributes,
                    expected_frequency=Model.AttributeFrequency.TETRAHEDRON,
                )

        return volume

    def add_edge(
        self,
        i: int,
        j: int,
        k: int,
        l: int,
        *,
        rest: float | None = None,
        edge_ke: float | None = None,
        edge_kd: float | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> int:
        """Adds a bending edge element between two adjacent triangles in the cloth mesh, defined by four vertices.

        The bending energy model follows the discrete shell formulation from [Grinspun et al. 2003].
        The bending stiffness is controlled by the `edge_ke` parameter, and the bending damping by the `edge_kd` parameter.

        Args:
            i: The index of the first particle, i.e., opposite vertex 0
            j: The index of the second particle, i.e., opposite vertex 1
            k: The index of the third particle, i.e., vertex 0
            l: The index of the fourth particle, i.e., vertex 1
            rest: The rest angle across the edge in radians, if not specified it will be computed
            edge_ke: The bending stiffness coefficient
            edge_kd: The bending damping coefficient
            custom_attributes: Dictionary of custom attribute names to values.

        Return:
            The index of the edge.

        Note:
            The edge lies between the particles indexed by 'k' and 'l' parameters with the opposing
            vertices indexed by 'i' and 'j'. This defines two connected triangles with counterclockwise
            winding: (i, k, l), (j, l, k).

        """
        edge_ke = edge_ke if edge_ke is not None else self.default_edge_ke
        edge_kd = edge_kd if edge_kd is not None else self.default_edge_kd

        # compute rest angle
        x3 = _as_vec3(self.particle_q[k])
        x4 = _as_vec3(self.particle_q[l])
        if rest is None:
            rest = 0.0
            if i != -1 and j != -1:
                x1 = _as_vec3(self.particle_q[i])
                x2 = _as_vec3(self.particle_q[j])

                n1 = wp.normalize(wp.cross(x3 - x1, x4 - x1))
                n2 = wp.normalize(wp.cross(x4 - x2, x3 - x2))
                e = wp.normalize(x4 - x3)

                cos_theta = np.clip(np.dot(n1, n2), -1.0, 1.0)
                sin_theta = np.dot(np.cross(n1, n2), e)
                rest = math.atan2(sin_theta, cos_theta)

        self.edge_indices.append((i, j, k, l))
        self.edge_rest_angle.append(rest)
        self.edge_rest_length.append(wp.length(x4 - x3))
        self.edge_bending_properties.append((edge_ke, edge_kd))
        edge_index = len(self.edge_indices) - 1

        # Process custom attributes
        if custom_attributes:
            self._process_custom_attributes(
                entity_index=edge_index,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.EDGE,
            )

        return edge_index

    def add_edges(
        self,
        i: list[int],
        j: list[int],
        k: list[int],
        l: list[int],
        *,
        rest: list[float] | None = None,
        edge_ke: list[float] | None = None,
        edge_kd: list[float] | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> None:
        """Adds bending edge elements between two adjacent triangles in the cloth mesh, defined by four vertices.

        The bending energy model follows the discrete shell formulation from [Grinspun et al. 2003].
        The bending stiffness is controlled by the `edge_ke` parameter, and the bending damping by the `edge_kd` parameter.

        Args:
            i: The indices of the first particles, i.e., opposite vertex 0
            j: The indices of the second particles, i.e., opposite vertex 1
            k: The indices of the third particles, i.e., vertex 0
            l: The indices of the fourth particles, i.e., vertex 1
            rest: The rest angles across the edges in radians, if not specified they will be computed
            edge_ke: The bending stiffness coefficients
            edge_kd: The bending damping coefficients
            custom_attributes: Dictionary of custom attribute names to values.

        Note:
            The edge lies between the particles indexed by 'k' and 'l' parameters with the opposing
            vertices indexed by 'i' and 'j'. This defines two connected triangles with counterclockwise
            winding: (i, k, l), (j, l, k).

        """
        # Convert inputs to numpy arrays
        i_ = np.asarray(i)
        j_ = np.asarray(j)
        k_ = np.asarray(k)
        l_ = np.asarray(l)

        # Cache particle positions as numpy array
        particle_q_ = np.asarray(self.particle_q)
        x3 = particle_q_[k_]
        x4 = particle_q_[l_]
        x4_minus_x3 = x4 - x3

        if rest is None:
            rest = np.zeros_like(i_, dtype=float)
            valid_mask = (i_ != -1) & (j_ != -1)

            x1_valid = particle_q_[i_[valid_mask]]
            x2_valid = particle_q_[j_[valid_mask]]
            x3_valid = particle_q_[k_[valid_mask]]
            x4_valid = particle_q_[l_[valid_mask]]
            rest[valid_mask] = _dihedral_angles(x1_valid, x2_valid, x3_valid, x4_valid, x3_valid, x4_valid)
            rest = rest.tolist()

        inds = np.concatenate((i_[:, None], j_[:, None], k_[:, None], l_[:, None]), axis=-1)

        edge_start = len(self.edge_indices)
        self.edge_indices.extend(inds.tolist())
        self.edge_rest_angle.extend(rest)
        self.edge_rest_length.extend(np.linalg.norm(x4_minus_x3, axis=1).tolist())

        def init_if_none(arr, defaultValue):
            if arr is None:
                return [defaultValue] * len(i)
            return arr

        edge_ke = init_if_none(edge_ke, self.default_edge_ke)
        edge_kd = init_if_none(edge_kd, self.default_edge_kd)

        self.edge_bending_properties.extend(zip(edge_ke, edge_kd, strict=False))

        # Process custom attributes
        if custom_attributes and len(i) > 0:
            edge_indices = list(range(edge_start, edge_start + len(i)))
            self._process_custom_attributes(
                entity_index=edge_indices,
                custom_attrs=custom_attributes,
                expected_frequency=Model.AttributeFrequency.EDGE,
            )

    @staticmethod
    def _expand_edge_parameter(values: float | Sequence[float] | np.ndarray | None, count: int):
        """Normalize edge parameters to one value per generated edge."""
        if values is None:
            return None
        values_array = np.asarray(values, dtype=np.float32)
        if values_array.ndim == 0:
            return [float(values_array)] * count
        values_flat = values_array.reshape(-1)
        if values_flat.size != count:
            raise ValueError(f"Expected {count} edge parameter values, got {values_flat.size}")
        return values_flat.tolist()

    def _add_soft_mesh_edges_from_triangles(
        self,
        start_tri: int,
        end_tri: int,
        *,
        edge_ke: float | Sequence[float] | np.ndarray | None = None,
        edge_kd: float | Sequence[float] | np.ndarray | None = None,
        custom_attributes: dict[str, Any] | None = None,
    ) -> range:
        """Register bending edges for a triangle range from its derived edge topology.

        Computes the unique edges of the triangle range and registers them as
        bending edges (with material). The edge/triangle adjacency maps are rebuilt
        from the accumulated tables in :meth:`finalize`.

        Returns:
            The range of global edge indices added.
        """
        edge_start = len(self.edge_indices)
        if end_tri > start_tri:
            local = MeshAdjacency(self.tri_indices[start_tri:end_tri])
            edge_count = local.edge_indices.shape[0]
            if edge_count:
                self.add_edges(
                    local.edge_indices[:, 0],
                    local.edge_indices[:, 1],
                    local.edge_indices[:, 2],
                    local.edge_indices[:, 3],
                    edge_ke=self._expand_edge_parameter(edge_ke, edge_count),
                    edge_kd=self._expand_edge_parameter(edge_kd, edge_count),
                    custom_attributes=custom_attributes,
                )
        return range(edge_start, len(self.edge_indices))

    def add_cloth_grid(
        self,
        *,
        pos: Vec3,
        rot: Quat,
        vel: Vec3,
        dim_x: int,
        dim_y: int,
        cell_x: float,
        cell_y: float,
        mass: float,
        reverse_winding: bool = False,
        fix_left: bool = False,
        fix_right: bool = False,
        fix_top: bool = False,
        fix_bottom: bool = False,
        tri_ke: float | None = None,
        tri_ka: float | None = None,
        tri_kd: float | None = None,
        tri_drag: float | None = None,
        tri_lift: float | None = None,
        edge_ke: float | None = None,
        edge_kd: float | None = None,
        add_springs: bool = False,
        spring_ke: float | None = None,
        spring_kd: float | None = None,
        particle_radius: float | None = None,
        color: Vec3 | list[Vec3] | np.ndarray | None = None,
        opacity: float | list[float] | np.ndarray | None = None,
        custom_attributes_particles: dict[str, Any] | None = None,
        custom_attributes_edges: dict[str, Any] | None = None,
        custom_attributes_triangles: dict[str, Any] | None = None,
        label: str | None = None,
    ):
        """Helper to create a regular planar cloth grid

        Creates a rectangular grid of particles with FEM triangles and bending elements
        automatically.

        Args:
            pos: The position of the cloth in world space
            rot: The orientation of the cloth in world space
            vel: The velocity of the cloth in world space
            dim_x: The number of rectangular cells along the x-axis
            dim_y: The number of rectangular cells along the y-axis
            cell_x: The width of each cell in the x-direction
            cell_y: The width of each cell in the y-direction
            mass: The mass of each particle
            reverse_winding: Flip the winding of the mesh
            fix_left: Fix the left-most edge of particles in place (zero mass)
            fix_right: Fix the right-most edge of particles in place (zero mass)
            fix_top: Fix the top-most edge of particles in place (zero mass)
            fix_bottom: Fix the bottom-most edge of particles in place (zero mass)
            label: Optional name forwarded to :func:`newton.utils.validate_triangle_mesh`
                via :meth:`add_cloth_mesh` so a mesh-quality warning can identify this cloth.
                The same name is appended to :attr:`surface_label` for this cloth; if None,
                a generated ``surface_N`` label is used. See :ref:`deformable-objects`.
            color: Display color in [0, 1] for the cloth surface. If a single
                RGB value, applied to all triangles. If array-like, RGB values
                are applied per triangle.
            opacity: Display opacity in [0, 1] for the cloth surface. If scalar,
                applied to all triangles. If array-like, values are applied per
                triangle.
        """

        def grid_index(x, y, dim_x):
            return y * dim_x + x

        indices, vertices = [], []
        for y in range(0, dim_y + 1):
            for x in range(0, dim_x + 1):
                local_pos = wp.vec3(x * cell_x, y * cell_y, 0.0)
                vertices.append(local_pos)
                if x > 0 and y > 0:
                    v0 = grid_index(x - 1, y - 1, dim_x + 1)
                    v1 = grid_index(x, y - 1, dim_x + 1)
                    v2 = grid_index(x, y, dim_x + 1)
                    v3 = grid_index(x - 1, y, dim_x + 1)
                    if reverse_winding:
                        indices.extend([v0, v1, v2])
                        indices.extend([v0, v2, v3])
                    else:
                        indices.extend([v0, v1, v3])
                        indices.extend([v1, v2, v3])

        start_vertex = len(self.particle_q)

        total_mass = mass * (dim_x + 1) * (dim_x + 1)
        total_area = cell_x * cell_y * dim_x * dim_y
        density = total_mass / total_area

        self.add_cloth_mesh(
            pos=pos,
            rot=rot,
            scale=1.0,
            vel=vel,
            vertices=vertices,
            indices=indices,
            density=density,
            tri_ke=tri_ke,
            tri_ka=tri_ka,
            tri_kd=tri_kd,
            tri_drag=tri_drag,
            tri_lift=tri_lift,
            edge_ke=edge_ke,
            edge_kd=edge_kd,
            add_springs=add_springs,
            spring_ke=spring_ke,
            spring_kd=spring_kd,
            particle_radius=particle_radius,
            color=color,
            opacity=opacity,
            custom_attributes_particles=custom_attributes_particles,
            custom_attributes_triangles=custom_attributes_triangles,
            custom_attributes_edges=custom_attributes_edges,
            label=label,
        )

        vertex_id = 0
        for y in range(dim_y + 1):
            for x in range(dim_x + 1):
                particle_mass = mass
                particle_flag = ParticleFlags.ACTIVE

                if (
                    (x == 0 and fix_left)
                    or (x == dim_x and fix_right)
                    or (y == 0 and fix_bottom)
                    or (y == dim_y and fix_top)
                ):
                    particle_flag = particle_flag & ~ParticleFlags.ACTIVE
                    particle_mass = 0.0

                self.particle_flags[start_vertex + vertex_id] = particle_flag
                self.particle_mass[start_vertex + vertex_id] = particle_mass
                vertex_id = vertex_id + 1

    def add_cloth_mesh(
        self,
        *,
        pos: Vec3,
        rot: Quat,
        scale: float,
        vel: Vec3,
        vertices: list[Vec3],
        indices: list[int],
        density: float,
        tri_ke: float | None = None,
        tri_ka: float | None = None,
        tri_kd: float | None = None,
        tri_drag: float | None = None,
        tri_lift: float | None = None,
        edge_ke: float | None = None,
        edge_kd: float | None = None,
        add_springs: bool = False,
        spring_ke: float | None = None,
        spring_kd: float | None = None,
        particle_radius: float | None = None,
        color: Vec3 | list[Vec3] | np.ndarray | None = None,
        opacity: float | list[float] | np.ndarray | None = None,
        custom_attributes_particles: dict[str, Any] | None = None,
        custom_attributes_edges: dict[str, Any] | None = None,
        custom_attributes_triangles: dict[str, Any] | None = None,
        custom_attributes_springs: dict[str, Any] | None = None,
        validate_mesh: bool = False,
        label: str | None = None,
    ) -> None:
        """Helper to create a cloth model from a regular triangle mesh

        Creates one FEM triangle element and one bending element for every face
        and edge in the input triangle mesh

        Args:
            pos: The position of the cloth in world space
            rot: The orientation of the cloth in world space
            vel: The velocity of the cloth in world space
            vertices: A list of vertex positions
            indices: A list of triangle indices, 3 entries per-face
            density: The density per-area of the mesh
            particle_radius: The particle_radius which controls particle based collisions.
            color: Display color in [0, 1] for the cloth surface. If a single
                RGB value, applied to all triangles. If array-like, RGB values
                are applied per triangle.
            opacity: Display opacity in [0, 1] for the cloth surface. If scalar,
                applied to all triangles. If array-like, values are applied per
                triangle.
            custom_attributes_particles: Dictionary of custom attribute names to values for the particles.
            custom_attributes_edges: Dictionary of custom attribute names to values for the edges.
            custom_attributes_triangles: Dictionary of custom attribute names to values for the triangles.
            custom_attributes_springs: Dictionary of custom attribute names to values for the springs.
            validate_mesh: If True, run quality checks on the input mesh and
                emit warnings for degenerate or sliver triangles and
                extreme interior angles. See
                :func:`newton.utils.validate_triangle_mesh`. (Non-manifold
                edges are reported separately by :class:`MeshAdjacency`,
                which is built unconditionally for the bending-edge
                pipeline.)
            label: Optional name forwarded to
                :func:`newton.utils.validate_triangle_mesh` so a mesh-quality
                warning emitted with ``validate_mesh=True`` can identify this cloth.
                The same name is appended to :attr:`surface_label` for this cloth; if None,
                a generated ``surface_N`` label is used. See :ref:`deformable-objects`.

        Note:
            The mesh should be two-manifold.
        """
        tri_ke = tri_ke if tri_ke is not None else self.default_tri_ke
        tri_ka = tri_ka if tri_ka is not None else self.default_tri_ka
        tri_kd = tri_kd if tri_kd is not None else self.default_tri_kd
        tri_drag = tri_drag if tri_drag is not None else self.default_tri_drag
        tri_lift = tri_lift if tri_lift is not None else self.default_tri_lift
        edge_ke = edge_ke if edge_ke is not None else self.default_edge_ke
        edge_kd = edge_kd if edge_kd is not None else self.default_edge_kd
        spring_ke = spring_ke if spring_ke is not None else self.default_spring_ke
        spring_kd = spring_kd if spring_kd is not None else self.default_spring_kd
        particle_radius = particle_radius if particle_radius is not None else self.default_particle_radius

        if validate_mesh:
            from ..utils.mesh import validate_triangle_mesh  # noqa: PLC0415

            verts_np = np.array(vertices, dtype=float) * scale
            inds_np = np.asarray(indices, dtype=np.intp)
            validate_triangle_mesh(verts_np, inds_np, label=label, stacklevel=3)
            if inds_np.size > 0 and inds_np.size % 3 != 0:
                return

        num_verts = int(len(vertices))
        num_tris = int(len(indices) / 3)

        start_vertex = len(self.particle_q)
        start_tri = len(self.tri_indices)

        # particles
        # for v in vertices:
        #     p = wp.quat_rotate(rot, v * scale) + pos
        #     self.add_particle(p, vel, 0.0, radius=particle_radius)
        vertices_np = np.array(vertices) * scale
        rot_mat_np = np.array(wp.quat_to_matrix(_as_quat(rot)), dtype=np.float32).reshape(3, 3)
        verts_3d_np = np.dot(vertices_np, rot_mat_np.T) + pos
        self.add_particles(
            verts_3d_np.tolist(),
            [vel] * num_verts,
            mass=[0.0] * num_verts,
            radius=[particle_radius] * num_verts,
            custom_attributes=custom_attributes_particles,
        )

        # triangles
        inds = start_vertex + np.array(indices)
        inds = inds.reshape(-1, 3)
        areas = self.add_triangles(
            inds[:, 0],
            inds[:, 1],
            inds[:, 2],
            tri_ke=[tri_ke] * num_tris,
            tri_ka=[tri_ka] * num_tris,
            tri_kd=[tri_kd] * num_tris,
            tri_drag=[tri_drag] * num_tris,
            tri_lift=[tri_lift] * num_tris,
            color=color,
            opacity=opacity,
            custom_attributes=custom_attributes_triangles,
        )
        for t in range(num_tris):
            area = areas[t]

            self.particle_mass[inds[t, 0]] += density * area / 3.0
            self.particle_mass[inds[t, 1]] += density * area / 3.0
            self.particle_mass[inds[t, 2]] += density * area / 3.0

        end_tri = len(self.tri_indices)

        edge_range = self._add_soft_mesh_edges_from_triangles(
            start_tri,
            end_tri,
            edge_ke=edge_ke,
            edge_kd=edge_kd,
            custom_attributes=custom_attributes_edges,
        )
        edge_indices = np.asarray(self.edge_indices[edge_range.start : edge_range.stop], dtype=np.int32)

        if add_springs:
            spring_indices = set()
            for i, j, k, l in edge_indices:
                spring_indices.add((min(k, l), max(k, l)))
                if i != -1:
                    spring_indices.add((min(i, k), max(i, k)))
                    spring_indices.add((min(i, l), max(i, l)))
                if j != -1:
                    spring_indices.add((min(j, k), max(j, k)))
                    spring_indices.add((min(j, l), max(j, l)))
                if i != -1 and j != -1:
                    spring_indices.add((min(i, j), max(i, j)))

            for i, j in spring_indices:
                self.add_spring(i, j, spring_ke, spring_kd, control=0.0, custom_attributes=custom_attributes_springs)

        self._record_surface_deformable_object(
            label,
            (start_vertex, len(self.particle_q)),
            (start_tri, end_tri),
            (edge_range.start, edge_range.stop),
        )

    def add_particle_grid(
        self,
        *,
        pos: Vec3,
        rot: Quat,
        vel: Vec3,
        dim_x: int,
        dim_y: int,
        dim_z: int,
        cell_x: float,
        cell_y: float,
        cell_z: float,
        mass: float,
        jitter: float,
        radius_mean: float | None = None,
        radius_std: float = 0.0,
        flags: list[int] | int | None = None,
        custom_attributes: dict[str, Any] | None = None,
        label: str | None = None,
    ):
        """
        Adds a regular 3D grid of particles to the model.

        This helper function creates a grid of particles arranged in a rectangular lattice,
        with optional random jitter and per-particle radius variation. The grid is defined
        by its dimensions along each axis and the spacing between particles.

        Args:
            pos: The world-space position of the grid origin.
            rot: The rotation to apply to the grid (as a quaternion).
            vel: The initial velocity to assign to each particle.
            dim_x: Number of particles along the X axis.
            dim_y: Number of particles along the Y axis.
            dim_z: Number of particles along the Z axis.
            cell_x: Spacing between particles along the X axis.
            cell_y: Spacing between particles along the Y axis.
            cell_z: Spacing between particles along the Z axis.
            mass: Mass to assign to each particle.
            jitter: Maximum random offset to apply to each particle position.
            radius_mean: Mean radius for particles. If None, uses the builder's default.
            radius_std: Standard deviation for particle radii. If > 0, radii are sampled from a normal distribution.
            flags: Flags to assign to each particle. If None, uses the builder's default.
            custom_attributes: Dictionary of custom attribute names to values for the particles.
            label: Optional name appended to :attr:`point_set_label` for this grid; if None,
                a generated ``point_set_N`` label is used. See :ref:`deformable-objects`.

                .. experimental::

                   Point-set recording may change without notice.

        Returns:
            Nothing. The builder is updated in place.
        """

        # local grid
        px = np.arange(dim_x) * cell_x
        py = np.arange(dim_y) * cell_y
        pz = np.arange(dim_z) * cell_z
        points = np.stack(np.meshgrid(px, py, pz)).reshape(3, -1).T

        # apply transform to points
        rot_mat = wp.quat_to_matrix(_as_quat(rot))
        points = points @ np.array(rot_mat).reshape(3, 3).T + np.array(pos)
        velocity = np.broadcast_to(np.array(vel).reshape(1, 3), points.shape)

        # add jitter
        rng = np.random.default_rng(42 + len(self.particle_q))
        points += (rng.random(points.shape) - 0.5) * jitter

        if radius_mean is None:
            radius_mean = self.default_particle_radius

        radii = np.full(points.shape[0], fill_value=radius_mean)
        if radius_std > 0.0:
            radii += rng.standard_normal(radii.shape) * radius_std

        masses = [mass] * points.shape[0]
        if flags is not None:
            flags = [flags] * points.shape[0]

        # Broadcast scalar custom attribute values to all particles
        num_particles = points.shape[0]
        broadcast_custom_attrs = None
        if custom_attributes:
            broadcast_custom_attrs = {}
            for key, value in custom_attributes.items():
                # Check if value is a sequence (but not string/bytes) or numpy array
                is_array = isinstance(value, np.ndarray)
                is_sequence = isinstance(value, Sequence) and not isinstance(value, (str, bytes))

                if is_array or is_sequence:
                    # Value is already a sequence/array - validate length
                    if len(value) != num_particles:
                        raise ValueError(
                            f"Custom attribute '{key}' has {len(value)} values but {num_particles} particles in grid"
                        )
                    broadcast_custom_attrs[key] = list(value) if is_array else value
                else:
                    # Scalar value - broadcast to all particles
                    broadcast_custom_attrs[key] = [value] * num_particles

        particle_start = self.particle_count
        self.add_particles(
            pos=points.tolist(),
            vel=velocity.tolist(),
            mass=masses,
            radius=radii.tolist(),
            flags=flags,
            custom_attributes=broadcast_custom_attrs,
        )
        self._record_point_set_deformable_object(label, (particle_start, self.particle_count))

    def add_soft_grid(
        self,
        *,
        pos: Vec3,
        rot: Quat,
        vel: Vec3,
        dim_x: int,
        dim_y: int,
        dim_z: int,
        cell_x: float,
        cell_y: float,
        cell_z: float,
        density: float,
        k_mu: float,
        k_lambda: float,
        k_damp: float,
        fix_left: bool = False,
        fix_right: bool = False,
        fix_top: bool = False,
        fix_bottom: bool = False,
        tri_ke: float = 0.0,
        tri_ka: float = 0.0,
        tri_kd: float = 0.0,
        tri_drag: float = 0.0,
        tri_lift: float = 0.0,
        add_surface_mesh_edges: bool = True,
        edge_ke: float = 0.0,
        edge_kd: float = 0.0,
        particle_radius: float | None = None,
        color: Vec3 | list[Vec3] | np.ndarray | None = None,
        opacity: float | list[float] | np.ndarray | None = None,
        label: str | None = None,
    ) -> None:
        """Helper to create a rectangular tetrahedral FEM grid

        Creates a regular grid of FEM tetrahedra and surface triangles. Useful for example
        to create beams and sheets. Each hexahedral cell is decomposed into 5
        tetrahedral elements.

        Args:
            pos: The position of the solid in world space
            rot: The orientation of the solid in world space
            vel: The velocity of the solid in world space
            dim_x: The number of rectangular cells along the x-axis
            dim_y: The number of rectangular cells along the y-axis
            dim_z: The number of rectangular cells along the z-axis
            cell_x: The width of each cell in the x-direction
            cell_y: The width of each cell in the y-direction
            cell_z: The width of each cell in the z-direction
            density: The density of each particle
            k_mu: The first elastic Lame parameter
            k_lambda: The second elastic Lame parameter
            k_damp: The viscous damping coefficient [Pa·s].
            fix_left: Fix the left-most edge of particles in place (zero mass)
            fix_right: Fix the right-most edge of particles in place (zero mass)
            fix_top: Fix the top-most edge of particles in place (zero mass)
            fix_bottom: Fix the bottom-most edge of particles in place (zero mass)
            tri_ke: Stiffness for surface mesh triangles. Defaults to 0.0.
            tri_ka: Area stiffness for surface mesh triangles. Defaults to 0.0.
            tri_kd: Damping for surface mesh triangles. Defaults to 0.0.
            tri_drag: Drag coefficient for surface mesh triangles. Defaults to 0.0.
            tri_lift: Lift coefficient for surface mesh triangles. Defaults to 0.0.
            add_surface_mesh_edges: Whether to create zero-stiffness bending edges on the
                generated surface mesh. These edges improve collision robustness for VBD solver. Defaults to True.
            edge_ke: Bending edge stiffness used when ``add_surface_mesh_edges`` is True. Defaults to 0.0.
            edge_kd: Bending edge damping used when ``add_surface_mesh_edges`` is True. Defaults to 0.0.
            particle_radius: particle's contact radius (controls rigidbody-particle contact distance)
            color: Display color in [0, 1] for the generated surface mesh. If a
                single RGB value, applied to all triangles. If array-like, RGB
                values are applied per triangle.
            opacity: Display opacity in [0, 1] for the generated surface mesh.
                If scalar, applied to all triangles. If array-like, values are
                applied per triangle.
            label: Optional name appended to :attr:`volume_label` for this soft body.
                If None, a generated ``volume_N`` label is used. Currently unused by mesh-quality diagnostics
                because the generated grid is degenerate-free by construction. See
                :ref:`deformable-objects`.

        Note:
            The generated surface triangles and optional edges are for collision purposes.
            Their stiffness and damping values default to zero so they do not introduce additional
            elastic forces. Set the triangle stiffness parameters above to non-zero values if you
            want the surface to behave like a thin skin.
        """
        start_vertex = len(self.particle_q)
        start_tet = self.tet_count

        mass = cell_x * cell_y * cell_z * density
        pos = _as_vec3(pos)
        rot = _as_quat(rot)

        for z in range(dim_z + 1):
            for y in range(dim_y + 1):
                for x in range(dim_x + 1):
                    v = wp.vec3(x * cell_x, y * cell_y, z * cell_z)
                    m = mass

                    if fix_left and x == 0:
                        m = 0.0

                    if fix_right and x == dim_x:
                        m = 0.0

                    if fix_top and y == dim_y:
                        m = 0.0

                    if fix_bottom and y == 0:
                        m = 0.0

                    p = wp.quat_rotate(rot, v) + pos

                    self.add_particle(p, vel, m, radius=particle_radius)

        # dict of open faces
        faces = {}

        def add_face(i: int, j: int, k: int):
            key = tuple(sorted((i, j, k)))

            if key not in faces:
                faces[key] = (i, j, k)
            else:
                del faces[key]

        def add_tet(i: int, j: int, k: int, l: int):
            self.add_tetrahedron(i, j, k, l, k_mu=k_mu, k_lambda=k_lambda, k_damp=k_damp)

            add_face(i, k, j)
            add_face(j, k, l)
            add_face(i, j, l)
            add_face(i, l, k)

        def grid_index(x, y, z):
            return (dim_x + 1) * (dim_y + 1) * z + (dim_x + 1) * y + x

        for z in range(dim_z):
            for y in range(dim_y):
                for x in range(dim_x):
                    v0 = grid_index(x, y, z) + start_vertex
                    v1 = grid_index(x + 1, y, z) + start_vertex
                    v2 = grid_index(x + 1, y, z + 1) + start_vertex
                    v3 = grid_index(x, y, z + 1) + start_vertex
                    v4 = grid_index(x, y + 1, z) + start_vertex
                    v5 = grid_index(x + 1, y + 1, z) + start_vertex
                    v6 = grid_index(x + 1, y + 1, z + 1) + start_vertex
                    v7 = grid_index(x, y + 1, z + 1) + start_vertex

                    if (x & 1) ^ (y & 1) ^ (z & 1):
                        add_tet(v0, v1, v4, v3)
                        add_tet(v2, v3, v6, v1)
                        add_tet(v5, v4, v1, v6)
                        add_tet(v7, v6, v3, v4)
                        add_tet(v4, v1, v6, v3)

                    else:
                        add_tet(v1, v2, v5, v0)
                        add_tet(v3, v0, v7, v2)
                        add_tet(v4, v7, v0, v5)
                        add_tet(v6, v5, v2, v7)
                        add_tet(v5, v2, v7, v0)

        # add surface triangles
        start_tri = len(self.tri_indices)
        surface_colors = _broadcast_triangle_colors(color, len(faces), self._DEFAULT_TRI_COLOR)
        surface_opacities = _broadcast_triangle_opacities(opacity, len(faces))
        for face_index, v in enumerate(faces.values()):
            self.add_triangle(
                v[0],
                v[1],
                v[2],
                tri_ke=tri_ke,
                tri_ka=tri_ka,
                tri_kd=tri_kd,
                tri_drag=tri_drag,
                tri_lift=tri_lift,
                color=surface_colors[face_index],
                opacity=surface_opacities[face_index],
            )
        end_tri = len(self.tri_indices)

        if add_surface_mesh_edges:
            # add surface mesh edges (for collision)
            if end_tri > start_tri:
                self._add_soft_mesh_edges_from_triangles(start_tri, end_tri, edge_ke=edge_ke, edge_kd=edge_kd)

        self._record_volume_deformable_object(label, (start_vertex, len(self.particle_q)), (start_tet, self.tet_count))

    def add_soft_mesh(
        self,
        *,
        pos: Vec3,
        rot: Quat,
        scale: float,
        vel: Vec3,
        mesh: TetMesh | None = None,
        vertices: list[Vec3] | None = None,
        indices: list[int] | None = None,
        density: float | None = None,
        k_mu: float | np.ndarray | None = None,
        k_lambda: float | np.ndarray | None = None,
        k_damp: float | np.ndarray | None = None,
        tri_ke: float = 0.0,
        tri_ka: float = 0.0,
        tri_kd: float = 0.0,
        tri_drag: float = 0.0,
        tri_lift: float = 0.0,
        add_surface_mesh_edges: bool = True,
        edge_ke: float = 0.0,
        edge_kd: float = 0.0,
        particle_radius: float | None = None,
        color: Vec3 | list[Vec3] | np.ndarray | None = None,
        opacity: float | list[float] | np.ndarray | None = None,
        validate_mesh: bool = False,
        label: str | None = None,
    ) -> None:
        """Helper to create a tetrahedral model from an input tetrahedral mesh.

        Can be called with either a :class:`~newton.TetMesh` object or raw
        ``vertices``/``indices`` arrays. When both are provided, explicit
        parameters override the values from the TetMesh.

        Args:
            pos: The position of the solid in world space.
            rot: The orientation of the solid in world space.
            scale: Uniform scale applied to vertex positions.
            vel: The velocity of the solid in world space.
            mesh: A :class:`~newton.TetMesh` object. When provided, its
                vertices, indices, material arrays, density, and pre-computed
                surface triangles are used directly.
            vertices: A list of vertex positions, array of 3D points.
                Required if ``mesh`` is not provided.
            indices: A list of tetrahedron indices, 4 entries per-element,
                flattened array. Required if ``mesh`` is not provided.
            density: The density [kg/m^3] of the mesh. Overrides ``mesh.density``
                if both are provided.
            k_mu: The first elastic Lame parameter [Pa]. Scalar or per-element
                array. Overrides ``mesh.k_mu`` if both are provided.
            k_lambda: The second elastic Lame parameter [Pa]. Scalar or
                per-element array. Overrides ``mesh.k_lambda`` if both are
                provided.
            k_damp: The viscous damping coefficient [Pa·s]. Scalar or per-element array.
                Overrides ``mesh.k_damp`` if both are provided.
            tri_ke: Stiffness for surface mesh triangles. Defaults to 0.0.
            tri_ka: Area stiffness for surface mesh triangles. Defaults to 0.0.
            tri_kd: Damping for surface mesh triangles. Defaults to 0.0.
            tri_drag: Drag coefficient for surface mesh triangles. Defaults to 0.0.
            tri_lift: Lift coefficient for surface mesh triangles. Defaults to 0.0.
            add_surface_mesh_edges: Whether to create zero-stiffness bending edges on the
                generated surface mesh. These edges improve collision robustness for VBD solver. Defaults to True.
            edge_ke: Bending edge stiffness used when ``add_surface_mesh_edges`` is True. Defaults to 0.0.
            edge_kd: Bending edge damping used when ``add_surface_mesh_edges`` is True. Defaults to 0.0.
            particle_radius: particle's contact radius (controls rigidbody-particle contact distance).
            color: Display color in [0, 1] for the generated surface mesh. If a
                single RGB value, applied to all triangles. If array-like, RGB
                values are applied per triangle.
            opacity: Display opacity in [0, 1] for the generated surface mesh.
                If scalar, applied to all triangles. If array-like, values are
                applied per triangle.
            validate_mesh: If True, check for inverted or small-volume
                tetrahedra, sliver tetrahedra, and non-manifold faces, and
                emit warnings. See :func:`newton.utils.validate_tet_mesh`.
            label: Optional name forwarded to
                :func:`newton.utils.validate_tet_mesh` so a mesh-quality warning emitted with
                ``validate_mesh=True`` can identify this soft body. The same name is appended to
                :attr:`volume_label`; if None, a generated ``volume_N`` label is used.
                See :ref:`deformable-objects`.

        Note:
            **Parameter resolution order:** explicit argument > :class:`~newton.TetMesh`
            attribute > builder default (:attr:`default_tet_density`,
            :attr:`default_tet_k_mu`, :attr:`default_tet_k_lambda`,
            :attr:`default_tet_k_damp`).

            The generated surface triangles and optional edges are for collision purposes.
            Their stiffness and damping values default to zero so they do not introduce additional
            elastic forces. Set the stiffness parameters above to non-zero values if you
            want the surface to behave like a thin skin.
        """
        from ..geometry.types import TetMesh  # noqa: PLC0415

        # Resolve parameters: explicit args > mesh attributes > error
        if mesh is not None:
            if not isinstance(mesh, TetMesh):
                raise TypeError(f"mesh must be a TetMesh, got {type(mesh).__name__}")
            if vertices is None:
                vertices = mesh.vertices
            if indices is None:
                indices = mesh.tet_indices
            if density is None:
                density = mesh.density
            if k_mu is None:
                k_mu = mesh.k_mu
            if k_lambda is None:
                k_lambda = mesh.k_lambda
            if k_damp is None:
                k_damp = mesh.k_damp

        if vertices is None or indices is None:
            raise ValueError("Either 'mesh' or both 'vertices' and 'indices' must be provided.")

        if validate_mesh:
            from ..utils.mesh import validate_tet_mesh  # noqa: PLC0415

            verts_np = np.array(vertices, dtype=float) * scale
            inds_np = np.asarray(indices, dtype=np.intp)
            validate_tet_mesh(verts_np, inds_np, label=label, stacklevel=3)
            if inds_np.size > 0 and inds_np.size % 4 != 0:
                return

        if density is None:
            density = self.default_tet_density
        if k_mu is None:
            k_mu = self.default_tet_k_mu
        if k_lambda is None:
            k_lambda = self.default_tet_k_lambda
        if k_damp is None:
            k_damp = self.default_tet_k_damp

        num_tets = int(len(indices) / 4)
        k_mu_arr = np.broadcast_to(np.asarray(k_mu, dtype=np.float32).flatten(), num_tets)
        k_lambda_arr = np.broadcast_to(np.asarray(k_lambda, dtype=np.float32).flatten(), num_tets)
        k_damp_arr = np.broadcast_to(np.asarray(k_damp, dtype=np.float32).flatten(), num_tets)

        # Extract custom attributes grouped by frequency, validating against builder registry
        particle_custom: dict[str, np.ndarray] = {}
        tet_custom: dict[str, np.ndarray] = {}
        tri_custom: dict[str, np.ndarray] = {}
        if mesh is not None and mesh.custom_attributes:
            for attr_name, (arr, freq) in mesh.custom_attributes.items():
                registered = self.custom_attributes.get(attr_name)
                if registered is None:
                    raise ValueError(
                        f"TetMesh custom attribute '{attr_name}' is not registered in ModelBuilder. "
                        f"Register it first via add_custom_attribute()."
                    )
                if registered.frequency != freq:
                    raise ValueError(
                        f"Frequency mismatch for custom attribute '{attr_name}': TetMesh has "
                        f"{Model.AttributeFrequency(freq).name} but ModelBuilder expects "
                        f"{registered.frequency.name}."
                    )
                if freq == Model.AttributeFrequency.PARTICLE:
                    particle_custom[attr_name] = arr
                elif freq == Model.AttributeFrequency.TETRAHEDRON:
                    tet_custom[attr_name] = arr
                elif freq == Model.AttributeFrequency.TRIANGLE:
                    tri_custom[attr_name] = arr

        start_vertex = len(self.particle_q)
        start_tet = self.tet_count

        pos = _as_vec3(pos)
        rot = _as_quat(rot)
        # add particles
        for vi, v in enumerate(vertices):
            p = wp.quat_rotate(rot, wp.vec3(v[0], v[1], v[2]) * scale) + pos

            p_custom = {k: arr[vi] for k, arr in particle_custom.items()} if particle_custom else None
            self.add_particle(p, vel, 0.0, radius=particle_radius, custom_attributes=p_custom)

        # add tetrahedra
        for t in range(num_tets):
            v0 = start_vertex + indices[t * 4 + 0]
            v1 = start_vertex + indices[t * 4 + 1]
            v2 = start_vertex + indices[t * 4 + 2]
            v3 = start_vertex + indices[t * 4 + 3]

            t_custom = {k: arr[t] for k, arr in tet_custom.items()} if tet_custom else None
            volume = self.add_tetrahedron(
                v0,
                v1,
                v2,
                v3,
                k_mu=float(k_mu_arr[t]),
                k_lambda=float(k_lambda_arr[t]),
                k_damp=float(k_damp_arr[t]),
                custom_attributes=t_custom,
            )

            # distribute volume fraction to particles
            if volume > 0.0:
                self.particle_mass[v0] += density * volume / 4.0
                self.particle_mass[v1] += density * volume / 4.0
                self.particle_mass[v2] += density * volume / 4.0
                self.particle_mass[v3] += density * volume / 4.0

        # Compute surface triangles — reuse pre-computed result from TetMesh
        # only when the caller did not override the indices.
        if mesh is not None and indices is mesh.tet_indices and len(mesh.surface_tri_indices) > 0:
            surface_tri_indices = mesh.surface_tri_indices
        else:
            surface_tri_indices = TetMesh.compute_surface_triangles(indices)

        # add surface triangles
        start_tri = len(self.tri_indices)
        surf = surface_tri_indices.reshape(-1, 3)
        surface_colors = _broadcast_triangle_colors(color, len(surf), self._DEFAULT_TRI_COLOR)
        surface_opacities = _broadcast_triangle_opacities(opacity, len(surf))
        for ti, tri in enumerate(surf):
            tr_custom = {k: arr[ti] for k, arr in tri_custom.items()} if tri_custom else None
            self.add_triangle(
                start_vertex + int(tri[0]),
                start_vertex + int(tri[1]),
                start_vertex + int(tri[2]),
                tri_ke=tri_ke,
                tri_ka=tri_ka,
                tri_kd=tri_kd,
                tri_drag=tri_drag,
                tri_lift=tri_lift,
                color=surface_colors[ti],
                opacity=surface_opacities[ti],
                custom_attributes=tr_custom,
            )
        end_tri = len(self.tri_indices)

        if add_surface_mesh_edges:
            # add surface mesh edges (for collision)
            if end_tri > start_tri:
                self._add_soft_mesh_edges_from_triangles(start_tri, end_tri, edge_ke=edge_ke, edge_kd=edge_kd)

        self._record_volume_deformable_object(label, (start_vertex, len(self.particle_q)), (start_tet, self.tet_count))

    # incrementally updates rigid body mass with additional mass and inertia expressed at a local to the body
    def _update_body_mass(self, i: int, m: float, inertia: Mat33, p: Vec3, q: Quat):
        if i == -1:
            return

        # find new COM
        new_mass = self.body_mass[i] + m

        if new_mass == 0.0:  # no mass
            return

        new_com = (self.body_com[i] * self.body_mass[i] + p * m) / new_mass

        # shift inertia to new COM
        com_offset = new_com - self.body_com[i]
        shape_offset = new_com - p

        new_inertia = transform_inertia(
            self.body_mass[i], self.body_inertia[i], com_offset, wp.quat_identity()
        ) + transform_inertia(m, inertia, shape_offset, q)

        self.body_mass[i] = new_mass
        self.body_inertia[i] = new_inertia
        self.body_com[i] = new_com

        if new_mass > 0.0:
            self.body_inv_mass[i] = 1.0 / new_mass
        else:
            self.body_inv_mass[i] = 0.0

        if any(x for x in new_inertia):
            self.body_inv_inertia[i] = _inverse_inertia(new_inertia)
        else:
            self.body_inv_inertia[i] = new_inertia

    def _validate_parent_body(self, parent_body: int, child: int) -> None:
        """
        Validate that parent_body is a valid body index.

        Args:
            parent_body: The parent body index to validate (-1 for world is OK).
            child: The child body index (to check for self-reference).

        Raises:
            ValueError: If validation fails.
        """
        if parent_body == -1:
            return  # -1 is valid (world reference)

        # Check bounds
        if parent_body < -1:
            raise ValueError(f"Invalid parent_body index: {parent_body}. Must be >= -1 (use -1 for world).")

        if parent_body >= len(self.body_mass):
            raise ValueError(
                f"Invalid parent_body index: {parent_body}. "
                f"Body index out of bounds (model has {len(self.body_mass)} bodies)."
            )

        # Check self-reference
        if parent_body == child:
            raise ValueError(f"Cannot attach body {child} to itself (parent_body == child).")

        # Validate body has positive mass (optional warning)
        if self.body_mass[parent_body] <= 0.0:
            warnings.warn(
                f"parent_body {parent_body} has zero or negative mass ({self.body_mass[parent_body]}). "
                f"This may cause unexpected behavior.",
                NewtonWarning,
                stacklevel=3,
            )

    def _validate_kinematic_joint_attachment(self, child: int, parent: int) -> None:
        """Validate that kinematic bodies only attach to the world."""
        if parent == -1 or not (int(self.body_flags[child]) & int(BodyFlags.KINEMATIC)):
            return

        child_label = self.body_label[child]
        parent_label = self.body_label[parent]
        raise ValueError(
            f"Body {child} ('{child_label}') is kinematic but is attached to parent body {parent} "
            f"('{parent_label}'). Only root bodies (whose joint parent is the world) can be kinematic."
        )

    def _validate_kinematic_articulation_joints(self, joint_indices: Iterable[int]) -> None:
        """Validate that all kinematic joints in an articulation are rooted at the world."""
        for joint_idx in joint_indices:
            self._validate_kinematic_joint_attachment(self.joint_child[joint_idx], self.joint_parent[joint_idx])

    def _find_articulation_for_body(self, body_id: int) -> int | None:
        """
        Find which articulation (if any) contains the given body.

        A body "belongs to" the articulation where it appears as a child in a joint.
        If a body is only a parent (e.g., root body of an articulation), it belongs
        to the articulation of its child joints.

        Args:
            body_id: The body index to search for.

        Returns:
            The articulation index if found, or ``None`` if the body is not in any articulation.

        Algorithm:
            1. Priority 1: Find articulation where body is a child (most common case)
               - A body can only be a child in ONE joint (tree structure)
               - This uniquely identifies the body's home articulation
            2. Priority 2: Find articulation where body is a parent (for root bodies)
               - Root bodies are parents but not children
               - If parent in multiple articulations, returns the first found
               - This should be rare; most bodies are children in exactly one articulation

        Note:
            In valid tree structures, a body should be a child in at most one joint,
            making this lookup deterministic. Bodies that are only parents (root bodies)
            may appear in multiple articulations; in such cases, the first articulation
            found is returned.
        """
        # Priority 1: Check if body is a child in any joint
        # A body should be a child in at most ONE joint (tree structure)
        for joint_idx in range(len(self.joint_child)):
            if self.joint_child[joint_idx] == body_id:
                art_id = self.joint_articulation[joint_idx]
                if art_id >= 0:  # -1 means no articulation
                    return art_id  # Body found as child - this is its home articulation

        # Priority 2: If not found as child, check if body is a parent in any joint
        # This handles root bodies that are parents but not children
        parent_articulations = []
        for joint_idx in range(len(self.joint_parent)):
            if self.joint_parent[joint_idx] == body_id:
                art_id = self.joint_articulation[joint_idx]
                if art_id >= 0 and art_id not in parent_articulations:
                    parent_articulations.append(art_id)

        # Use first articulation found, but warn if multiple (shouldn't happen in valid trees)
        if parent_articulations:
            result = parent_articulations[0]
            if len(parent_articulations) > 1:
                warnings.warn(
                    f"Body {body_id} is a parent in multiple articulations {parent_articulations}. "
                    f"Using articulation {result}. This may indicate an unusual model structure.",
                    NewtonWarning,
                    stacklevel=3,
                )
            return result

        return None

    @staticmethod
    def _validate_base_joint_params(floating: bool | None, base_joint: dict | None, parent: int) -> None:
        """
        Validate floating and base_joint parameter combinations.

        This is a shared validation function used by all importers (MJCF, URDF, USD)
        to ensure consistent parameter validation.

        Args:
            floating: The floating parameter value (True, False, or None).
            base_joint: Dict with joint parameters (or None).
            parent: The parent body index (-1 for world, >= 0 for a body).

        Raises:
            ValueError: If parameter combinations are invalid:
                - Both floating and base_joint are specified (mutually exclusive)
                - floating=True with parent != -1 (FREE joints require world frame)
                - base_joint dict contains conflicting keys like 'parent', 'child', etc.
        """
        if floating is not None and base_joint is not None:
            raise ValueError(
                f"Cannot specify both 'floating' and 'base_joint' parameters. "
                f"These are mutually exclusive ways to control root attachment:\n"
                f"  - Use 'floating' for simple FREE/FIXED joints\n"
                f"  - Use 'base_joint' dict for custom joint parameters\n"
                f"Current values: floating={floating}, base_joint={{dict}}"
            )

        if floating is True and parent != -1:
            raise ValueError(
                f"Cannot create FREE joint when parent_body={parent} (not world). "
                f"FREE joints must connect to world frame (parent_body=-1).\n"
                f"Did you mean:\n"
                f"  - Use floating=False to create FIXED joint to parent\n"
                f"  - Use base_joint dict with D6 joint parameters for 6-DOF mobility attached to parent"
            )

        # Validate base_joint dict doesn't contain conflicting keys
        if base_joint is not None:
            conflicting_keys = set(base_joint.keys()) & {"parent", "child", "parent_xform", "child_xform"}
            if conflicting_keys:
                raise ValueError(
                    f"base_joint dict cannot specify {conflicting_keys}. "
                    f"These parameters are automatically set based on parent_body and attachment:\n"
                    f"  - 'parent' is set from parent_body parameter (currently {parent})\n"
                    f"  - 'child' is set to the imported root body\n"
                    f"  - 'parent_xform' and 'child_xform' are set from xform parameter\n"
                    f"Please remove {conflicting_keys} from the base_joint dict and use the "
                    f"parent_body argument instead."
                )

    def _check_sequential_composition(self, parent_body: int) -> int | None:
        """
        Check if attaching to parent_body is sequential (most recent articulation).

        Args:
            parent_body: The parent body index to check.

        Returns:
            The parent articulation ID, or None if parent_body is world (-1) or not in an articulation.

        Raises:
            ValueError: If attempting to attach to a non-sequential articulation.
        """
        if parent_body == -1:
            return None

        parent_articulation = self._find_articulation_for_body(parent_body)
        if parent_articulation is None:
            return None

        num_articulations = len(self.articulation_start)
        is_sequential = parent_articulation == num_articulations - 1

        if is_sequential:
            return parent_articulation
        else:
            body_name = self.body_label[parent_body] if parent_body < len(self.body_label) else f"#{parent_body}"
            raise ValueError(
                f"Cannot attach to parent_body {body_name} in articulation #{parent_articulation} "
                f"(most recent is #{num_articulations - 1}). "
                f"Attach to the most recently added articulation or build in order."
            )

    def _finalize_imported_articulation(
        self,
        joint_indices: list[int],
        parent_body: int,
        articulation_label: str | None = None,
        custom_attributes: dict | None = None,
    ) -> None:
        """
        Attach imported joints to parent articulation or create a new articulation.

        This helper method encapsulates the common logic used by all importers (MJCF, URDF, USD)
        for handling articulation creation after importing a model.

        Args:
            joint_indices: List of joint indices from the imported model.
            parent_body: The parent body index (-1 for world, or a body index for hierarchical composition).
            articulation_label: Optional label for the articulation (e.g., model name).
            custom_attributes: Optional custom attributes for the articulation.

        Note:
            - If parent_body != -1 and it belongs to an articulation, the imported joints are added
              to the parent's articulation (only works for sequential composition).
            - If parent_body != -1 but is not in any articulation, raises ValueError.
            - If parent_body == -1, a new articulation is created.
            - If joint_indices is empty, does nothing.

        Raises:
            ValueError: If parent_body is specified but not part of any articulation.
        """
        if not joint_indices:
            return

        if parent_body != -1:
            # Check if attachment is sequential
            parent_articulation = self._check_sequential_composition(parent_body=parent_body)

            if parent_articulation is not None:
                self._validate_kinematic_articulation_joints(joint_indices)
                old_end = self.articulation_end[parent_articulation]
                new_end = max(old_end, max(joint_indices) + 1)
                imported_joints = set(joint_indices)
                for joint_idx in range(old_end, new_end):
                    if joint_idx not in imported_joints:
                        joint_name = (
                            self.joint_label[joint_idx] if joint_idx < len(self.joint_label) else f"#{joint_idx}"
                        )
                        owner = self.joint_articulation[joint_idx]
                        kind = "loop-closing joint" if owner == -1 else f"joint owned by articulation #{owner}"
                        raise ValueError(
                            f"Cannot attach imported joints to articulation #{parent_articulation}: "
                            f"{kind} '{joint_name}' at index {joint_idx} lies between the existing "
                            "regular joints and the imported joints."
                        )
                # Mark all new joints as belonging to the parent's articulation
                for joint_idx in joint_indices:
                    self.joint_articulation[joint_idx] = parent_articulation
                self.articulation_end[parent_articulation] = new_end
            else:
                # Parent body exists but is not in any articulation - this is an error
                # because user explicitly specified parent_body but it can't be used
                body_name = self.body_label[parent_body] if parent_body < len(self.body_label) else f"#{parent_body}"
                raise ValueError(
                    f"Cannot attach to parent_body '{body_name}': body is not part of any articulation. "
                    f"Only bodies within articulations can be used as parent_body. "
                    f"To create an independent articulation, use parent_body=-1 (default)."
                )
        else:
            # No parent_body specified, create a new articulation
            self.add_articulation(
                joints=joint_indices,
                label=articulation_label,
                custom_attributes=custom_attributes,
            )

    def _add_base_joint(
        self,
        child: int,
        floating: bool | None = None,
        base_joint: dict | None = None,
        label: str | None = None,
        parent_xform: Transform | None = None,
        child_xform: Transform | None = None,
        parent: int = -1,
    ) -> int:
        """
        Internal helper for importers to create base joints.

        This method is used by importers (URDF, MJCF, USD) to attach imported bodies
        to the world or to a parent body with the appropriate joint type.

        Args:
            child: The body index to connect.
            floating: If None (default), behavior depends on format-specific defaults.
                If True, creates a FREE joint (only valid when ``parent == -1``).
                If False, always creates a fixed joint.
            base_joint: Dict with joint parameters passed to :meth:`add_joint`.
                Cannot be specified together with ``floating``.
            label: A unique label for the joint.
            parent_xform: The transform of the joint in the parent frame.
                If None, defaults to ``body_q[child]`` when parent is world (-1),
                or identity when parent is another body.
            child_xform: The transform of the joint in the child frame.
                If None, defaults to identity transform.
            parent: The index of the parent body. Use -1 (default) to connect to world.

        Returns:
            The index of the created joint.

        Raises:
            ValueError: If both ``floating`` and ``base_joint`` are specified,
                or if ``floating=True`` with ``parent != -1``, or if parent body
                is not part of any articulation.
        """
        # Validate parameter combinations
        self._validate_base_joint_params(floating, base_joint, parent)
        self._validate_parent_body(parent, child)

        # Validate that parent body is in an articulation (if not world)
        if parent != -1:
            parent_articulation = self._find_articulation_for_body(parent)
            if parent_articulation is None:
                body_name = self.body_label[parent] if parent < len(self.body_label) else f"#{parent}"
                raise ValueError(
                    f"Cannot attach to parent_body '{body_name}': body is not part of any articulation. "
                    f"Only bodies within articulations can be used as parent_body. "
                    f"To create an independent articulation, use parent_body=-1 (default)."
                )

        # Determine transforms
        if parent_xform is None:
            parent_xform = self.body_q[child] if parent == -1 else wp.transform_identity()
        if child_xform is None:
            child_xform = wp.transform_identity()

        # Create joint based on parameters
        if base_joint is not None:
            # Use custom joint parameters from dict
            joint_params = base_joint.copy()
            joint_params["parent"] = parent
            joint_params["child"] = child
            joint_params["parent_xform"] = parent_xform
            joint_params["child_xform"] = child_xform
            if "label" not in joint_params and label is not None:
                joint_params["label"] = label
            return self.add_joint(**joint_params)
        elif floating is True or (floating is None and parent == -1):
            # FREE joint (floating=True always requires parent==-1, validated above)
            # Note: We don't pass parent_xform here because add_joint_free initializes joint_q from body_q[child]
            # and the caller (e.g., URDF importer) will set the correct joint_q values afterward
            return self.add_joint_free(child, label=label)
        else:
            # FIXED joint (floating=False or floating=None with parent body)
            return self.add_joint_fixed(parent, child, parent_xform=parent_xform, child_xform=child_xform, label=label)

    def set_coloring(self, particle_color_groups: Iterable[Iterable[int] | np.ndarray]) -> None:
        """
        Sets coloring information with user-provided coloring.

        Args:
            particle_color_groups: A list of list or `np.array` with `dtype`=`int`. The length of the list is the number of colors
                and each list or `np.array` contains the indices of vertices with this color.
        """
        particle_color_groups = [
            color_group if isinstance(color_group, np.ndarray) else np.array(color_group)
            for color_group in particle_color_groups
        ]
        self.particle_color_groups = particle_color_groups

    def color(
        self,
        include_bending: bool = False,
        balance_colors: bool = True,
        target_max_min_color_ratio: float = 1.1,
        coloring_algorithm: ColoringAlgorithm = ColoringAlgorithm.MCS,
    ) -> None:
        """
        Runs coloring algorithm to generate coloring information.

        This populates both :attr:`particle_color_groups` (for particles) and
        :attr:`body_color_groups` (for rigid bodies) on the builder, which are
        consumed by :class:`newton.solvers.SolverVBD`.

        Call :meth:`color` (or :meth:`set_coloring`) before
        :meth:`finalize <ModelBuilder.finalize>` when using
        :class:`newton.solvers.SolverVBD`; :meth:`finalize <ModelBuilder.finalize>` does not
        implicitly color the model.

        Args:
            include_bending: Whether to include bending edges in the coloring graph. Set to `True` if your
                model contains bending edges (added via :meth:`add_edge`) that participate in bending constraints.
                When enabled, the coloring graph includes connections between opposite vertices of each edge (o1-o2),
                ensuring proper dependency handling for parallel bending computations. Leave as `False` if your model
                has no bending edges or if bending edges should not affect the coloring.
            balance_colors: Whether to apply the color balancing algorithm to balance the size of each color
            target_max_min_color_ratio: the color balancing algorithm will stop when the ratio between the largest color and
                the smallest color reaches this value
            coloring_algorithm: Coloring algorithm to use. `ColoringAlgorithm.MCS` uses
                maximum cardinality search (MCS), while `ColoringAlgorithm.GREEDY` uses
                degree-ordered greedy coloring. The MCS algorithm typically generates 30% to
                50% fewer colors compared to the ordered greedy algorithm, while maintaining
                the same linear complexity. Although MCS has a constant overhead that makes
                it about twice as slow as the greedy algorithm, it produces significantly
                better coloring results. We recommend using MCS, especially if coloring is
                only part of preprocessing.

        Note:

            References to the coloring algorithm:

            MCS: Pereira, F. M. Q., & Palsberg, J. (2005, November). Register allocation via coloring of chordal graphs. In Asian Symposium on Programming Languages and Systems (pp. 315-329). Berlin, Heidelberg: Springer Berlin Heidelberg.

            Ordered Greedy: Ton-That, Q. M., Kry, P. G., & Andrews, S. (2023). Parallel block Neo-Hookean XPBD using graph clustering. Computers & Graphics, 110, 1-10.

        """
        if self.particle_count != 0:
            tri_indices = np.array(self.tri_indices, dtype=np.int32) if self.tri_indices else None
            tri_materials = np.array(self.tri_materials)
            tet_indices = np.array(self.tet_indices, dtype=np.int32) if self.tet_indices else None
            tet_materials = np.array(self.tet_materials)

            bending_edge_indices = None
            bending_edge_active_mask = None
            if include_bending and self.edge_indices:
                bending_edge_indices = np.array(self.edge_indices, dtype=np.int32)
                bending_edge_props = np.array(self.edge_bending_properties)
                # Active if either stiffness or damping is non-zero
                bending_edge_active_mask = (bending_edge_props[:, 0] != 0.0) | (bending_edge_props[:, 1] != 0.0)

            # Match SolverVBD: an element is active if either Lame parameter is non-zero.
            tri_active_mask = (
                (tri_materials[:, 0] != 0.0) | (tri_materials[:, 1] != 0.0) if len(tri_materials) else None
            )
            tet_active_mask = (
                (tet_materials[:, 0] != 0.0) | (tet_materials[:, 1] != 0.0) if len(tet_materials) else None
            )

            graph_edge_indices = construct_particle_graph(
                tri_indices,
                tri_active_mask,
                bending_edge_indices,
                bending_edge_active_mask,
                tet_indices,
                tet_active_mask,
            )

            if len(graph_edge_indices) > 0:
                self.particle_color_groups = color_graph(
                    self.particle_count,
                    graph_edge_indices,
                    balance_colors,
                    target_max_min_color_ratio,
                    coloring_algorithm,
                )
            else:
                # No edges to color - assign all particles to single color group
                if len(self.particle_q) > 0:
                    self.particle_color_groups = [np.arange(len(self.particle_q), dtype=int)]
                else:
                    self.particle_color_groups = []

        tendon_edges = []
        for tendon_idx, guide_start in enumerate(self.tendon_start):
            guide_end = (
                self.tendon_start[tendon_idx + 1]
                if tendon_idx + 1 < len(self.tendon_start)
                else len(self.tendon_guide_body)
            )
            for guide_idx in range(guide_start, guide_end - 1):
                tendon_edges.append((self.tendon_guide_body[guide_idx], self.tendon_guide_body[guide_idx + 1]))
            # An inactive dynamic roller replaces its two authored spans with a direct bypass span.
            for guide_idx in range(guide_start + 1, guide_end - 1):
                if (self.tendon_guide_flags[guide_idx] & int(TendonGuideFlags.DYNAMIC)) != 0:
                    tendon_edges.append((self.tendon_guide_body[guide_idx - 1], self.tendon_guide_body[guide_idx + 1]))

        # Also color rigid bodies based on joint and tendon connectivity.
        self.body_color_groups = color_rigid_bodies(
            self.body_count,
            self.joint_parent,
            self.joint_child,
            additional_edges=tendon_edges,
            algorithm=coloring_algorithm,
            balance_colors=balance_colors,
            target_max_min_color_ratio=target_max_min_color_ratio,
        )

    def _validate_world_ordering(self):
        """Validate that world indices are monotonic, contiguous, and properly ordered.

        This method checks:
        1. World indices are monotonic (non-decreasing after first non-negative)
        2. World indices are contiguous (no gaps in sequence)
        3. Global entities (world -1) only appear at beginning or end of arrays
        4. All world indices are in valid range [-1, world_count-1]

        Raises:
            ValueError: If any validation check fails.
        """
        # List of all world arrays to validate
        with self._raw_array_access():
            world_arrays = [
                ("particle_world", self.particle_world),
                ("body_world", self.body_world),
                ("shape_world", self.shape_world),
                ("joint_world", self.joint_world),
                ("articulation_world", self.articulation_world),
                ("equality_constraint_world", self._eq_list("equality_constraint_world")),
            ]

        all_world_indices = set()

        for array_name, world_array in world_arrays:
            if len(world_array) == 0:
                continue

            arr = np.array(world_array, dtype=np.int32)

            # Check for invalid world indices (must be in range [-1, world_count-1])
            max_valid = self.world_count - 1
            invalid_indices = np.where((arr < -1) | (arr > max_valid))[0]
            if len(invalid_indices) > 0:
                invalid_values = arr[invalid_indices]
                raise ValueError(
                    f"Invalid world index in {array_name}: found value(s) {invalid_values.tolist()} "
                    f"at indices {invalid_indices.tolist()}. Valid range is -1 to {max_valid} (world_count={self.world_count})."
                )

            # Check for global entity positioning (world -1)
            # Find first and last occurrence of -1
            negative_indices = np.where(arr == -1)[0]
            if len(negative_indices) > 0:
                # Check that all -1s form contiguous blocks at start and/or end
                # Count -1s at the start
                start_neg_count = 0
                for i in range(len(arr)):
                    if arr[i] == -1:
                        start_neg_count += 1
                    else:
                        break

                # Count -1s at the end (but only if they don't overlap with start)
                end_neg_count = 0
                if start_neg_count < len(arr):  # There are non-negative values after the start block
                    for i in range(len(arr) - 1, -1, -1):
                        if arr[i] == -1:
                            end_neg_count += 1
                        else:
                            break

                expected_neg_count = start_neg_count + end_neg_count
                actual_neg_count = len(negative_indices)

                if expected_neg_count != actual_neg_count:
                    # There are -1s in the middle
                    raise ValueError(
                        f"Invalid world ordering in {array_name}: global entities (world -1) "
                        f"must only appear at the beginning or end of the array, not in the middle. "
                        f"Found -1 values at indices: {negative_indices.tolist()}"
                    )

            # Check monotonic ordering for non-negative values
            non_neg_mask = arr >= 0
            if np.any(non_neg_mask):
                non_neg_values = arr[non_neg_mask]

                # Check that non-negative values are monotonic (non-decreasing)
                if not np.all(non_neg_values[1:] >= non_neg_values[:-1]):
                    # Find where the order breaks
                    for i in range(1, len(non_neg_values)):
                        if non_neg_values[i] < non_neg_values[i - 1]:
                            raise ValueError(
                                f"Invalid world ordering in {array_name}: world indices must be monotonic "
                                f"(non-decreasing). Found world {non_neg_values[i]} after world {non_neg_values[i - 1]}."
                            )

                # Collect all non-negative world indices for contiguity check
                all_world_indices.update(non_neg_values)

        # Lights may be declared in any world order (renderers group them by world), but a world that only
        # contains lights still counts as populated.
        all_world_indices.update(world for world in self.light_world if world >= 0)

        # Check contiguity: all world indices should form a sequence 0, 1, 2, ..., n-1
        if all_world_indices:
            world_list = sorted(all_world_indices)
            expected = list(range(world_list[-1] + 1))

            if world_list != expected:
                missing = set(expected) - set(world_list)
                raise ValueError(
                    f"World indices are not contiguous. Missing world(s): {sorted(missing)}. "
                    f"Found worlds: {world_list}. Worlds must form a continuous sequence starting from 0."
                )

    def _validate_joints(self):
        """Validate articulation topology and joint membership.

        A joint in one articulation cannot have a parent body that belongs to a
        different articulation. Connected joints must use the same articulation.

        Loop-closing joints are allowed when their child is already reachable through
        an articulation. Standalone world-root joints (``parent == -1``) are also
        allowed without articulation metadata because supported solvers can consume
        them directly or provide a topology-specific fallback.

        Raises:
            ValueError: If any validation check fails.
        """
        if self.joint_count == 0:
            return

        with self._raw_array_access():
            joint_articulation = np.asarray(self.joint_articulation)
            joint_mimic_joint = np.asarray(self.joint_mimic_joint)
            joint_parent = np.asarray(self.joint_parent)
            joint_child = np.asarray(self.joint_child)
            body_count = self.body_count

        articulated = joint_articulation >= 0
        self._validate_articulation_connections(joint_articulation, joint_parent, joint_child, articulated, body_count)
        followers = np.flatnonzero(joint_mimic_joint >= 0)
        follower_articulations = joint_articulation[followers]
        reference_articulations = joint_articulation[joint_mimic_joint[followers]]
        invalid_mimics = np.flatnonzero(
            (follower_articulations >= 0)
            & (reference_articulations >= 0)
            & (follower_articulations != reference_articulations)
        )
        if len(invalid_mimics) > 0:
            idx = int(invalid_mimics[0])
            follower = int(followers[idx])
            reference = int(joint_mimic_joint[follower])
            raise ValueError(
                "Mimic joints must belong to the same articulation. "
                f"Follower joint {follower} belongs to articulation {follower_articulations[idx]}; "
                f"reference joint {reference} belongs to articulation {reference_articulations[idx]}."
            )
        if np.all(articulated):
            return

        articulated_bodies = np.concatenate((joint_parent[articulated], joint_child[articulated]))
        orphan_joints = np.flatnonzero(~articulated & (joint_parent != -1) & ~np.isin(joint_child, articulated_bodies))

        if len(orphan_joints) > 0:
            joint_labels = [self.joint_label[i] for i in orphan_joints[:5]]  # Show first 5
            raise ValueError(
                f"Found {len(orphan_joints)} joint(s) not belonging to any articulation. "
                f"Call add_articulation() for all joints. Orphan joints: {joint_labels}"
                + ("..." if len(orphan_joints) > 5 else "")
            )

    def _validate_articulation_connections(
        self,
        joint_articulation: np.ndarray,
        joint_parent: np.ndarray,
        joint_child: np.ndarray,
        articulated: np.ndarray,
        body_count: int,
    ) -> None:
        """Reject articulated joints whose parent body belongs to another articulation.

        A parent body belongs to an articulation when it is the child of one of that
        articulation's joints. Malformed body indices are skipped here so that
        structural validation can report them.

        Args:
            joint_articulation: Articulation index of each joint, or ``-1``.
            joint_parent: Parent body index of each joint.
            joint_child: Child body index of each joint.
            articulated: Mask of joints that belong to an articulation.
            body_count: Number of bodies in the builder.

        Raises:
            ValueError: If a joint connects two different articulations.
        """
        articulated_joints = np.flatnonzero(articulated)
        if len(articulated_joints) == 0:
            return

        arts = joint_articulation[articulated_joints]
        parents = joint_parent[articulated_joints]
        children = joint_child[articulated_joints]

        # Map each body to one articulation that contains it as a joint child.
        body_articulation = np.full(body_count, -1, dtype=np.int64)
        valid_children = (children >= 0) & (children < body_count)
        body_articulation[children[valid_children]] = arts[valid_children]

        valid_parents = (parents >= 0) & (parents < body_count)
        parent_articulation = np.full(len(articulated_joints), -1, dtype=np.int64)
        parent_articulation[valid_parents] = body_articulation[parents[valid_parents]]
        candidates = np.flatnonzero((parent_articulation >= 0) & (parent_articulation != arts))
        if len(candidates) == 0:
            return

        # A body can be the child of joints in several articulations, so confirm
        # each candidate against the exact (child, articulation) membership.
        body_articulations: dict[int, set[int]] = {}
        for child, art in zip(children[valid_children].tolist(), arts[valid_children].tolist(), strict=True):
            body_articulations.setdefault(child, set()).add(art)

        for candidate in candidates.tolist():
            articulation_idx = int(arts[candidate])
            parent = int(parents[candidate])
            parent_articulations = body_articulations[parent]
            if articulation_idx in parent_articulations:
                continue

            joint_idx = int(articulated_joints[candidate])
            parent_articulation_idx = min(parent_articulations)
            articulation_label = self.articulation_label[articulation_idx]
            parent_articulation_label = self.articulation_label[parent_articulation_idx]
            joint_label = self.joint_label[joint_idx]
            parent_label = self.body_label[parent]
            raise ValueError(
                f"Joint {joint_idx} ('{joint_label}') in articulation {articulation_idx} "
                f"('{articulation_label}') has parent body {parent} ('{parent_label}') in articulation "
                f"{parent_articulation_idx} ('{parent_articulation_label}'). Articulations cannot be connected "
                "through joints. Add all connected joints to the same articulation."
            )

    def _validate_shapes(self) -> bool:
        """Validate finite contact materials and shape gaps for stable collision handling.

        Margin is an outward offset from a shape's surface [m], while broad phase uses
        ``margin + gap`` [m] for expansion/filtering. For reliable detection, ``gap`` [m]
        should be non-negative so effective expansion is not reduced below the shape
        margin.

        This check only considers shapes that participate in collisions (with the
        `COLLIDE_SHAPES` or `COLLIDE_PARTICLES` flag).

        Raises:
            ValueError: If a colliding shape has a non-finite contact material value
                or insufficient hydroelastic SDF padding.

        Warns:
            NewtonWarning: If any colliding shape has ``gap < 0``.

        Returns:
            Whether all colliding shapes have non-negative gaps.
        """
        collision_flags_mask = ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES
        shapes_with_bad_gap = []
        with self._raw_array_access():
            colliding = (np.asarray(self.shape_flags, dtype=np.int32) & int(collision_flags_mask)) != 0
            if np.any(colliding):
                # Validate resolved builder arrays so imported and directly authored materials share the same checks.
                for name in (
                    "shape_material_ke",
                    "shape_material_kd",
                    "shape_material_kf",
                    "shape_material_ka",
                    "shape_material_mu",
                    "shape_material_restitution",
                    "shape_material_mu_torsional",
                    "shape_material_mu_rolling",
                    "shape_material_kh",
                ):
                    values = np.asarray(getattr(self, name))
                    invalid = colliding & ~np.isfinite(values)
                    if np.any(invalid):
                        idx = int(np.flatnonzero(invalid)[0])
                        label = self.shape_label[idx] or f"shape_{idx}"
                        raise ValueError(
                            f"Invalid {name} for shape {idx} ('{label}'): expected a finite value, got {values[idx]}."
                        )
            shape_flags = _list_for_iteration(self.shape_flags)
            shape_margin = _list_for_iteration(self.shape_margin)
            shape_gap = _list_for_iteration(self.shape_gap)

        for i in range(self.shape_count):
            # Skip shapes that don't participate in any collisions (e.g., sites, visual-only)
            if not (shape_flags[i] & collision_flags_mask):
                continue
            margin = shape_margin[i]
            gap = shape_gap[i]
            sdf_padding = self.shape_sdf_padding[i]
            if (
                shape_flags[i] & ShapeFlags.HYDROELASTIC
                and shape_flags[i] & ShapeFlags.COLLIDE_SHAPES
                and sdf_padding is not None
                and sdf_padding < margin + gap
                and not math.isclose(sdf_padding, margin + gap, rel_tol=1.0e-9, abs_tol=1.0e-12)
            ):
                raise ValueError(
                    f"Hydroelastic shape {i} requires sdf_padding >= margin + gap "
                    f"({margin + gap:.6g}), got {sdf_padding:.6g}."
                )
            if (
                shape_flags[i] & ShapeFlags.HYDROELASTIC
                and shape_flags[i] & ShapeFlags.COLLIDE_SHAPES
                and self.shape_type[i] in (GeoType.MESH, GeoType.CONVEX_MESH)
            ):
                shape_src = self.shape_source[i]
                mesh_sdf = getattr(shape_src, "sdf", None) if shape_src is not None else None
                if mesh_sdf is not None:
                    required_sdf_padding = margin + gap
                    construction_padding = getattr(mesh_sdf, "_construction_padding", None)
                    if mesh_sdf.texture_data is not None and construction_padding is None:
                        raise ValueError(
                            f"Hydroelastic shape {i} has precomputed SDF data with unknown construction padding. "
                            "Declare the original padding with "
                            "SDF.create_from_data(construction_padding=...), or rebuild it with "
                            "Mesh.build_sdf(margin=margin + gap)."
                        )
                    if (
                        construction_padding is not None
                        and construction_padding < required_sdf_padding
                        and not math.isclose(
                            construction_padding,
                            required_sdf_padding,
                            rel_tol=1.0e-9,
                            abs_tol=1.0e-12,
                        )
                    ):
                        raise ValueError(
                            f"Hydroelastic shape {i} requires SDF construction padding >= margin + gap "
                            f"({required_sdf_padding:.6g}), but the attached SDF uses "
                            f"{construction_padding:.6g}. Rebuild it with "
                            f"Mesh.build_sdf(margin={required_sdf_padding:.6g})."
                        )
            if gap < 0.0:
                shapes_with_bad_gap.append(
                    f"{self.shape_label[i] or f'shape_{i}'} (margin={margin:.6g}, gap={gap:.6g})"
                )
        if shapes_with_bad_gap:
            example_shapes = shapes_with_bad_gap[:5]
            warnings.warn(
                f"Found {len(shapes_with_bad_gap)} shape(s) with gap < 0. "
                f"This can cause missed collisions in broad phase because effective expansion uses margin + gap. "
                f"Set gap >= 0 for each shape. "
                f"Affected shapes: {example_shapes}" + ("..." if len(shapes_with_bad_gap) > 5 else ""),
                NewtonWarning,
                stacklevel=2,
            )
        return len(shapes_with_bad_gap) == 0

    def _validate_structure(self) -> None:
        """Validate structural invariants of the model.

        This method performs consolidated validation of all structural constraints,
        using vectorized numpy operations for efficiency:

        - Body references: shape_body, joint_parent, joint_child, equality_constraint_body1/2
        - Joint references: equality_constraint_joint1/2
        - Particle references: spring, triangle, edge, and tetrahedron connectivity
        - Self-referential joints: joint_parent[i] != joint_child[i]
        - Start array monotonicity: joint_q_start, joint_qd_start, articulation_start, articulation_end
        - Array length consistency: per-DOF and per-coord arrays

        Raises:
            ValueError: If any structural validation check fails.
        """
        with self._raw_array_access():
            body_count = self.body_count
            joint_count = self.joint_count
            particle_count = self.particle_count
            spring_count = self.spring_count
            tri_count = self.tri_count
            edge_count = self.edge_count
            tet_count = self.tet_count

        # Validate per-body flags: each body must be either dynamic or
        # kinematic. Filter masks such as BodyFlags.ALL are not valid stored
        # body states.
        with self._raw_array_access():
            body_flags_values = self.body_flags
        if len(body_flags_values) != body_count:
            raise ValueError(f"Invalid body_flags length: expected {body_count} entries, got {len(body_flags_values)}.")
        if body_count > 0:
            body_flags = np.array(body_flags_values, dtype=np.int32)
            valid_mask = (body_flags == int(BodyFlags.DYNAMIC)) | (body_flags == int(BodyFlags.KINEMATIC))
            if not np.all(valid_mask):
                idx = int(np.where(~valid_mask)[0][0])
                body_label = self.body_label[idx] if idx < len(self.body_label) else f"body_{idx}"
                raise ValueError(
                    f"Invalid body flag for body {idx} ('{body_label}'): got {int(body_flags[idx])}, "
                    f"but expected exactly one of BodyFlags.DYNAMIC or BodyFlags.KINEMATIC."
                )

        # Validate shape_body references: must be in [-1, body_count-1]
        if self.shape_count > 0:
            with self._raw_array_access():
                shape_body_values = self.shape_body
            shape_body = np.array(shape_body_values, dtype=np.int32)
            invalid_mask = (shape_body < -1) | (shape_body >= body_count)
            if np.any(invalid_mask):
                invalid_indices = np.where(invalid_mask)[0]
                idx = invalid_indices[0]
                shape_label = self.shape_label[idx] or f"shape_{idx}"
                raise ValueError(
                    f"Invalid body reference in shape_body: shape {idx} ('{shape_label}') references body {shape_body[idx]}, "
                    f"but valid range is [-1, {body_count - 1}] (body_count={body_count})."
                )

        # Validate joint_parent references: must be in [-1, body_count-1]
        if joint_count > 0:
            with self._raw_array_access():
                joint_parent_values = self.joint_parent
                joint_child_values = self.joint_child
            joint_parent = np.array(joint_parent_values, dtype=np.int32)
            invalid_mask = (joint_parent < -1) | (joint_parent >= body_count)
            if np.any(invalid_mask):
                invalid_indices = np.where(invalid_mask)[0]
                idx = invalid_indices[0]
                joint_label = self.joint_label[idx] or f"joint_{idx}"
                raise ValueError(
                    f"Invalid body reference in joint_parent: joint {idx} ('{joint_label}') references parent body {joint_parent[idx]}, "
                    f"but valid range is [-1, {body_count - 1}] (body_count={body_count})."
                )

            # Validate joint_child references: must be in [0, body_count-1] (child cannot be world)
            joint_child = np.array(joint_child_values, dtype=np.int32)
            invalid_mask = (joint_child < 0) | (joint_child >= body_count)
            if np.any(invalid_mask):
                invalid_indices = np.where(invalid_mask)[0]
                idx = invalid_indices[0]
                joint_label = self.joint_label[idx] or f"joint_{idx}"
                raise ValueError(
                    f"Invalid body reference in joint_child: joint {idx} ('{joint_label}') references child body {joint_child[idx]}, "
                    f"but valid range is [0, {body_count - 1}] (body_count={body_count}). Child cannot be the world (-1)."
                )

            # Validate self-referential joints: parent != child
            self_ref_mask = joint_parent == joint_child
            if np.any(self_ref_mask):
                invalid_indices = np.where(self_ref_mask)[0]
                idx = invalid_indices[0]
                joint_label = self.joint_label[idx] or f"joint_{idx}"
                raise ValueError(
                    f"Self-referential joint: joint {idx} ('{joint_label}') has parent and child both set to body {joint_parent[idx]}."
                )

        # Validate equality constraint body/joint references
        equality_count = self._equality_constraint_count
        if equality_count > 0:
            label_values = self._eq_values_raw("equality_constraint_label")

            def _eq_label(idx: int) -> str:
                label = label_values[idx] if idx < len(label_values) and label_values[idx] is not None else None
                return label or f"equality_constraint_{idx}"

            def _eq_index_array(name: str) -> np.ndarray:
                # Coerce raw custom-attribute values straight into the int32 array, applying the
                # attribute default for missing/``None`` rows, without an intermediate Python list.
                values = self._eq_values_raw(name)
                count, default = len(values), self._eq_attr(name).default
                return np.fromiter(
                    (values[i] if i < count and values[i] is not None else default for i in range(equality_count)),
                    dtype=np.int32,
                    count=equality_count,
                )

            eq_body1 = _eq_index_array("equality_constraint_body1")
            invalid_mask = (eq_body1 < -1) | (eq_body1 >= body_count)
            if np.any(invalid_mask):
                idx = int(np.where(invalid_mask)[0][0])
                raise ValueError(
                    f"Invalid body reference in equality_constraint_body1: constraint {idx} ('{_eq_label(idx)}') references body {eq_body1[idx]}, "
                    f"but valid range is [-1, {body_count - 1}] (body_count={body_count})."
                )

            eq_body2 = _eq_index_array("equality_constraint_body2")
            invalid_mask = (eq_body2 < -1) | (eq_body2 >= body_count)
            if np.any(invalid_mask):
                idx = int(np.where(invalid_mask)[0][0])
                raise ValueError(
                    f"Invalid body reference in equality_constraint_body2: constraint {idx} ('{_eq_label(idx)}') references body {eq_body2[idx]}, "
                    f"but valid range is [-1, {body_count - 1}] (body_count={body_count})."
                )

            eq_joint1 = _eq_index_array("equality_constraint_joint1")
            invalid_mask = (eq_joint1 < -1) | (eq_joint1 >= joint_count)
            if np.any(invalid_mask):
                idx = int(np.where(invalid_mask)[0][0])
                raise ValueError(
                    f"Invalid joint reference in equality_constraint_joint1: constraint {idx} ('{_eq_label(idx)}') references joint {eq_joint1[idx]}, "
                    f"but valid range is [-1, {joint_count - 1}] (joint_count={joint_count})."
                )

            eq_joint2 = _eq_index_array("equality_constraint_joint2")
            invalid_mask = (eq_joint2 < -1) | (eq_joint2 >= joint_count)
            if np.any(invalid_mask):
                idx = int(np.where(invalid_mask)[0][0])
                raise ValueError(
                    f"Invalid joint reference in equality_constraint_joint2: constraint {idx} ('{_eq_label(idx)}') references joint {eq_joint2[idx]}, "
                    f"but valid range is [-1, {joint_count - 1}] (joint_count={joint_count})."
                )

        # Validate start array monotonicity
        if joint_count > 0:
            joint_q_start = np.array(self.joint_q_start, dtype=np.int32)
            if len(joint_q_start) > 1:
                diffs = np.diff(joint_q_start)
                if np.any(diffs < 0):
                    idx = np.where(diffs < 0)[0][0]
                    raise ValueError(
                        f"joint_q_start is not monotonically increasing: "
                        f"joint_q_start[{idx}]={joint_q_start[idx]} > joint_q_start[{idx + 1}]={joint_q_start[idx + 1]}."
                    )

            joint_qd_start = np.array(self.joint_qd_start, dtype=np.int32)
            if len(joint_qd_start) > 1:
                diffs = np.diff(joint_qd_start)
                if np.any(diffs < 0):
                    idx = np.where(diffs < 0)[0][0]
                    raise ValueError(
                        f"joint_qd_start is not monotonically increasing: "
                        f"joint_qd_start[{idx}]={joint_qd_start[idx]} > joint_qd_start[{idx + 1}]={joint_qd_start[idx + 1]}."
                    )

        articulation_count = self.articulation_count
        if articulation_count > 0:
            if len(self.articulation_end) != articulation_count:
                raise ValueError(
                    f"Invalid articulation_end length: expected {articulation_count} entries, "
                    f"got {len(self.articulation_end)}."
                )
            articulation_start = np.array(self.articulation_start, dtype=np.int32)
            articulation_end = np.array(self.articulation_end, dtype=np.int32)
            if len(articulation_start) > 1:
                diffs = np.diff(articulation_start)
                if np.any(diffs < 0):
                    idx = np.where(diffs < 0)[0][0]
                    raise ValueError(
                        f"articulation_start is not monotonically increasing: "
                        f"articulation_start[{idx}]={articulation_start[idx]} > articulation_start[{idx + 1}]={articulation_start[idx + 1]}."
                    )
            invalid_end_mask = (articulation_end < articulation_start) | (articulation_end > joint_count)
            if np.any(invalid_end_mask):
                idx = int(np.where(invalid_end_mask)[0][0])
                raise ValueError(
                    f"Invalid articulation_end[{idx}]={articulation_end[idx]} for "
                    f"articulation_start[{idx}]={articulation_start[idx]} and joint_count={joint_count}."
                )
            next_start = np.empty_like(articulation_start)
            if articulation_count > 1:
                next_start[:-1] = articulation_start[1:]
            next_start[-1] = joint_count
            invalid_loop_boundary_mask = articulation_end > next_start
            if np.any(invalid_loop_boundary_mask):
                idx = int(np.where(invalid_loop_boundary_mask)[0][0])
                raise ValueError(
                    f"articulation_end[{idx}]={articulation_end[idx]} exceeds the next articulation start "
                    f"{next_start[idx]}."
                )

        with self._raw_array_access():
            particle_arrays = (
                ("particle_qd", self.particle_qd),
                ("particle_mass", self.particle_mass),
                ("particle_radius", self.particle_radius),
                ("particle_flags", self.particle_flags),
                ("particle_world", self.particle_world),
            )
        for name, values in particle_arrays:
            if len(values) != particle_count:
                raise ValueError(
                    f"Array length mismatch: {name} has length {len(values)}, "
                    f"but expected {particle_count} (particle_count)."
                )

        def _topology_array(name: str, values: list, expected_shape: tuple[int, ...]) -> np.ndarray:
            try:
                source = np.asarray(values)
                if np.iscomplexobj(source):
                    raise ValueError
                array = np.asarray(values, dtype=np.int64)
                if not np.array_equal(source, array):
                    raise ValueError
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid {name}: expected integer indices representable as int32 with shape {expected_shape}."
                ) from exc
            if array.size == 0 and expected_shape[0] == 0:
                return array.reshape(expected_shape)
            if array.shape != expected_shape:
                raise ValueError(f"Invalid {name} shape: expected {expected_shape}, got {array.shape}.")
            int32_info = np.iinfo(np.int32)
            if array.size > 0 and (int(array.min()) < int32_info.min or int(array.max()) > int32_info.max):
                raise ValueError(
                    f"Invalid {name}: expected integer indices representable as int32 with shape {expected_shape}."
                )
            return array

        def _validate_particle_topology(name: str, indices: np.ndarray) -> None:
            invalid_mask = (indices < 0) | (indices >= particle_count)
            if np.any(invalid_mask):
                element, slot = np.argwhere(invalid_mask)[0]
                index = int(indices[element, slot])
                raise ValueError(
                    f"Invalid particle reference in {name}: element {element}, slot {slot} references particle "
                    f"{index}, but valid range is [0, {particle_count - 1}] (particle count={particle_count})."
                )

        with self._raw_array_access():
            spring_indices_values = self.spring_indices
            tri_indices_values = self.tri_indices
            edge_indices_values = self.edge_indices
            tet_indices_values = self.tet_indices
        spring_indices = _topology_array("spring_indices", spring_indices_values, (spring_count * 2,)).reshape(-1, 2)
        tri_indices = _topology_array("tri_indices", tri_indices_values, (tri_count, 3))
        edge_indices = _topology_array("edge_indices", edge_indices_values, (edge_count, 4))
        tet_indices = _topology_array("tet_indices", tet_indices_values, (tet_count, 4))

        _validate_particle_topology("spring_indices", spring_indices)
        _validate_particle_topology("tri_indices", tri_indices)
        _validate_particle_topology("tet_indices", tet_indices)

        if edge_indices.size > 0:
            opposite_vertices = edge_indices[:, :2]
            invalid_opposite_mask = (opposite_vertices < -1) | (opposite_vertices >= particle_count)
            if np.any(invalid_opposite_mask):
                element, slot = np.argwhere(invalid_opposite_mask)[0]
                index = int(opposite_vertices[element, slot])
                raise ValueError(
                    f"Invalid particle reference in edge_indices: element {element}, opposite vertex {slot} "
                    f"references particle {index}, but valid values are -1 or [0, {particle_count - 1}] "
                    f"(particle count={particle_count})."
                )
            _validate_particle_topology("edge_indices", edge_indices[:, 2:])

        if joint_count > 0:
            joint_arrays = [
                ("joint_mimic_joint", self.joint_mimic_joint),
                ("joint_mimic_coeffs", self.joint_mimic_coeffs),
            ]
            for name, arr in joint_arrays:
                if len(arr) != joint_count:
                    raise ValueError(
                        f"Array length mismatch: {name} has length {len(arr)}, "
                        f"but expected {joint_count} (joint_count)."
                    )

            # Per-DOF arrays should have length == joint_dof_count
            with self._raw_array_access():
                dof_arrays = [
                    ("joint_axis", self.joint_axis),
                    ("joint_armature", self.joint_armature),
                    ("joint_target_ke", self.joint_target_ke),
                    ("joint_target_kd", self.joint_target_kd),
                    ("joint_stiffness", self.joint_stiffness),
                    ("joint_damping", self.joint_damping),
                    ("joint_limit_lower", self.joint_limit_lower),
                    ("joint_limit_upper", self.joint_limit_upper),
                    ("joint_limit_ke", self.joint_limit_ke),
                    ("joint_limit_kd", self.joint_limit_kd),
                    ("joint_target_qd", self.joint_target_qd),
                    ("joint_effort_limit", self.joint_effort_limit),
                    ("joint_velocity_limit", self.joint_velocity_limit),
                    ("joint_friction", self.joint_friction),
                    ("joint_target_mode", self.joint_target_mode),
                ]
            for name, arr in dof_arrays:
                if len(arr) != self.joint_dof_count:
                    raise ValueError(
                        f"Array length mismatch: {name} has length {len(arr)}, "
                        f"but expected {self.joint_dof_count} (joint_dof_count)."
                    )

            # Per-coord arrays should have length == joint_coord_count
            with self._raw_array_access():
                coord_arrays = [
                    ("joint_q", self.joint_q),
                    ("joint_target_q", self.joint_target_q),
                    ("joint_rest_q", self.joint_rest_q),
                ]
            for name, arr in coord_arrays:
                if len(arr) != self.joint_coord_count:
                    raise ValueError(
                        f"Array length mismatch: {name} has length {len(arr)}, "
                        f"but expected {self.joint_coord_count} (joint_coord_count)."
                    )

            # Start arrays should have length == joint_count
            start_arrays = [
                ("joint_q_start", self.joint_q_start),
                ("joint_qd_start", self.joint_qd_start),
            ]
            for name, arr in start_arrays:
                if len(arr) != joint_count:
                    raise ValueError(
                        f"Array length mismatch: {name} has length {len(arr)}, "
                        f"but expected {joint_count} (joint_count)."
                    )

    def validate_joint_ordering(self) -> bool:
        """Validate that joints within articulations follow DFS topological ordering.

        This check ensures that joints are ordered such that parent bodies are processed
        before child bodies within each articulation. This ordering is required by some
        solvers (e.g., MuJoCo) for correct kinematic computations.

        This method is public and opt-in because the check has O(n log n) complexity
        due to topological sorting. It is skipped by default in
        :meth:`finalize <ModelBuilder.finalize>`.

        Warns:
            UserWarning: If joints are not in DFS topological order.

        Returns:
            Whether joints are correctly ordered.
        """
        from ..utils import topological_sort  # noqa: PLC0415

        if self.joint_count == 0:
            return True

        with self._raw_array_access():
            joint_parent_values = self.joint_parent
            joint_child_values = self.joint_child
            joint_articulation_values = self.joint_articulation
        joint_parent = np.array(joint_parent_values, dtype=np.int32)
        joint_child = np.array(joint_child_values, dtype=np.int32)
        joint_articulation = np.array(joint_articulation_values, dtype=np.int32)

        # Get unique articulations (excluding -1 which means not in any articulation)
        articulation_ids = np.unique(joint_articulation)
        articulation_ids = articulation_ids[articulation_ids >= 0]

        all_ordered = True

        for art_id in articulation_ids:
            # Get joints in this articulation
            art_joints = np.where(joint_articulation == art_id)[0]
            if len(art_joints) <= 1:
                continue

            # Build joint list for topological sort
            joints_simple = [(int(joint_parent[i]), int(joint_child[i])) for i in art_joints]

            try:
                joint_order = topological_sort(joints_simple, use_dfs=True, custom_indices=list(art_joints))

                # Check if current order matches expected DFS order
                if any(joint_order[i] != art_joints[i] for i in range(len(joints_simple))):
                    art_key = (
                        self.articulation_label[art_id]
                        if art_id < len(self.articulation_label)
                        else f"articulation_{art_id}"
                    )
                    warnings.warn(
                        f"Joints in articulation '{art_key}' (id={art_id}) are not in DFS topological order. "
                        f"This may cause issues with some solvers (e.g., MuJoCo). "
                        f"Current order: {list(art_joints)}, expected: {joint_order}.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                    all_ordered = False
            except ValueError as e:
                # Topological sort failed (e.g., cycle detected)
                art_key = (
                    self.articulation_label[art_id]
                    if art_id < len(self.articulation_label)
                    else f"articulation_{art_id}"
                )
                warnings.warn(
                    f"Failed to validate joint ordering for articulation '{art_key}' (id={art_id}): {e}",
                    NewtonWarning,
                    stacklevel=2,
                )
                all_ordered = False

        return all_ordered

    def _build_world_starts(self):
        """
        Constructs the per-world entity start indices.

        This method validates that the per-world start index lists for various entities
        (particles, bodies, shapes, joints, articulations, equality constraints and joint
        coordinates/DOFs/constraints) are cumulative and match the total counts of those
        entities. Moreover, it appends the start of tail-end global entities and the
        overall total counts to the end of each start index lists.

        The format of the start index lists is as follows (where `*` can be `body`, `shape`, `joint`, etc.):
            .. code-block:: python

                world_*_start = [ start_world_0, start_world_1, ..., start_world_N , start_global_tail, total_count]

        This allows retrieval of per-world counts using:
            .. code-block:: python

                global_*_count = start_world_0 + (total_count - start_global_tail)
                world_*_count[w] = world_*_start[w + 1] - world_*_start[w]

        e.g.
            .. code-block:: python

                body_world = [-1, -1, 0, 0, ..., 1, 1, ..., N - 1, N - 1, ..., -1, -1, -1, ...]
                body_world_start = [2, 15, 25, ..., 50, 60, 72]
                #          world :  -1 |  0 |  1   ... |  N-1 | -1 |  total
        """
        # List of all world starts of entities
        world_entity_start_arrays = [
            (self.particle_world_start, self.particle_count, self.particle_world, "particle"),
            (self.body_world_start, self.body_count, self.body_world, "body"),
            (self.shape_world_start, self.shape_count, self.shape_world, "shape"),
            (self.joint_world_start, self.joint_count, self.joint_world, "joint"),
            (self.articulation_world_start, self.articulation_count, self.articulation_world, "articulation"),
            (
                self._equality_constraint_world_start,
                self._equality_constraint_count,
                self._eq_list("equality_constraint_world"),
                "equality constraint",
            ),
        ]

        def build_entity_start_array(
            entity_count: int, entity_world: list[int], world_entity_start: list[int], name: str
        ):
            # Ensure that entity_world has length equal to entity_count
            if len(entity_world) != entity_count:
                raise ValueError(
                    f"World array for {name}s has incorrect length: expected {entity_count}, found {len(entity_world)}."
                )

            # Initialize world_entity_start with zeros
            world_entity_start.clear()
            world_entity_start.extend([0] * (self.world_count + 2))

            # Count global entities at the front of the entity_world array
            front_global_entity_count = 0
            for w in entity_world:
                if w == -1:
                    front_global_entity_count += 1
                else:
                    break
            world_entity_start[0] = front_global_entity_count

            # Compute per-world cumulative counts
            entity_world_np = np.asarray(entity_world, dtype=np.int32)
            world_counts = np.bincount(entity_world_np[entity_world_np >= 0], minlength=self.world_count)
            for w in range(self.world_count):
                world_entity_start[w + 1] = world_entity_start[w] + int(world_counts[w])

            # Set the last element to the total entity counts over all worlds in the model
            world_entity_start[-1] = entity_count

        # Check that all world offset indices are cumulative and match counts
        for world_start_array, total_count, entity_world_array, name in world_entity_start_arrays:
            # First build the start lists by appending tail-end global and total entity counts
            build_entity_start_array(total_count, entity_world_array, world_start_array, name)

            # Ensure the world_start array has length world_count + 2 (for global entities at start/end)
            expected_length = self.world_count + 2
            if len(world_start_array) != expected_length:
                raise ValueError(
                    f"World start indices for {name}s have incorrect length: "
                    f"expected {expected_length}, found {len(world_start_array)}."
                )

            # Ensure that per-world start indices are non-decreasing and compute sum of per-world counts
            sum_of_counts = world_start_array[0]
            for w in range(self.world_count + 1):
                start_idx = world_start_array[w]
                end_idx = world_start_array[w + 1]
                count = end_idx - start_idx
                if count < 0:
                    raise ValueError(
                        f"Invalid world start indices for {name}s: world {w} has negative count ({count}). "
                        f"Start index: {start_idx}, end index: {end_idx}."
                    )
                sum_of_counts += count

            # Ensure the sum of per-world counts equals the total count
            if sum_of_counts != total_count:
                raise ValueError(
                    f"Sum of per-world {name} counts does not equal total count: "
                    f"expected {total_count}, found {sum_of_counts}."
                )

            # Ensure that the last entry equals the total count
            if world_start_array[-1] != total_count:
                raise ValueError(
                    f"World start indices for {name}s do not match total count: "
                    f"expected final index {total_count}, found {world_start_array[-1]}."
                )

        # List of world starts of joints spaces, i.e. coords/DOFs/constraints
        world_joint_space_start_arrays = [
            (self.joint_dof_world_start, self.joint_qd_start, self.joint_dof_count, "joint DOF"),
            (self.joint_coord_world_start, self.joint_q_start, self.joint_coord_count, "joint coordinate"),
            (self.joint_constraint_world_start, self.joint_cts_start, self.joint_constraint_count, "joint constraint"),
        ]

        def build_joint_space_start_array(
            space_count: int, joint_space_start: list[int], world_space_start: list[int], name: str
        ):
            # Ensure that joint_space_start has length equal to self.joint_count
            if len(joint_space_start) != self.joint_count:
                raise ValueError(
                    f"Joint start array for {name}s has incorrect length: "
                    f"expected {self.joint_count}, found {len(joint_space_start)}."
                )

            # Joints are ordered by world, so the coordinates of a world start at its first joint
            joint_space_start_ext = np.array([*joint_space_start, space_count], dtype=np.int64)
            world_space_start[:] = joint_space_start_ext[self.joint_world_start].tolist()

        # Check that all world offset indices are cumulative and match counts
        for world_start_array, space_start_array, total_count, name in world_joint_space_start_arrays:
            # First finalize the start array by appending tail-end global and total entity counts
            build_joint_space_start_array(total_count, space_start_array, world_start_array, name)

            # Ensure the world_start array has length world_count + 2 (for global entities at start/end)
            expected_length = self.world_count + 2
            if len(world_start_array) != expected_length:
                raise ValueError(
                    f"World start indices for {name}s have incorrect length: "
                    f"expected {expected_length}, found {len(world_start_array)}."
                )

            # Ensure that per-world start indices are non-decreasing and compute sum of per-world counts
            sum_of_counts = world_start_array[0]
            for w in range(self.world_count + 1):
                start_idx = world_start_array[w]
                end_idx = world_start_array[w + 1]
                count = end_idx - start_idx
                if count < 0:
                    raise ValueError(
                        f"Invalid world start indices for {name}s: world {w} has negative count ({count}). "
                        f"Start index: {start_idx}, end index: {end_idx}."
                    )
                sum_of_counts += count

            # Ensure the sum of per-world counts equals the total count
            if sum_of_counts != total_count:
                raise ValueError(
                    f"Sum of per-world {name} counts does not equal total count: "
                    f"expected {total_count}, found {sum_of_counts}."
                )

            # Ensure that the last entry equals the total count
            if world_start_array[-1] != total_count:
                raise ValueError(
                    f"World start indices for {name}s do not match total count: "
                    f"expected final index {total_count}, found {world_start_array[-1]}."
                )

    def add_deformable_visual_mesh(
        self,
        vertices: list[Vec3] | np.ndarray,
        indices: list[int] | np.ndarray,
        *,
        kind: DeformableVisualMesh.Kind | str,
        parent: list[int] | np.ndarray | None = None,
        weights: np.ndarray | None = None,
        tri_range: tuple[int, int] | None = None,
        tet_range: tuple[int, int] | None = None,
        surface: int | None = None,
        volume: int | None = None,
        curve: int | None = None,
        bodies: list[int] | np.ndarray | None = None,
        uvs: list[Vec2] | np.ndarray | None = None,
        texture: np.ndarray | str | PathLike[str] | None = None,
        label: str | None = None,
    ) -> int:
        """Store a visual triangle mesh bound to particles, triangles, tetrahedra, or rigid bodies.

        Each visual vertex follows the element selected by ``parent``;
        ``vertices`` only records the bind pose. Triangle and tetrahedron
        bindings take the owning elements, named either by a recorded surface
        or volume deformable object or by a raw ``tri_range``/``tet_range``,
        and barycentric ``weights`` that must be finite, nonnegative, and sum
        to one (accepted roundoff is normalized). Omit both ``parent`` and
        ``weights`` for automatic binding: a triangle binding projects each
        vertex onto the nearest non-degenerate owning triangle without keeping
        the normal offset, and a tetrahedron binding finds the containing
        non-degenerate owning tetrahedron, clamping an outside vertex into the
        one with the nearest centroid and logging the count. Body bindings
        follow one rigid body per vertex, named through ``parent`` or found by
        nearest center of mass among ``bodies`` or a recorded curve object's
        bodies; the bind pose is kept as body-local offsets, so separate body
        bindings can show seams. Geometry adds no mass or collision. After
        finalization, evaluate it with
        :class:`~newton.geometry.DeformableVisuals`.

        Args:
            vertices: Bind-pose visual positions [m], shape [vertex_count, 3].
            indices: Flattened triangle indices into ``vertices``.
            kind: Particle, triangle, tetrahedron or body binding, as
                :class:`~newton.geometry.DeformableVisualMesh.Kind` or its lowercase name.
            parent: One global simulation element index per visual vertex, inside
                the owning elements for triangle and tetrahedron bindings. Omit it
                together with ``weights`` for automatic triangle or tetrahedron
                binding. Body bindings take this, ``bodies`` or ``curve``.
            weights: Three or four barycentric weights per vertex, for triangles
                or tetrahedra respectively; not accepted for particle bindings.
            tri_range: Owning [start, end) triangle range for triangle bindings
                built without a deformable object record.
            tet_range: Owning [start, end) tetrahedron range for tetrahedron
                bindings built without a deformable object record.
            surface: Index of a recorded surface deformable object (its position in
                :attr:`surface_label`) whose triangles own a triangle binding.
            volume: Index of a recorded volume deformable object (its position in
                :attr:`volume_label`) whose tetrahedra own a tetrahedron binding.
            curve: Index of a recorded curve deformable object (its position in
                :attr:`curve_label`) whose rigid bodies are the candidates of a
                nearest-body binding.
            bodies: Candidate rigid bodies, such as rod segments, for a
                nearest-center-of-mass binding; equal distances use candidate order.
            uvs: Per-vertex texture coordinates, shape [vertex_count, 2].
            texture: Albedo image as an array of shape (H, W, 3) or (H, W, 4), or an
                image path that the viewer decodes. Requires uvs.
            label: Display label, which need not be unique.

        Returns:
            Index in :attr:`Model.deformable_visual_meshes`.

        Raises:
            ValueError: If the geometry, kind, owning elements or bodies, parent
                indices, or weights are invalid.

        .. experimental::
        """
        return self._add_deformable_visual_mesh(
            vertices,
            indices,
            kind=kind,
            parent=parent,
            weights=weights,
            tri_range=tri_range,
            tet_range=tet_range,
            surface=surface,
            volume=volume,
            curve=curve,
            bodies=bodies,
            uvs=uvs,
            texture=texture,
            label=label,
        )

    def _add_deformable_visual_mesh(
        self,
        vertices,
        indices,
        *,
        kind,
        parent=None,
        weights=None,
        tri_range=None,
        tet_range=None,
        surface=None,
        volume=None,
        curve=None,
        bodies=None,
        uvs=None,
        texture=None,
        label=None,
        body_poses=None,
    ) -> int:
        """Share validation and storage with importers that supply body bind poses."""
        vertices = np.array(vertices, dtype=np.float32).reshape(-1, 3)
        indices = Mesh._normalize_indices(indices)
        vertex_count = len(vertices)
        if vertex_count == 0 or len(indices) == 0:
            raise ValueError("add_deformable_visual_mesh: requires non-empty vertices and indices")
        if not np.all(np.isfinite(vertices)):
            raise ValueError("add_deformable_visual_mesh: vertices must be finite")
        Mesh._validate_indices(vertices, indices)
        if uvs is not None:
            uvs = np.array(uvs, dtype=np.float32).reshape(-1, 2)
            if len(uvs) != vertex_count or not np.all(np.isfinite(uvs)):
                raise ValueError("add_deformable_visual_mesh: uvs must be finite and match the visual vertices")
        if texture is not None and uvs is None:
            raise ValueError("add_deformable_visual_mesh: texture requires uvs")
        texture = _normalize_texture_input(texture)
        if isinstance(texture, np.ndarray) and (
            texture.ndim != 3 or texture.shape[2] not in (3, 4) or texture.size == 0
        ):
            raise ValueError("add_deformable_visual_mesh: texture arrays must have shape (H, W, 3) or (H, W, 4)")
        kind = self._resolve_deformable_visual_kind(kind)
        local_offsets = None
        if kind == DeformableVisualMesh.Kind.BODY:
            if any(option is not None for option in (weights, tri_range, tet_range, surface, volume)):
                raise ValueError(
                    "add_deformable_visual_mesh: weights, ranges, surface and volume do not apply to body bindings"
                )
            candidates = self._resolve_visual_body_candidates(parent, bodies, curve)
            if parent is not None:
                parent = self._validate_visual_parent(parent, vertex_count, self.body_count, "bodies")
                parent, local_offsets = self._bind_visual_vertices_to_bodies(vertices, parent, poses=body_poses)
            else:
                parent, local_offsets = self._bind_visual_vertices_to_bodies(
                    vertices, candidates, nearest=True, poses=body_poses
                )
        else:
            if bodies is not None or curve is not None:
                raise ValueError("add_deformable_visual_mesh: bodies and curve only apply to body bindings")
            if kind == DeformableVisualMesh.Kind.PARTICLE:
                if any(option is not None for option in (weights, tri_range, tet_range, surface, volume)):
                    raise ValueError(
                        "add_deformable_visual_mesh: weights, ranges and objects do not apply to particle bindings"
                    )
                if parent is None:
                    raise ValueError("add_deformable_visual_mesh: particle bindings require parent")
                parent = self._validate_visual_parent(parent, vertex_count, self.particle_count, "particles")
            else:
                triangle = kind == DeformableVisualMesh.Kind.TRIANGLE
                owning_range = self._resolve_visual_owning_range(triangle, tri_range, tet_range, surface, volume)
                if parent is None and weights is None:
                    if triangle:
                        parent, weights = self._embed_visual_vertices_in_triangles(vertices, owning_range)
                    else:
                        parent, weights = self._embed_visual_vertices_in_tets(vertices, owning_range)
                elif parent is None or weights is None:
                    raise ValueError("add_deformable_visual_mesh: parent and weights must be passed together")
                parent, weights = self._validate_visual_embedding(
                    parent, weights, vertex_count, owning_range, 3 if triangle else 4
                )
        self._deformable_visual_meshes.append(
            {
                "kind": kind,
                "rest_vertices": vertices,
                "indices": indices,
                "parent": parent,
                "weights": weights,
                "local_offsets": local_offsets,
                "label": label or "",
                "uvs": uvs,
                "texture": texture,
            }
        )
        return len(self._deformable_visual_meshes) - 1

    @staticmethod
    def _validate_visual_parent(parent, point_count: int, element_count: int, elements: str) -> np.ndarray:
        """Check a per-vertex driver index array against the builder's element count."""
        drivers = Mesh._normalize_indices(parent)
        if len(drivers) != point_count:
            raise ValueError("add_deformable_visual_mesh: parent must have one index per visual point")
        if int(drivers.min()) < 0 or int(drivers.max()) >= element_count:
            raise ValueError(f"add_deformable_visual_mesh: parent references {elements} outside the current builder")
        return drivers

    @staticmethod
    def _resolve_deformable_visual_kind(kind: DeformableVisualMesh.Kind | str) -> DeformableVisualMesh.Kind:
        """Resolve the binding kind from its enum or name."""
        if isinstance(kind, str):
            try:
                kind = DeformableVisualMesh.Kind[kind.upper()]
            except KeyError:
                names = ", ".join(item.name.lower() for item in DeformableVisualMesh.Kind)
                raise ValueError(
                    f"add_deformable_visual_mesh: unknown kind {kind!r}; expected one of {names}"
                ) from None
        return DeformableVisualMesh.Kind(kind)

    def _resolve_visual_owning_range(
        self,
        triangle: bool,
        tri_range: tuple[int, int] | None,
        tet_range: tuple[int, int] | None,
        surface: int | None,
        volume: int | None,
    ) -> tuple[int, int]:
        """Return the owning element range from a raw range or a recorded deformable object."""
        if triangle:
            raw, obj, others = tri_range, surface, (tet_range, volume)
            raw_name, obj_name, count = "tri_range", "surface", self.tri_count
            labels, starts, ends = self.surface_label, self._surface_tri_start, self._surface_tri_end
        else:
            raw, obj, others = tet_range, volume, (tri_range, surface)
            raw_name, obj_name, count = "tet_range", "volume", self.tet_count
            labels, starts, ends = self.volume_label, self._volume_tet_start, self._volume_tet_end
        if any(option is not None for option in others):
            raise ValueError(f"add_deformable_visual_mesh: only {raw_name} or {obj_name} applies to this binding kind")
        if (raw is None) == (obj is None):
            raise ValueError(f"add_deformable_visual_mesh: pass exactly one of {raw_name} or {obj_name}")
        if obj is not None:
            index = int(obj)
            if index < 0 or index >= len(labels):
                raise ValueError(
                    f"add_deformable_visual_mesh: {obj_name} {index} is not one of the {len(labels)} recorded objects"
                )
            raw = (starts[index], ends[index])
        return self._validate_visual_range(raw, count, raw_name if obj is None else obj_name)

    def _validate_visual_range(self, rng: tuple[int, int], count: int, name: str) -> tuple[int, int]:
        """Validate a [start, end) owning-element range against a builder count."""
        lo, hi = map(int, Mesh._normalize_indices(rng))
        if not (0 <= lo < hi <= count):
            raise ValueError(
                f"add_deformable_visual_mesh: {name} [{lo}, {hi}) is not a valid non-empty range within the current {count} elements"
            )
        return lo, hi

    @staticmethod
    def _validate_visual_embedding(
        parent,
        weights,
        point_count: int,
        owning_range: tuple[int, int],
        arity: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate precomputed per-vertex parents and barycentric weights."""
        parent = Mesh._normalize_indices(parent)
        weights = np.array(weights, dtype=np.float32)
        if len(parent) != point_count:
            raise ValueError("add_deformable_visual_mesh: parent must have one index per visual point")
        if weights.shape != (point_count, arity):
            raise ValueError(f"add_deformable_visual_mesh: weights must have shape ({point_count}, {arity})")
        lo, hi = owning_range
        if int(parent.min()) < lo or int(parent.max()) >= hi:
            raise ValueError(
                f"add_deformable_visual_mesh: parent indices must lie within the owning range [{lo}, {hi})"
            )
        if not np.all(np.isfinite(weights)) or np.any(weights < -1.0e-4):
            raise ValueError("add_deformable_visual_mesh: weights must be finite and non-negative")
        if not np.allclose(weights.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-4):
            raise ValueError("add_deformable_visual_mesh: barycentric weights must sum to one")
        # Accepted roundoff must not scale translations or extrapolate points.
        np.maximum(weights, 0.0, out=weights)
        weights /= weights.sum(axis=1, keepdims=True)
        return parent, weights

    def _resolve_visual_body_candidates(self, parent, bodies, curve) -> np.ndarray | None:
        """Return the candidate bodies of a body binding, or None when ``parent`` names them directly."""
        if sum(option is not None for option in (parent, bodies, curve)) != 1:
            raise ValueError("add_deformable_visual_mesh: body bindings take exactly one of parent, bodies, or curve")
        if curve is None:
            return bodies
        index = int(curve)
        if index < 0 or index >= len(self.curve_label):
            raise ValueError(
                f"add_deformable_visual_mesh: curve {index} is not one of the {len(self.curve_label)} recorded objects"
            )
        return np.arange(self._curve_body_start[index], self._curve_body_end[index], dtype=np.int32)

    def _bind_visual_vertices_to_bodies(
        self, vertices: np.ndarray, bodies: np.ndarray, *, nearest: bool = False, poses: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bind visual vertices to rigid bodies.

        With ``nearest``, ``bodies`` are candidates and each vertex binds to the
        one whose center of mass is nearest; otherwise ``bodies`` already names
        each vertex's body. Returns ``(parent, local_offsets)`` where ``parent``
        is the per-vertex body index and ``local_offsets`` is the bind-pose
        visual vertex expressed in that body's frame, so skinning can
        reconstruct the world position from the body's current pose each frame.
        """
        verts = np.asarray(vertices, dtype=np.float64)
        bodies = Mesh._normalize_indices(bodies)
        if len(bodies) == 0:
            raise ValueError("add_deformable_visual_mesh(kind='body'): requires at least one body")
        if int(bodies.min()) < 0 or int(bodies.max()) >= self.body_count:
            raise ValueError("add_deformable_visual_mesh: bodies reference bodies outside the current builder")
        if poses is None:
            # Explicit parents can repeat a body for thousands of visual vertices.
            unique_bodies, inverse = np.unique(bodies, return_inverse=True)
            body_q = np.asarray([self.body_q[body] for body in unique_bodies], dtype=np.float64).reshape(-1, 7)
            body_q = body_q[inverse]
        else:
            body_q = np.asarray(poses, dtype=np.float64).reshape(-1, 7)
        if nearest:
            # The center of mass sits inside a segment whatever its frame origin, so a rod binds
            # each vertex to the segment around it. Temporary memory is bound by the vertex count.
            com = body_q[:, :3] + quat_rotate_rows(
                body_q[:, 3:7], np.asarray([self.body_com[body] for body in bodies], dtype=np.float64)
            )
            chosen = np.zeros(len(verts), dtype=np.int32)
            best_distance = np.full(len(verts), np.inf)
            for index, center in enumerate(com):
                delta = verts - center
                distance = np.einsum("ij,ij->i", delta, delta)
                closer = distance < best_distance  # Equal distances keep the first candidate.
                chosen[closer] = index
                best_distance[closer] = distance[closer]
            parent = bodies[chosen].astype(np.int32)
            body_q = body_q[chosen]
        else:
            parent = np.asarray(bodies, dtype=np.int32)

        # local_offset = conjugate(q) rotated (vertex - body_pos)
        quat = body_q[:, 3:7].copy()  # (x, y, z, w)
        quat[:, :3] *= -1.0
        local = quat_rotate_rows(quat, verts - body_q[:, :3])
        return parent, local.astype(np.float32)

    def _embed_visual_vertices_in_triangles(
        self,
        vertices: np.ndarray,
        tri_range: tuple[int, int],
        positions: np.ndarray | None = None,
        *,
        particle_start: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project each visual vertex onto its closest owning simulation triangle.

        Build-time, host-side embedding restricted to the owning ``[start, end)``
        triangle range. The barycentric coordinates of the closest point are
        stored; the normal offset from the surface is dropped by design (the
        skinned vertex lies on the simulation surface).
        When ``positions`` is supplied, ``particle_start`` is its first model particle index.
        """
        from ..geometry.deformable_visual_binding import embed_triangles  # noqa: PLC0415

        lo, hi = tri_range
        tri_idx = np.asarray(self.tri_indices[lo:hi], dtype=np.int64).reshape(-1, 3) - particle_start
        # USD binding can use an authored reference pose instead of the initial state.
        particles = np.asarray(self.particle_q if positions is None else positions, dtype=np.float64)
        a, b, c = (particles[tri_idx[:, i]] for i in range(3))
        ab = b - a
        ac = c - a

        d00 = np.einsum("ij,ij->i", ab, ab)
        d01 = np.einsum("ij,ij->i", ab, ac)
        d11 = np.einsum("ij,ij->i", ac, ac)
        denom = d00 * d11 - d01 * d01
        nonsingular = np.abs(denom) > 1.0e-20
        if not np.any(nonsingular):
            raise ValueError("add_deformable_visual_mesh: owning triangle range contains no non-degenerate triangle")
        valid = np.flatnonzero(nonsingular)
        mesh = wp.Mesh(
            wp.array(particles, dtype=wp.vec3, device="cpu"),
            wp.array(tri_idx[valid].reshape(-1), dtype=wp.int32, device="cpu"),
        )
        parent = wp.empty(len(vertices), dtype=wp.int32, device="cpu")
        weights = wp.empty(len(vertices), dtype=wp.vec3, device="cpu")
        wp.launch(
            embed_triangles,
            dim=len(vertices),
            inputs=[
                mesh.id,
                wp.array(vertices, dtype=wp.vec3, device="cpu"),
                wp.array(lo + valid, dtype=wp.int32, device="cpu"),
            ],
            outputs=[parent, weights],
            device="cpu",
        )
        return parent.numpy().copy(), weights.numpy().copy()

    def _embed_visual_vertices_in_tets(
        self,
        vertices: np.ndarray,
        tet_range: tuple[int, int],
        positions: np.ndarray | None = None,
        *,
        particle_start: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the containing owning tet and barycentric weights per visual vertex.

        Build-time, host-side embedding restricted to the owning ``[start, end)``
        tet range, so a clamp can never cross deformable bodies. A vertex outside
        every owning tet (gaps, surface overhang) is clamped to the nearest owning
        tet by centroid distance and a warning-level log is emitted.
        When ``positions`` is supplied, ``particle_start`` is its first model particle index.
        """
        from ..geometry.deformable_visual_binding import embed_tetrahedra  # noqa: PLC0415

        lo, hi = tet_range
        tet_idx = np.asarray(self.tet_indices[lo:hi], dtype=np.int64).reshape(-1, 4) - particle_start
        # USD binding can use an authored reference pose instead of the initial state.
        particles = np.asarray(self.particle_q if positions is None else positions, dtype=np.float64)

        v0, v1, v2, v3 = (particles[tet_idx[:, i]] for i in range(4))
        # Columns are the tet edge vectors; bary123 = T^-1 (p - v0), bary0 = 1 - sum.
        edge_mats = np.stack([v1 - v0, v2 - v0, v3 - v0], axis=2)
        det = np.linalg.det(edge_mats)
        nonsingular = np.abs(det) > 1.0e-20
        if not np.any(nonsingular):
            raise ValueError("add_deformable_visual_mesh: owning tet range contains no non-degenerate tetrahedron")
        valid = np.flatnonzero(nonsingular)
        corners = particles[tet_idx[valid]]
        lower, upper = corners.min(axis=1), corners.max(axis=1)
        # Expand bounds for the barycentric tolerance and float32 BVH rounding.
        padding = 4.0e-6 * (upper - lower) + 1.0e-5 * (1.0 + np.maximum(np.abs(lower), np.abs(upper)))
        bvh = wp.Bvh(
            wp.array(lower - padding, dtype=wp.vec3, device="cpu"),
            wp.array(upper + padding, dtype=wp.vec3, device="cpu"),
        )
        parent = wp.empty(len(vertices), dtype=wp.int32, device="cpu")
        weights = wp.empty(len(vertices), dtype=wp.vec4, device="cpu")
        outside = wp.zeros(len(vertices), dtype=wp.int32, device="cpu")
        wp.launch(
            embed_tetrahedra,
            dim=len(vertices),
            inputs=[
                bvh.id,
                wp.array(vertices, dtype=wp.vec3, device="cpu"),
                wp.array(v0[valid], dtype=wp.vec3d, device="cpu"),
                wp.array(np.linalg.inv(edge_mats[valid]), dtype=wp.mat33d, device="cpu"),
                wp.array(corners.mean(axis=1), dtype=wp.vec3d, device="cpu"),
                wp.array(lo + valid, dtype=wp.int32, device="cpu"),
            ],
            outputs=[parent, weights, outside],
            device="cpu",
        )
        clamped = int(outside.numpy().sum())
        if clamped:
            logger.warning(
                "add_deformable_visual_mesh: %d of %d visual vertices fell outside "
                "the owning tetrahedra and were clamped into the one with the nearest centroid.",
                clamped,
                len(vertices),
            )
        return parent.numpy().copy(), weights.numpy().copy()

    def _finalize_deformable_visual_meshes(
        self,
    ) -> tuple[tuple[DeformableVisualMesh, ...], _DeformableVisualSkinBatches]:
        """Upload visual assets on the finalize device and derive their owning worlds."""
        specs = self._deformable_visual_meshes
        batches = _DeformableVisualSkinBatches(
            [spec["kind"] for spec in specs],
            [spec["parent"] for spec in specs],
            [
                spec.get("local_offsets" if spec["kind"] == DeformableVisualMesh.Kind.BODY else "weights")
                for spec in specs
            ],
            [spec["indices"] for spec in specs],
            wp.get_device(),
        )
        if not specs:
            # Most models have no visual meshes; skip the host-side index conversions below.
            return (), batches
        particle_world = np.asarray(self.particle_world, dtype=np.int32)
        # Replicated copies of a mesh carry the same host arrays (add_builder copies the spec
        # shallowly) and equal meshes added separately have the same bytes, so the device holds
        # one copy of each distinct rest mesh however many worlds there are.
        shared_by_identity: dict[int, wp.array] = {}
        shared_by_content: dict[tuple, wp.array] = {}

        def shared_asset(value, np_dtype, wp_dtype, columns: int) -> wp.array:
            array = shared_by_identity.get(id(value))
            if array is None:
                host = np.asarray(value, dtype=np_dtype).reshape((-1, columns) if columns > 1 else -1)
                host = np.ascontiguousarray(host)
                digest = (host.shape, hashlib.blake2b(host.tobytes(), digest_size=16).digest())
                array = shared_by_content.get(digest)
                if array is None:
                    array = wp.array(host, dtype=wp_dtype)
                    shared_by_content[digest] = array
                shared_by_identity[id(value)] = array
            return array

        tri_indices = np.asarray(self.tri_indices, dtype=np.int32).reshape(-1, 3)
        tet_indices = np.asarray(self.tet_indices, dtype=np.int32).reshape(-1, 4)
        body_world = np.asarray(self.body_world, dtype=np.int32)
        meshes = []
        for index, spec in enumerate(self._deformable_visual_meshes):
            drivers = spec["parent"]
            if spec["kind"] == DeformableVisualMesh.Kind.TRIANGLE:
                drivers = tri_indices[drivers].reshape(-1)
            elif spec["kind"] == DeformableVisualMesh.Kind.TETRAHEDRON:
                drivers = tet_indices[drivers].reshape(-1)
            if spec["kind"] == DeformableVisualMesh.Kind.BODY:
                world_values = spec.get("_body_worlds")
                if world_values is None:
                    world_values = body_world[drivers]
            else:
                world_values = particle_world[drivers]
            worlds = np.unique(world_values)
            if len(worlds) != 1:
                raise ValueError(
                    f"deformable visual mesh {spec['label']!r}: drivers span worlds "
                    f"{worlds.tolist()}; a visual mesh must be driven by a single world"
                )
            binding_parent, binding_drivers = batches.mesh_bindings(index)
            is_body = spec["kind"] == DeformableVisualMesh.Kind.BODY
            meshes.append(
                DeformableVisualMesh(
                    kind=spec["kind"],
                    rest_vertices=shared_asset(spec["rest_vertices"], np.float32, wp.vec3, 3),
                    indices=shared_asset(spec["indices"], np.int32, wp.int32, 1),
                    parent=binding_parent,
                    weights=None if is_body else binding_drivers,
                    local_offsets=binding_drivers if is_body else None,
                    uvs=shared_asset(spec["uvs"], np.float32, wp.vec2, 2) if spec.get("uvs") is not None else None,
                    texture=spec.get("texture"),
                    world=int(worlds[0]),
                    label=spec["label"],
                    index=index,
                )
            )
        batches.meshes = tuple(meshes)
        return batches.meshes, batches

    def _resolve_shape_material_mu_static(self) -> list[float]:
        """Static friction coefficients for :attr:`Model.shape_material_mu_static`.

        An unset :attr:`ShapeConfig.mu_static` follows the shape's final ``mu``, including direct edits of
        :attr:`shape_material_mu` made after :meth:`add_shape`. An explicit value below that ``mu`` is rejected
        rather than corrected quietly.
        """
        shape_material_mu = _list_for_iteration(self.shape_material_mu)
        shape_material_mu_static = _list_for_iteration(self.shape_material_mu_static)
        resolved = [
            mu if mu_static is None else mu_static
            for mu, mu_static in zip(shape_material_mu, shape_material_mu_static, strict=True)
        ]
        for shape, (mu, mu_static) in enumerate(zip(shape_material_mu, resolved, strict=True)):
            if mu_static < mu:
                raise ValueError(
                    f"shape_material_mu_static[{shape}] = {mu_static} is below shape_material_mu[{shape}] = {mu}. "
                    "Update both when editing mu after add_shape, or leave mu_static None for a single coefficient."
                )
        return resolved

    def finalize(
        self,
        device: Devicelike | None = None,
        *,
        requires_grad: bool = False,
        material_pairs_per_world: bool = False,
        skip_all_validations: bool = False,
        skip_validation_worlds: bool = False,
        skip_validation_joints: bool = False,
        skip_validation_shapes: bool = False,
        skip_validation_inertia: bool = False,
        skip_validation_structure: bool = False,
        skip_validation_joint_ordering: bool = True,
    ) -> Model:
        """
        Finalize the builder and create a concrete :class:`~newton.Model` for simulation.

        This method transfers all simulation data from the builder to device memory,
        returning a Model object ready for simulation. It should be called after all
        elements (particles, bodies, shapes, joints, etc.) have been added to the builder.

        Args:
            device: The simulation device to use (e.g., 'cpu', 'cuda'). If None, uses the current Warp device.
            requires_grad: If True, enables gradient computation for the model (for differentiable simulation).
            material_pairs_per_world: Experimental option to allocate independent material pair values per world.
                The default stores one shared row. See :attr:`Model.material_pair_values`.
            skip_all_validations: If True, skips all validation checks. Use for maximum performance when
                you are confident the model is valid. Also skips mass/inertia correction, including bounds
                and balancing. Use individual skip flags to retain these corrections. Default is False.
            skip_validation_worlds: If True, skips validation of world ordering and contiguity. Default is False.
            skip_validation_joints: If True, skips articulation-topology and membership validation. By default,
                joints cannot connect separate articulations, and non-root joints must belong to an articulation or
                close a loop; standalone world-root joints are allowed.
            skip_validation_shapes: If True, skips validation of finite contact materials, contact gaps, and
                hydroelastic SDF padding on colliding shapes. Default is False.
            skip_validation_inertia: If True, skips all rigid body mass/inertia validation and correction,
                preserving the builder's mass and inertia. Derived inverses are always recomputed.
                Skipped checks include finiteness, symmetry,
                positive-definiteness, bounds, and triangle-inequality checks. Does not undo earlier importer
                processing, shape mass computation, or fixed-joint merging. Default is False.
            skip_validation_structure: If True, skips validation of structural invariants (body/joint references,
                particle topology, array lengths, monotonicity). Default is False.
            skip_validation_joint_ordering: If True, skips validation of DFS topological joint ordering within
                articulations. Default is True (opt-in) because this check has O(n log n) complexity.

        Returns:
            A fully constructed Model object containing all simulation data on the specified device.

        Raises:
            ValueError: If an enabled validation fails, including non-finite contact material values on colliding shapes,
                or an actuator DOF or position index is out of range.

        Notes:
            - Validates and corrects rigid body inertia and mass unless ``skip_validation_inertia``
              or ``skip_all_validations`` is True.
            - Closes all start-index arrays (e.g., for muscles, joints, articulations) with sentinel values.
            - Sets up all arrays and properties required for simulation, including particles, bodies, shapes,
              joints, springs, muscles, constraints, and collision/contact data.
            - Python's cyclic garbage collector is temporarily disabled during this operation. Its previous state
              is restored before returning or propagating an exception.
        """

        validate_inertia = not skip_validation_inertia and not skip_all_validations
        if validate_inertia:
            # Both validation paths consume float32-representable settings.
            for name in ("inertia_relative_tolerance", "inertia_absolute_tolerance", "inertia_correction"):
                value = getattr(self, name)
                if not math.isfinite(value) or value < 0.0 or value > float(np.finfo(np.float32).max):
                    raise ValueError(f"{name} must be finite, non-negative, and representable in float32")
                if name == "inertia_absolute_tolerance" and np.float32(value) <= 0.0:
                    raise ValueError("inertia_absolute_tolerance must be positive in float32")

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            # ensure the world count is set correctly
            self.world_count = max(1, self.world_count)

            # Variant shapes are appended as detached rows for the duration of finalize(), so that they
            # are validated and get their collision data like shapes.
            self._variant_shape_rows = _VariantShapeRows(self)
            try:
                # validate world ordering and contiguity
                if not skip_all_validations and not skip_validation_worlds:
                    self._validate_world_ordering()

                # validate joints belong to an articulation
                if not skip_all_validations and not skip_validation_joints:
                    self._validate_joints()

                # validate contact materials, gaps, and hydroelastic SDF padding
                if not skip_all_validations and not skip_validation_shapes:
                    self._validate_shapes()

                # validate structural invariants (body/joint references, array lengths)
                if not skip_all_validations and not skip_validation_structure:
                    self._validate_structure()

                # validate DFS topological joint ordering (opt-in, skipped by default)
                if not skip_all_validations and not skip_validation_joint_ordering:
                    self.validate_joint_ordering()

                with self._raw_array_access():
                    return self._finalize_impl(
                        device=device,
                        requires_grad=requires_grad,
                        validate_inertia=validate_inertia,
                        material_pairs_per_world=material_pairs_per_world,
                    )
            finally:
                self._variant_shape_rows.remove(self)
                del self._variant_shape_rows
        finally:
            if gc_was_enabled:
                gc.enable()

    def _finalize_impl(
        self,
        device: Devicelike | None = None,
        *,
        requires_grad: bool = False,
        validate_inertia: bool = True,
        material_pairs_per_world: bool = False,
    ) -> Model:
        # construct world starts by ensuring they are cumulative and appending
        # tail-end global counts and sum total counts over the entire model.
        # This method also performs relevant validation checks on the start.
        self._build_world_starts()

        # construct particle inv masses
        ms = np.array(self.particle_mass, dtype=np.float32)
        # static particles (with zero mass) have zero inverse mass
        particle_inv_mass = np.divide(1.0, ms, out=np.zeros_like(ms), where=ms != 0.0)

        n_shapes = len(self.shape_type)
        shape_type_arr = np.asarray(self.shape_type, dtype=np.int32)
        shape_flags_arr = (
            np.asarray(self.shape_flags, dtype=np.int32)
            if isinstance(self.shape_flags, np.ndarray)
            else np.asarray([flag_to_int(f) for f in self.shape_flags], dtype=np.int32)
        )
        shape_scale_arr = (
            pack_warp_values(self.shape_scale, wp.vec3) if n_shapes > 0 else np.empty((0, 3), dtype=np.float32)
        )
        shape_margin_arr = np.asarray(self.shape_margin, dtype=np.float32)
        shape_gap_arr = np.asarray(self.shape_gap, dtype=np.float32)

        shape_collision_filter_packed = self._build_shape_collision_filter_packed()
        with wp.ScopedDevice(device):
            current_device = wp.get_device()
            sdf_texture_paired_samples = _resolve_paired_samples_flag(self.sdf_texture_paired_samples, current_device)

            # -------------------------------------
            # construct Model (non-time varying) data

            m = Model(device)
            m._deformable_visual_meshes, m._deformable_visual_skin_batches = self._finalize_deformable_visual_meshes()
            m._sdf_texture_paired_samples = sdf_texture_paired_samples
            m._set_shape_collision_filter_packed(shape_collision_filter_packed)  # pyright: ignore[reportPrivateUsage]
            m.requires_grad = requires_grad

            m.world_count = self.world_count

            def _set_arrays(frequency, *, exclude=(), empty_as_none=False):
                # Convert the array-backed attributes of a frequency to their Warp arrays.
                for name, dtype, differentiable in _ARRAY_BACKED_ATTRIBUTES_BY_FREQUENCY[frequency]:
                    if name in exclude:
                        continue
                    values = getattr(self, name)
                    if empty_as_none and len(values) == 0:
                        setattr(m, name, None)
                        continue
                    grad = requires_grad and differentiable
                    setattr(m, name, warp_array_from_values(values, dtype=dtype, requires_grad=grad))

            # ---------------------
            # particles

            _set_arrays(Model.AttributeFrequency.PARTICLE, exclude=("particle_flags",))
            m.particle_inv_mass = wp.array(particle_inv_mass, dtype=wp.float32, requires_grad=requires_grad)
            particle_flags = (
                self.particle_flags
                if isinstance(self.particle_flags, np.ndarray)
                else [flag_to_int(f) for f in self.particle_flags]
            )
            m.particle_flags = wp.array(particle_flags, dtype=wp.int32)
            m.particle_max_radius = np.max(self.particle_radius) if len(self.particle_radius) > 0 else 0.0
            m.particle_max_velocity = self.particle_max_velocity

            particle_colors = np.empty(self.particle_count, dtype=int)
            for color in range(len(self.particle_color_groups)):
                particle_colors[self.particle_color_groups[color]] = color
            m.particle_colors = wp.array(particle_colors, dtype=int)
            m.particle_color_groups = [wp.array(group, dtype=int) for group in self.particle_color_groups]

            # hash-grid for particle interactions
            if self.particle_count > 1 and m.particle_max_radius > 0.0:
                m.particle_grid = wp.HashGrid(128, 128, 128)
            else:
                m.particle_grid = None

            # ---------------------
            # collision geometry

            m.shape_label = self.shape_label
            m.shape_flags = wp.array(self.shape_flags, dtype=wp.int32)
            m.body_shapes = self.body_shapes

            def _shape_requests_planar_sdf(shape_idx: int) -> bool:
                """Whether a shape needs texture SDF data for planar-faced contact."""
                sflags = int(shape_flags_arr[shape_idx])
                if not (sflags & ShapeFlags.COLLIDE_SHAPES):
                    return False
                stype = int(shape_type_arr[shape_idx])
                if stype in (GeoType.MESH, GeoType.CONVEX_MESH):
                    src = self.shape_source[shape_idx]
                    return src is not None and (
                        getattr(src, "sdf", None) is not None
                        or self.shape_sdf_max_resolution[shape_idx] is not None
                        or self.shape_sdf_target_voxel_size[shape_idx] is not None
                    )
                return stype == GeoType.BOX and (
                    self.shape_sdf_max_resolution[shape_idx] is not None
                    or self.shape_sdf_target_voxel_size[shape_idx] is not None
                    or bool(sflags & ShapeFlags.HYDROELASTIC)
                )

            generated_shape_sources = list(self.shape_source)
            deduplicated_convex_sources = {}
            for shape_idx in np.flatnonzero(shape_type_arr == GeoType.CONVEX_MESH).tolist():
                source = generated_shape_sources[shape_idx]
                if not isinstance(source, Mesh):
                    continue
                source_identity = id(source)
                if source_identity in deduplicated_convex_sources:
                    generated_shape_sources[shape_idx] = deduplicated_convex_sources[source_identity]
                    continue
                deduplicated_source = _deduplicate_convex_collision_mesh(source)
                deduplicated_convex_sources[source_identity] = deduplicated_source
                generated_shape_sources[shape_idx] = deduplicated_source
            generated_sdf_edge_meshes = []
            unit_box_edge_mesh = None
            colliding_box_indices = np.flatnonzero(
                (shape_type_arr == GeoType.BOX) & ((shape_flags_arr & ShapeFlags.COLLIDE_SHAPES) != 0)
            )
            for shape_idx in colliding_box_indices.tolist():
                if _shape_requests_planar_sdf(shape_idx):
                    if unit_box_edge_mesh is None:
                        # The edge mesh is intentionally unscaled; per-shape box
                        # half-extents are still applied through shape_scale.
                        unit_box_edge_mesh = Mesh.create_box(
                            1.0,
                            1.0,
                            1.0,
                            duplicate_vertices=False,
                            compute_normals=False,
                            compute_uvs=False,
                            compute_inertia=False,
                        )
                        unit_box_edge_mesh._build_collision_edges(
                            lower_angle_threshold_rad=1.0e-6,
                            upper_angle_threshold_rad=math.pi,
                            enable_box_absorption=False,
                            half_normal=0.0,
                            half_lateral=0.0,
                        )
                        generated_sdf_edge_meshes.append(unit_box_edge_mesh)
                    generated_shape_sources[shape_idx] = unit_box_edge_mesh

            # build array of ids for geometry sources (meshes, sdfs, heightfields)
            geo_sources = np.zeros(n_shapes, dtype=np.uint64)
            finalized_geos = {}  # content hash -> finalized geometry
            finalized_geos_by_identity = {}  # object id -> finalized geometry
            gaussians = []
            heightfield_meshes = []
            mesh_keep_alive = []
            for shape_idx, geo in enumerate(generated_shape_sources):
                if not geo:
                    continue

                # Replicated builders reuse geometry objects across worlds. Use
                # identity for that fast path, but retain content hashes so distinct
                # equivalent geometry objects share one finalized representation.
                geo_identity = id(geo)
                if geo_identity in finalized_geos_by_identity:
                    geo_sources[shape_idx] = finalized_geos_by_identity[geo_identity]
                    continue

                geo_hash = hash(geo)
                # Distinct meshes with mutable surface-velocity fields need
                # distinct Warp meshes even when their geometry is identical.
                # Repeated shapes using the same Mesh object still share via
                # finalized_geos_by_identity above.
                geo_cache_key = (
                    (geo_hash, geo_identity) if isinstance(geo, Mesh) and geo.enable_surface_velocity else geo_hash
                )
                if geo_cache_key not in finalized_geos and isinstance(geo, Heightfield):
                    # Transpose: create_heightfield uses ij-indexing (i=X, j=Y)
                    # while Heightfield stores row-major data (row=Y, col=X).
                    actual_heights = geo.min_z + geo.data * (geo.max_z - geo.min_z)
                    # Keep the bottom cap strictly below the lowest terrain height: a cap
                    # coplanar with flat terrain lets ray queries return its downward-facing
                    # triangles instead of the surface. The gap scales with the field size
                    # to stay clear of float32 rounding.
                    cap_gap = 1.0e-3 * max(1.0, geo.hx, geo.hy, abs(geo.max_z - geo.min_z))
                    hf_geo = Mesh.create_heightfield(
                        heightfield=actual_heights.T,
                        extent_x=geo.hx * 2.0,
                        extent_y=geo.hy * 2.0,
                        ground_z=min(geo.min_z, geo.max_z) - cap_gap,
                        compute_inertia=False,
                    )
                    finalized_geos[geo_cache_key] = hf_geo.finalize(
                        device=device,
                        bvh_constructor=self.default_bvh_cfg.mesh_constructor,
                    )
                    # keep mesh alive for the model's lifetime
                    heightfield_meshes.append(hf_geo.mesh)
                elif geo_cache_key not in finalized_geos:
                    if isinstance(geo, Mesh):
                        finalized_geos[geo_cache_key] = geo.finalize(
                            device=device,
                            bvh_constructor=self.default_bvh_cfg.mesh_constructor,
                        )
                        # keep mesh alive for the model's lifetime: geometry objects
                        # can be shared with other builders (see replicate() and
                        # add_builder()), so the model must not rely on the geometry
                        # object keeping the finalized wp.Mesh alive
                        mesh_keep_alive.append(geo.mesh)
                    elif isinstance(geo, Gaussian):
                        finalized_geos[geo_cache_key] = len(gaussians)
                        gaussians.append(
                            geo.finalize(device=device, bvh_constructor=self.default_bvh_cfg.gaussian_constructor)
                        )
                    else:
                        finalized_geos[geo_cache_key] = geo.finalize()

                finalized_geo = finalized_geos[geo_cache_key]
                finalized_geos_by_identity[geo_identity] = finalized_geo
                geo_sources[shape_idx] = finalized_geo

            # Mesh properties consumed by the collision kernels: watertightness
            # is checked once per unique collidable mesh (content-keyed like
            # finalized_geos above); visual-only shapes are skipped.
            shape_mesh_properties = np.zeros(n_shapes, dtype=np.int32)
            mesh_properties_by_geo_hash: dict[int, int] = {}
            collidable_mesh_indices = np.flatnonzero(
                ((shape_type_arr == GeoType.MESH) | (shape_type_arr == GeoType.CONVEX_MESH))
                & ((shape_flags_arr & (ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES)) != 0)
            )
            if len(collidable_mesh_indices) > 0:
                # Shapes with the same source and type have the same properties, so resolve them
                # once per such group. A mesh without duplicate vertices is also the source of its
                # convex hulls, which never take the surface velocity bit.
                group_first, shape_group = _group_rows(
                    np.fromiter(
                        map(id, map(generated_shape_sources.__getitem__, collidable_mesh_indices.tolist())),
                        dtype=np.uintp,
                        count=len(collidable_mesh_indices),
                    ),
                    shape_type_arr[collidable_mesh_indices],
                )
                group_mesh_properties = np.zeros(len(group_first), dtype=np.int32)
                for group, shape_idx in enumerate(collidable_mesh_indices[group_first].tolist()):
                    geo = generated_shape_sources[shape_idx]
                    if isinstance(geo, Mesh):
                        geo_hash = hash(geo)
                        mesh_properties = mesh_properties_by_geo_hash.get(geo_hash)
                        if mesh_properties is None:
                            mesh_properties = int(MeshProperties.WATERTIGHT) if geo.is_watertight else 0
                            mesh_properties_by_geo_hash[geo_hash] = mesh_properties
                        if shape_type_arr[shape_idx] == GeoType.MESH and geo.enable_surface_velocity:
                            mesh_properties |= int(MeshProperties.SURFACE_VELOCITY)
                        group_mesh_properties[group] = mesh_properties
                shape_mesh_properties[collidable_mesh_indices] = group_mesh_properties[shape_group]

            m.shape_type = wp.array(shape_type_arr, dtype=wp.int32)
            m.shape_source_ptr = wp.array(geo_sources, dtype=wp.uint64)
            m.heightfield_meshes = heightfield_meshes
            m._mesh_keep_alive = mesh_keep_alive

            # Open-boundary bits for collision meshes queried with pseudo-normal
            # signs, packed once per unique finalized mesh.
            from ..geometry.sdf_contact import compute_mesh_boundary_flags  # noqa: PLC0415

            finalized_meshes = {mesh.id: mesh for mesh in mesh_keep_alive}
            boundary_chunks = []
            boundary_offset = 0
            boundary_starts = {}
            shape_mesh_boundary_start = np.full(max(n_shapes, 1), -1, dtype=np.int32)
            if finalized_meshes and n_shapes > 0:
                open_mesh_indices = np.flatnonzero(
                    (shape_type_arr == GeoType.MESH)
                    & ((shape_flags_arr & ShapeFlags.COLLIDE_SHAPES) != 0)
                    & ((shape_mesh_properties & int(MeshProperties.WATERTIGHT)) == 0)
                )
                for shape_idx in open_mesh_indices.tolist():
                    source = int(geo_sources[shape_idx])
                    if source in finalized_meshes:
                        start = boundary_starts.get(source)
                        if start is None:
                            flags = compute_mesh_boundary_flags(finalized_meshes[source])
                            start = boundary_starts[source] = boundary_offset
                            boundary_chunks.append(flags)
                            boundary_offset += len(flags)
                        shape_mesh_boundary_start[shape_idx] = start
            m._mesh_boundary_flags = wp.array(
                np.concatenate(boundary_chunks) if boundary_offset > 0 else np.zeros(1, dtype=np.uint8),
                dtype=wp.uint8,
                device=device,
            )
            m._shape_mesh_boundary_start = wp.array(shape_mesh_boundary_start, dtype=wp.int32, device=device)

            # Compact convex support data (one copy per shared geometry).
            shape_support_data = np.empty((n_shapes, 4), dtype=np.int32)
            if n_shapes > 0:
                shape_support_data[:, :3] = -1
                shape_support_data[:, 3] = 0
            support_lut_chunks = []
            support_offset_chunks = []
            support_neighbor_chunks = []
            support_cache = {}
            lut_offset = 0
            vertex_offset = 0
            neighbor_offset = 0
            colliding_convex_indices = np.flatnonzero(
                (shape_type_arr == GeoType.CONVEX_MESH) & ((shape_flags_arr & ShapeFlags.COLLIDE_SHAPES) != 0)
            )
            for shape_idx in colliding_convex_indices.tolist():
                source = generated_shape_sources[shape_idx]
                if isinstance(source, Mesh):
                    source_key = hash(source)
                    if source_key not in support_cache:
                        # A deduplicated collision source can be temporary. Keep
                        # its tables on the original mesh that owns the geometry.
                        owner = self.shape_source[shape_idx]
                        tables = owner._convex_support_data
                        if tables is None:
                            tables = _build_convex_support_data(source)
                            owner._convex_support_data = tables

                        packed = (-1, -1, -1, 0)
                        if tables is not None:
                            packed = (-1, -1, neighbor_offset, tables.flags)
                            if tables.lut.size:
                                packed = (lut_offset, vertex_offset, neighbor_offset, tables.flags)
                                support_lut_chunks.append(tables.lut)
                                support_offset_chunks.append(tables.vertex_offsets)
                                lut_offset += len(tables.lut)
                                vertex_offset += len(tables.vertex_offsets)
                            support_neighbor_chunks.append(tables.neighbors)
                            neighbor_offset += len(tables.neighbors)
                        support_cache[source_key] = packed
                    shape_support_data[shape_idx] = support_cache[source_key]

            m._shape_support_data = wp.array(shape_support_data, dtype=wp.vec4i, device=device)
            m._convex_support_lut = wp.array(
                np.concatenate(support_lut_chunks) if support_lut_chunks else np.zeros(1, dtype=np.int32),
                dtype=wp.int32,
                device=device,
            )
            m._convex_support_vertex_offsets = wp.array(
                np.concatenate(support_offset_chunks) if support_offset_chunks else np.zeros(1, dtype=np.int32),
                dtype=wp.int32,
                device=device,
            )
            m._convex_support_neighbors = wp.array(
                np.concatenate(support_neighbor_chunks) if support_neighbor_chunks else np.zeros(1, dtype=np.int32),
                dtype=wp.int32,
                device=device,
            )
            m._generated_sdf_edge_meshes = generated_sdf_edge_meshes
            m.gaussians_count = len(gaussians)
            m.gaussians_data = wp.array(gaussians, dtype=Gaussian.Data)
            # shape_material_mu_static holds None for "same as mu" until it is resolved here.
            _set_arrays(Model.AttributeFrequency.SHAPE, exclude=("shape_material_mu_static",))
            m.shape_source = self.shape_source  # used for rendering
            m.material_names = tuple(self._material_names.values())
            # Configured pairs always come with shape IDs, so pair lookups never read a missing array.
            if self._material_names and (self._shape_material_id is not None or self._material_pairs):
                shape_material_id = self._shape_material_id
                if shape_material_id is None:
                    shape_material_id = [-1] * self.shape_count
                m.shape_material_id = wp.array(shape_material_id, dtype=wp.int32)
            if self._material_pairs:
                pair_keys = sorted(self._material_pairs)
                row_count = m.world_count if material_pairs_per_world else 1
                values = np.empty((row_count, len(pair_keys)), dtype=MaterialPairProperties.numpy_dtype())
                for name in values.dtype.names:
                    values[name][:] = [self._material_pairs[key].get(name, -1.0) for key in pair_keys]
                m._set_material_pair_table(pair_keys, values)
            m.shape_material_mu_static = wp.array(
                self._resolve_shape_material_mu_static(), dtype=wp.float32, requires_grad=requires_grad
            )

            # ---------------------
            # Compute local AABBs and voxel resolutions for contact reduction
            from ..geometry.contact_reduction import (  # noqa: PLC0415
                NUM_VOXEL_DEPTH_SLOTS,
                compute_voxel_resolution_from_aabb,
            )

            voxel_budget = NUM_VOXEL_DEPTH_SLOTS

            if n_shapes == 0:
                local_aabb_lower = np.empty((0, 3), dtype=np.float32)
                local_aabb_upper = np.empty((0, 3), dtype=np.float32)
                local_interior_point = np.empty((0, 3), dtype=np.float32)
                voxel_resolution = np.empty((0, 3), dtype=np.int32)
            else:
                scale_clean = np.ascontiguousarray(shape_scale_arr, dtype=np.float32) + np.float32(0.0)
                # Shapes with the same type, source, and scale have the same bounds, so compute
                # them once per such group. Compare scales by their bits, so that the grouping is exact.
                scale_bits = scale_clean.view(np.uint32)
                group_first, shape_group = _group_rows(
                    shape_type_arr,
                    np.fromiter(map(id, self.shape_source), dtype=np.uintp, count=n_shapes),
                    scale_bits[:, 0],
                    scale_bits[:, 1],
                    scale_bits[:, 2],
                )
                # Groups of any other type, and of shapes without a source, keep these defaults.
                group_aabb_lower = np.full((len(group_first), 3), -1.0, dtype=np.float32)
                group_aabb_upper = np.ones((len(group_first), 3), dtype=np.float32)
                group_interior_point = np.zeros((len(group_first), 3), dtype=np.float32)
                group_voxel_resolution = np.ones((len(group_first), 3), dtype=np.int32)
                for group, s_idx in enumerate(group_first.tolist()):
                    st = int(shape_type_arr[s_idx])
                    shape_src = self.shape_source[s_idx]
                    sx = float(scale_clean[s_idx, 0])
                    sy = float(scale_clean[s_idx, 1])
                    sz = float(scale_clean[s_idx, 2])
                    if st in (GeoType.ELLIPSOID, GeoType.BOX):
                        aabb_hi = np.array([sx, sy, sz])
                        aabb_lo = -aabb_hi
                    elif st == GeoType.SPHERE:
                        aabb_hi = np.array([sx, sx, sx])
                        aabb_lo = -aabb_hi
                    elif st == GeoType.CAPSULE:
                        aabb_hi = np.array([sx, sx, sy + sx])
                        aabb_lo = -aabb_hi
                    elif st == GeoType.CYLINDER:
                        radial_extent = sx
                        if sz > 0.0:
                            radial_extent += (sy * sy) / (sz + np.sqrt(sz * sz - sy * sy))
                        aabb_hi = np.array([radial_extent, radial_extent, sy])
                        aabb_lo = -aabb_hi
                    elif st == GeoType.CONE:
                        aabb_hi = np.array([sx, sx, sy])
                        aabb_lo = -aabb_hi
                    elif st in (GeoType.MESH, GeoType.CONVEX_MESH, GeoType.HFIELD) and shape_src is not None:
                        if st == GeoType.HFIELD:
                            hx = abs(shape_src.hx * sx)
                            hy = abs(shape_src.hy * sy)
                            z_lo = shape_src.min_z * sz
                            z_hi = shape_src.max_z * sz
                            aabb_lo = np.array([-hx, -hy, min(z_lo, z_hi)])
                            aabb_hi = np.array([hx, hy, max(z_lo, z_hi)])
                        else:
                            sc_np = np.array([sx, sy, sz])
                            vertex_lo, vertex_hi = shape_src._get_local_bounds()
                            lo64 = vertex_lo * sc_np
                            hi64 = vertex_hi * sc_np
                            aabb_lo = np.minimum(lo64, hi64)
                            aabb_hi = np.maximum(lo64, hi64)
                            if st == GeoType.CONVEX_MESH:
                                centroid = _convex_hull_interior_point(shape_src.vertices, shape_src.indices)
                                group_interior_point[group] = centroid * sc_np
                    else:
                        continue
                    group_aabb_lower[group] = aabb_lo
                    group_aabb_upper[group] = aabb_hi
                    group_voxel_resolution[group] = compute_voxel_resolution_from_aabb(aabb_lo, aabb_hi, voxel_budget)
                local_aabb_lower = group_aabb_lower[shape_group]
                local_aabb_upper = group_aabb_upper[shape_group]
                local_interior_point = group_interior_point[shape_group]
                voxel_resolution = group_voxel_resolution[shape_group]

            m.shape_collision_aabb_lower = wp.array(local_aabb_lower, dtype=wp.vec3, device=device)
            m.shape_collision_aabb_upper = wp.array(local_aabb_upper, dtype=wp.vec3, device=device)
            m._shape_interior_point = wp.array(local_interior_point, dtype=wp.vec3, device=device)
            m._shape_voxel_resolution = wp.array(voxel_resolution, dtype=wp.vec3i, device=device)

            # ---------------------
            # Compute and compact texture SDF resources (shared table + per-shape index indirection)
            is_gpu = current_device.is_cuda

            collidable_sdf_mask = (shape_flags_arr & (ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES)) != 0
            hydro_collidable_mask = ((shape_flags_arr & ShapeFlags.HYDROELASTIC) != 0) & (
                (shape_flags_arr & ShapeFlags.COLLIDE_SHAPES) != 0
            )
            has_mesh_sdf = any(
                self.shape_source[idx] is not None and getattr(self.shape_source[idx], "sdf", None) is not None
                for idx in collidable_mesh_indices.tolist()
            )
            # Catch meshes whose SDF is still deferred (built during finalize) so
            # the CPU-runs-into-build_sdf path also raises here, not deeper down.
            collidable_box_sdf_indices = np.flatnonzero(collidable_sdf_mask & (shape_type_arr == GeoType.BOX))
            has_deferred_mesh_sdf = any(
                generated_shape_sources[idx] is not None
                and getattr(generated_shape_sources[idx], "sdf", None) is None
                and (
                    self.shape_sdf_max_resolution[idx] is not None or self.shape_sdf_target_voxel_size[idx] is not None
                )
                for idx in collidable_mesh_indices.tolist()
            ) or any(
                self.shape_sdf_max_resolution[idx] is not None or self.shape_sdf_target_voxel_size[idx] is not None
                for idx in collidable_box_sdf_indices.tolist()
            )
            has_hydroelastic_shapes = bool(np.any(hydro_collidable_mask))
            if (has_mesh_sdf or has_deferred_mesh_sdf or has_hydroelastic_shapes) and not is_gpu:
                raise ValueError(
                    "Building texture SDFs requires a CUDA-capable GPU device. "
                    "The texture SDF build path uses wp.Volume.allocate_by_tiles "
                    "and wp.Texture3D, which are CUDA-only."
                )

            from ..geometry.sdf_texture import (  # noqa: PLC0415
                QuantizationMode,
                TextureSDFData,
                create_empty_texture_sdf_data,
                create_texture_sdf_from_mesh,
                create_texture_sdf_from_primitive,
            )

            _tex_fmt_map = {
                "float32": QuantizationMode.FLOAT32,
                "uint16": QuantizationMode.UINT16,
                "uint8": QuantizationMode.UINT8,
            }

            compact_texture_sdf_data = []
            compact_texture_sdf_coarse_textures = []
            compact_texture_sdf_subgrid_textures = []
            compact_texture_sdf_subgrid_start_slots = []
            shape_sdf_index = np.full(n_shapes, -1, dtype=np.int32)
            sdf_cache = {}
            # Deferred-mesh SDFs are built into a temporary Mesh clone keyed by
            # the parameter tuple. This avoids mutating the user's shared Mesh
            # while still deduplicating identical (Mesh, params) combinations.
            deferred_mesh_sdf_cache = {}
            # Forward simplified collision edges from the deferred SDF clone to
            # the edge-consumption loop below.
            deferred_collision_edges_cache: dict[tuple, Any] = {}
            deferred_collision_edges: dict[int, Any] = {}

            sdf_candidate_indices = np.flatnonzero(
                collidable_sdf_mask
                & (
                    (shape_type_arr == GeoType.MESH)
                    | (shape_type_arr == GeoType.CONVEX_MESH)
                    | (shape_type_arr == GeoType.BOX)
                    | hydro_collidable_mask
                )
            )
            for i in sdf_candidate_indices.tolist():
                shape_type = int(shape_type_arr[i])
                shape_src = self.shape_source[i]
                shape_flags = int(shape_flags_arr[i])
                shape_scale = (
                    float(shape_scale_arr[i, 0]),
                    float(shape_scale_arr[i, 1]),
                    float(shape_scale_arr[i, 2]),
                )
                shape_gap = float(shape_gap_arr[i])
                sdf_narrow_band_range = self.shape_sdf_narrow_band_range[i]
                sdf_target_voxel_size = self.shape_sdf_target_voxel_size[i]
                sdf_max_resolution = self.shape_sdf_max_resolution[i]
                sdf_tex_fmt = self.shape_sdf_texture_format[i]
                sdf_padding = self.shape_sdf_padding[i]
                is_hydroelastic = bool(
                    shape_flags & ShapeFlags.HYDROELASTIC and shape_flags & ShapeFlags.COLLIDE_SHAPES
                )
                required_sdf_padding = shape_gap + float(shape_margin_arr[i]) if is_hydroelastic else shape_gap
                sdf_gen_margin = sdf_padding if sdf_padding is not None else required_sdf_padding
                has_sdf_collision = True

                cache_key = None
                mesh_sdf = None

                if shape_type in (GeoType.MESH, GeoType.CONVEX_MESH) and has_sdf_collision and shape_src is not None:
                    mesh_sdf = getattr(shape_src, "sdf", None)
                    # Build on a Mesh clone so shapes sharing one Mesh at different
                    # scale/margin/resolution end up with distinct SDFs.
                    if mesh_sdf is None and (sdf_max_resolution is not None or sdf_target_voxel_size is not None):
                        sdf_kwargs = {"narrow_band_range": tuple(sdf_narrow_band_range)}
                        if sdf_max_resolution is not None:
                            sdf_kwargs["max_resolution"] = sdf_max_resolution
                        if sdf_target_voxel_size is not None:
                            sdf_kwargs["target_voxel_size"] = sdf_target_voxel_size
                        sdf_kwargs["margin"] = sdf_gen_margin
                        sdf_kwargs["scale"] = tuple(shape_scale)
                        sdf_kwargs["texture_format"] = sdf_tex_fmt
                        sdf_kwargs["paired_samples"] = sdf_texture_paired_samples
                        # Convex collision geometry is deduplicated before finalization,
                        # so build and cache its deferred SDF against that same topology.
                        sdf_source = generated_shape_sources[i] if shape_type == GeoType.CONVEX_MESH else shape_src
                        deferred_key = (
                            id(sdf_source),
                            tuple(shape_scale),
                            tuple(sdf_narrow_band_range),
                            sdf_target_voxel_size,
                            sdf_max_resolution,
                            sdf_tex_fmt,
                            sdf_gen_margin,
                        )
                        mesh_sdf = deferred_mesh_sdf_cache.get(deferred_key)
                        if mesh_sdf is None:
                            mesh_copy = sdf_source.copy()
                            mesh_copy.build_sdf(**sdf_kwargs)
                            mesh_sdf = mesh_copy.sdf
                            deferred_mesh_sdf_cache[deferred_key] = mesh_sdf
                            if getattr(mesh_copy, "_collision_edges", None) is not None:
                                deferred_collision_edges_cache[deferred_key] = mesh_copy._collision_edges
                        if deferred_key in deferred_collision_edges_cache:
                            deferred_collision_edges[i] = deferred_collision_edges_cache[deferred_key]
                    if mesh_sdf is not None:
                        if (
                            self.shape_force_sdf[i]
                            and shape_flags & ShapeFlags.COLLIDE_PARTICLES
                            and mesh_sdf.to_texture_kernel_data() is None
                        ):
                            # Let force_sdf build a texture below when only legacy volume data exists.
                            continue
                        coarse_texture = getattr(mesh_sdf, "_coarse_texture", None)
                        if coarse_texture is not None and (
                            (coarse_texture.num_channels == 2) != sdf_texture_paired_samples
                        ):
                            mode = "paired" if sdf_texture_paired_samples else "scalar"
                            raise ValueError(
                                f"ModelBuilder requires {mode} SDF textures, but shape {i} uses a prebuilt SDF "
                                "with a different layout. Rebuild it with mesh.build_sdf(paired_samples="
                                f"{sdf_texture_paired_samples})."
                            )
                        cache_key = ("mesh_sdf", id(mesh_sdf))
                elif has_sdf_collision and (
                    is_hydroelastic
                    or (
                        shape_type == GeoType.BOX
                        and (sdf_max_resolution is not None or sdf_target_voxel_size is not None)
                    )
                ):
                    effective_max_resolution = sdf_max_resolution
                    if sdf_target_voxel_size is None and effective_max_resolution is None:
                        effective_max_resolution = 64
                    cache_key = (
                        "primitive_generated",
                        shape_type,
                        sdf_gen_margin,
                        tuple(sdf_narrow_band_range),
                        sdf_target_voxel_size,
                        effective_max_resolution,
                        tuple(shape_scale),
                        sdf_tex_fmt,
                    )

                if cache_key is not None:
                    if cache_key in sdf_cache:
                        shape_sdf_index[i] = sdf_cache[cache_key]
                    else:
                        sdf_idx = len(compact_texture_sdf_data)
                        sdf_cache[cache_key] = sdf_idx
                        shape_sdf_index[i] = sdf_idx

                        if mesh_sdf is not None:
                            tex_data = mesh_sdf.to_texture_kernel_data()
                            if tex_data is not None:
                                compact_texture_sdf_data.append(tex_data)
                                compact_texture_sdf_coarse_textures.append(mesh_sdf._coarse_texture)
                                compact_texture_sdf_subgrid_textures.append(mesh_sdf._subgrid_texture)
                                compact_texture_sdf_subgrid_start_slots.append(tex_data.subgrid_start_slots)
                            else:
                                compact_texture_sdf_data.append(create_empty_texture_sdf_data())
                                compact_texture_sdf_coarse_textures.append(None)
                                compact_texture_sdf_subgrid_textures.append(None)
                                compact_texture_sdf_subgrid_start_slots.append(None)
                        else:
                            try:
                                tex_data, c_tex, s_tex = create_texture_sdf_from_primitive(
                                    shape_type,
                                    shape_scale,
                                    margin=sdf_gen_margin,
                                    narrow_band_range=tuple(sdf_narrow_band_range),
                                    max_resolution=effective_max_resolution,
                                    target_voxel_size=sdf_target_voxel_size,
                                    quantization_mode=_tex_fmt_map[sdf_tex_fmt],
                                    scale_baked=True,
                                    paired_samples=sdf_texture_paired_samples,
                                    device=device,
                                )
                            except NotImplementedError:
                                compact_texture_sdf_data.append(create_empty_texture_sdf_data())
                                compact_texture_sdf_coarse_textures.append(None)
                                compact_texture_sdf_subgrid_textures.append(None)
                                compact_texture_sdf_subgrid_start_slots.append(None)
                                continue
                            except Exception as e:
                                warnings.warn(
                                    f"Texture SDF construction failed for shape {i} "
                                    f"(type={shape_type}): {e}. Falling back to BVH.",
                                    NewtonWarning,
                                    stacklevel=3,
                                )
                                tex_data = create_empty_texture_sdf_data()
                                c_tex = None
                                s_tex = None
                            compact_texture_sdf_data.append(tex_data)
                            compact_texture_sdf_coarse_textures.append(c_tex)
                            compact_texture_sdf_subgrid_textures.append(s_tex)
                            compact_texture_sdf_subgrid_start_slots.append(
                                tex_data.subgrid_start_slots if c_tex is not None else None
                            )

            # Handle force_sdf mesh/convex requests not provisioned by the explicit-SDF pass above.
            # Build in unscaled mesh space (scale_baked=False); eval_shape_sdf applies shape scale
            # at query time. Construction failures leave the SDF unprovisioned, which a full-surface
            # CollisionPipeline rejects rather than silently degrading.
            if any(self.shape_force_sdf):
                wt_sdf_cache = {}
                force_sdf_candidates = np.flatnonzero(
                    ((shape_flags_arr & ShapeFlags.COLLIDE_PARTICLES) != 0)
                    & ((shape_type_arr == GeoType.MESH) | (shape_type_arr == GeoType.CONVEX_MESH))
                )
                for i in force_sdf_candidates.tolist():
                    if shape_sdf_index[i] >= 0 or self.shape_source[i] is None or not self.shape_force_sdf[i]:
                        continue
                    src = self.shape_source[i]
                    sdf_padding_i = self.shape_sdf_padding[i]
                    wt_margin = sdf_padding_i if sdf_padding_i is not None else float(shape_gap_arr[i])
                    # Mirror the rigid SDF cache key: shapes sharing one Mesh get distinct SDFs when any
                    # baked generation parameter differs (margin/narrow-band/resolution/voxel/format).
                    # scale stays out (scale_baked=False applies it at query time; the rigid path bakes it).
                    src_key = (
                        id(src),
                        wt_margin,
                        tuple(self.shape_sdf_narrow_band_range[i]),
                        self.shape_sdf_target_voxel_size[i],
                        self.shape_sdf_max_resolution[i],
                        self.shape_sdf_texture_format[i],
                    )
                    if src_key in wt_sdf_cache:
                        shape_sdf_index[i] = wt_sdf_cache[src_key]
                        continue
                    try:
                        wt_wp_mesh = wp.Mesh(
                            points=wp.array(
                                np.asarray(src.vertices, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device
                            ),
                            indices=wp.array(
                                np.asarray(src.indices, dtype=np.int32).reshape(-1), dtype=wp.int32, device=device
                            ),
                            support_winding_number=True,
                        )
                        wt_tex_data, wt_c_tex, wt_s_tex = create_texture_sdf_from_mesh(
                            wt_wp_mesh,
                            margin=wt_margin,
                            narrow_band_range=tuple(self.shape_sdf_narrow_band_range[i]),
                            max_resolution=(self.shape_sdf_max_resolution[i] or 64),
                            target_voxel_size=self.shape_sdf_target_voxel_size[i],
                            quantization_mode=_tex_fmt_map[self.shape_sdf_texture_format[i]],
                            scale_baked=False,
                            device=device,
                            paired_samples=sdf_texture_paired_samples,
                        )
                    except Exception as e:
                        warnings.warn(
                            f"Full-surface SDF construction failed for mesh shape {i} ({e}); it falls "
                            "back to the legacy per-particle soft-contact path.",
                            NewtonWarning,
                            stacklevel=3,
                        )
                        continue
                    wt_idx = len(compact_texture_sdf_data)
                    wt_sdf_cache[src_key] = wt_idx
                    shape_sdf_index[i] = wt_idx
                    compact_texture_sdf_data.append(wt_tex_data)
                    compact_texture_sdf_coarse_textures.append(wt_c_tex)
                    compact_texture_sdf_subgrid_textures.append(wt_s_tex)
                    compact_texture_sdf_subgrid_start_slots.append(
                        wt_tex_data.subgrid_start_slots if wt_c_tex is not None else None
                    )

            # A separate shell beyond the far wall face must not determine the
            # support of the penetrating shell. Check only potential probes.
            recovery_probe_by_source = {}
            closed_sdf_shapes = (shape_sdf_index >= 0) & ((shape_mesh_properties & int(MeshProperties.WATERTIGHT)) != 0)
            for i in np.flatnonzero(closed_sdf_shapes):
                if compact_texture_sdf_coarse_textures[shape_sdf_index[i]] is None:
                    continue
                source = int(geo_sources[i])
                if source not in recovery_probe_by_source:
                    mesh = generated_shape_sources[i]
                    recovery_probe_by_source[source] = (
                        len(mesh.vertices) <= 4096 and len(split_mesh_components(mesh)) == 1
                    )
                if recovery_probe_by_source[source]:
                    shape_mesh_properties[i] |= int(MeshProperties.RECOVERY_PROBE)
            m._shape_mesh_properties = wp.array(shape_mesh_properties, dtype=wp.int32, device=device)
            m._shape_sdf_index = wp.array(shape_sdf_index, dtype=wp.int32, device=device)
            m._texture_sdf_data = (
                wp.array(compact_texture_sdf_data, dtype=TextureSDFData, device=device)
                if compact_texture_sdf_data
                else wp.array([], dtype=TextureSDFData, device=device)
            )
            m._texture_sdf_coarse_textures = compact_texture_sdf_coarse_textures
            m._texture_sdf_subgrid_textures = compact_texture_sdf_subgrid_textures
            m._texture_sdf_subgrid_start_slots = compact_texture_sdf_subgrid_start_slots

            # ---------------------
            # heightfield collision data
            hfield_indices = np.flatnonzero(shape_type_arr == GeoType.HFIELD)
            hfield_count = int(len(hfield_indices))
            m.heightfield_count = hfield_count
            if hfield_count > 1:
                warnings.warn(
                    "Heightfield-vs-heightfield collision is not supported; "
                    "contacts between heightfield pairs will be skipped.",
                    NewtonWarning,
                    stacklevel=3,
                )
            from ..utils.heightfield import HeightfieldData, create_empty_heightfield_data  # noqa: PLC0415

            compact_heightfield_data = []
            elevation_chunks = []
            shape_heightfield_index = np.full(max(n_shapes, 1), -1, dtype=np.int32)
            offset = 0
            if hfield_count > 0:
                for i in hfield_indices.tolist():
                    if self.shape_source[i] is not None:
                        hf = self.shape_source[i]
                        hd = HeightfieldData()
                        hd.data_offset = offset
                        hd.nrow = hf.nrow
                        hd.ncol = hf.ncol
                        # Bake the per-instance scale into the extents so narrow-phase
                        # collision (which reads from HeightfieldData) apply
                        # scale consistently. ``abs`` on hx/hy because the
                        # parallel-slab checks assume non-negative planar extents;
                        # z uses raw multiplication so ``sz < 0`` inverts the surface
                        # (``min_z > max_z`` already encodes an inverted heightfield).
                        sx = float(shape_scale_arr[i, 0])
                        sy = float(shape_scale_arr[i, 1])
                        sz = float(shape_scale_arr[i, 2])
                        hd.hx = abs(hf.hx * sx)
                        hd.hy = abs(hf.hy * sy)
                        hd.min_z = hf.min_z * sz
                        hd.max_z = hf.max_z * sz
                        shape_heightfield_index[i] = len(compact_heightfield_data)
                        compact_heightfield_data.append(hd)
                        elevation_chunks.append(hf.data.flatten())
                        offset += hf.nrow * hf.ncol

            m.shape_heightfield_index = wp.array(
                shape_heightfield_index,
                dtype=wp.int32,
                device=device,
            )
            m.heightfield_data = (
                wp.array(compact_heightfield_data, dtype=HeightfieldData, device=device)
                if compact_heightfield_data
                else wp.array([create_empty_heightfield_data()], dtype=HeightfieldData, device=device)
            )
            m.heightfield_elevations = (
                wp.array(np.concatenate(elevation_chunks), dtype=wp.float32, device=device)
                if elevation_chunks
                else wp.zeros(1, dtype=wp.float32, device=device)
            )

            # ---------------------
            # mesh edges (packed array + per-shape slice)

            shape_edge_ranges = np.empty((max(n_shapes, 1), 2), dtype=np.int32)
            shape_edge_ranges[:, 0] = -1
            shape_edge_ranges[:, 1] = 0
            edge_chunks = []
            edge_center_chunks = []
            edge_half_chunks = []
            edge_offset = 0
            edge_cache = {}  # mesh python id → (start, count)

            if n_shapes > 0:
                edge_candidate_indices = np.flatnonzero(
                    (
                        (shape_type_arr == GeoType.MESH)
                        | (shape_type_arr == GeoType.CONVEX_MESH)
                        | (shape_type_arr == GeoType.BOX)
                    )
                    & ((shape_flags_arr & ShapeFlags.COLLIDE_SHAPES) != 0)
                )
                for i in edge_candidate_indices.tolist():
                    mesh = generated_shape_sources[i]
                    if mesh is None:
                        continue
                    deferred_edges = deferred_collision_edges.get(i)
                    if deferred_edges is not None:
                        mesh_key = ("deferred", id(deferred_edges), id(mesh))
                    else:
                        mesh_key = id(mesh)
                    if mesh_key in edge_cache:
                        shape_edge_ranges[i] = edge_cache[mesh_key]
                    else:
                        # ``Mesh.build_sdf()`` caches a simplified edge set on
                        # the mesh for SDF-mesh contact generation; fall back
                        # to the full edge list otherwise.
                        if deferred_edges is not None:
                            edges = deferred_edges
                        elif mesh._collision_edges is not None:
                            edges = mesh._collision_edges
                        else:
                            edges = mesh.edges  # lazily computed and cached on the Mesh
                        start = edge_offset
                        count = len(edges)
                        edge_chunks.append(edges)
                        if count > 0:
                            # Unscaled: kernels apply the live shape_scale when reading these edges.
                            vertices = np.asarray(mesh.vertices, dtype=np.float32)
                            edge_v0 = vertices[edges[:, 0]]
                            edge_v1 = vertices[edges[:, 1]]
                            edge_halves = np.ascontiguousarray((edge_v1 - edge_v0) * 0.5, dtype=np.float32)
                            edge_centers = np.ascontiguousarray((edge_v0 + edge_v1) * 0.5, dtype=np.float32)
                            edge_radii = np.linalg.norm(edge_halves, axis=1, keepdims=True)
                            canonical_edges = mesh._canonical_vertex_ids()[edges].reshape(-1)
                            endpoint_indices = np.arange(2 * count, dtype=np.int64)
                            first_endpoint = np.full(int(canonical_edges.max()) + 1, 2 * count, dtype=np.int64)
                            np.minimum.at(first_endpoint, canonical_edges, endpoint_indices)
                            owns_endpoint = (first_endpoint[canonical_edges] == endpoint_indices).reshape(-1, 2)
                            # Zero remains the legacy "both endpoints owned" encoding.
                            corner_ownership = (
                                4.0 + owns_endpoint[:, 0].astype(np.float32) + 2.0 * owns_endpoint[:, 1]
                            ).reshape(-1, 1)
                            edge_center_chunks.append(
                                np.ascontiguousarray(
                                    np.concatenate((edge_centers, edge_radii), axis=1), dtype=np.float32
                                )
                            )
                            edge_half_chunks.append(
                                np.ascontiguousarray(np.concatenate((edge_halves, corner_ownership), axis=1))
                            )
                        edge_offset += count
                        entry = (start, count)
                        edge_cache[mesh_key] = entry
                        shape_edge_ranges[i] = entry

            m._shape_edge_range = wp.array(
                shape_edge_ranges,
                dtype=wp.vec2i,
                device=device,
            )
            m._mesh_edge_indices = (
                wp.array(np.concatenate(edge_chunks), dtype=wp.vec2i, device=device)
                if edge_offset > 0
                else wp.zeros(1, dtype=wp.vec2i, device=device)
            )
            m._mesh_edge_centers = (
                wp.array(np.concatenate(edge_center_chunks), dtype=wp.vec4, device=device)
                if edge_offset > 0
                else wp.zeros(1, dtype=wp.vec4, device=device)
            )
            m._mesh_edge_halves = (
                wp.array(np.concatenate(edge_half_chunks), dtype=wp.vec4, device=device)
                if edge_offset > 0
                else wp.zeros(1, dtype=wp.vec4, device=device)
            )

            # Variant shape rows got their collision data above like shapes; move them to the variant
            # table so that the shape arrays, counts, and labels hold real shapes only.
            shape_count = self._variant_shape_rows.split(self, m)

            # ---------------------
            # springs

            def _to_wp_array(data, dtype, requires_grad):
                if len(data) == 0:
                    return None
                return wp.array(data, dtype=dtype, requires_grad=requires_grad)

            _set_arrays(Model.AttributeFrequency.SPRING, empty_as_none=True)

            # ---------------------
            # cameras

            m.camera_count = self.camera_count
            m.camera_label = list(self.camera_label)
            m.camera_world = wp.array(self.camera_world, dtype=wp.int32)
            m.camera_body = wp.array(self.camera_body, dtype=wp.int32)
            m.camera_transform = wp.array(self.camera_transform, dtype=wp.transformf)
            m.camera_lens_type = wp.array(self.camera_lens_type, dtype=wp.int32)
            m.camera_focal_length = wp.array(self.camera_focal_length, dtype=wp.float32)
            m.camera_aperture = wp.array(self.camera_aperture, dtype=wp.vec2f)
            m.camera_aperture_offset = wp.array(self.camera_aperture_offset, dtype=wp.vec2f)
            m.camera_clipping_range = wp.array(self.camera_clipping_range, dtype=wp.vec2f)
            m.camera_pixel_aspect_ratio = wp.array(self.camera_pixel_aspect_ratio, dtype=wp.float32)

            # ---------------------
            # lights

            m.light_count = self.light_count
            m.light_label = list(self.light_label)
            m.light_world = wp.array(self.light_world, dtype=wp.int32)
            m.light_body = wp.array(self.light_body, dtype=wp.int32)
            m.light_transform = wp.array(self.light_transform, dtype=wp.transformf)
            m.light_type = wp.array(self.light_type, dtype=wp.int32)
            m.light_color = wp.array(self.light_color, dtype=wp.vec3f)
            m.light_intensity = wp.array(self.light_intensity, dtype=wp.float32)
            m.light_attenuation = wp.array(self.light_attenuation, dtype=wp.vec3f)
            m.light_cone_angle = wp.array(self.light_cone_angle, dtype=wp.float32)
            m.light_cone_softness = wp.array(self.light_cone_softness, dtype=wp.float32)
            m.light_focus = wp.array(self.light_focus, dtype=wp.float32)
            m.light_cast_shadow = wp.array(self.light_cast_shadow, dtype=wp.bool)
            m.light_enabled = wp.array(self.light_enabled, dtype=wp.bool)

            # ---------------------
            # tendons

            tendon_count = len(self.tendon_start)
            m.tendon_label = list(self.tendon_label)
            m.tendon_world = wp.array(self.tendon_world, dtype=int)
            guide_count = len(self.tendon_guide_body)
            seg_count = len(self.tendon_segment_rest_length)

            if tendon_count > 0:
                tendon_end = [*self.tendon_start[1:], guide_count]
                for tendon_idx, (start, end) in enumerate(zip(self.tendon_start, tendon_end, strict=True)):
                    if end - start < 2:
                        raise ValueError(f"Tendon {tendon_idx} must contain at least two guides")
                    if (self.tendon_guide_flags[end - 1] & int(TendonGuideFlags.DYNAMIC)) != 0:
                        raise ValueError("A dynamic ROLLER tendon guide must have guides on both sides")

                tendon_start = [*self.tendon_start, guide_count]
                m.tendon_start = wp.array(tendon_start, dtype=wp.int32)
                # Each preceding open tendon has one fewer segment than guides.
                m.tendon_segment_start = wp.array([g - t for t, g in enumerate(tendon_start)], dtype=wp.int32)
                m.tendon_guide_body = wp.array(self.tendon_guide_body, dtype=wp.int32)
                m.tendon_guide_type = wp.array(self.tendon_guide_type, dtype=wp.int32)
                m.tendon_guide_radius = wp.array(
                    self.tendon_guide_radius, dtype=wp.float32, requires_grad=requires_grad
                )
                m.tendon_guide_orientation = wp.array(self.tendon_guide_orientation, dtype=wp.int32)
                m.tendon_guide_mu = wp.array(self.tendon_guide_mu, dtype=wp.float32, requires_grad=requires_grad)
                m.tendon_guide_flags = wp.array(self.tendon_guide_flags, dtype=wp.int32)
                m.tendon_guide_offset = wp.array(self.tendon_guide_offset, dtype=wp.vec3)
                m.tendon_guide_axis = wp.array(self.tendon_guide_axis, dtype=wp.vec3)
                m.tendon_segment_compliance = wp.array(
                    self.tendon_segment_compliance, dtype=wp.float32, requires_grad=requires_grad
                )
                m.tendon_segment_damping = wp.array(
                    self.tendon_segment_damping, dtype=wp.float32, requires_grad=requires_grad
                )
                m.tendon_segment_rest_length = wp.array(
                    self.tendon_segment_rest_length, dtype=wp.float32, requires_grad=requires_grad
                )

            m.tendon_count = tendon_count
            m.tendon_guide_count = guide_count
            m.tendon_segment_count = seg_count

            # ---------------------
            # particle-body attachments

            m.attachment_particle_body_body = _to_wp_array(
                self.attachment_particle_body_body, wp.int32, requires_grad=False
            )
            m.attachment_particle_body_particle = _to_wp_array(
                self.attachment_particle_body_particle, wp.int32, requires_grad=False
            )
            m.attachment_particle_body_body_point = _to_wp_array(
                self.attachment_particle_body_body_point, wp.vec3, requires_grad=requires_grad
            )
            m.attachment_particle_body_stiffness = _to_wp_array(
                self.attachment_particle_body_stiffness, wp.float32, requires_grad=requires_grad
            )
            m.attachment_particle_body_damping = _to_wp_array(
                self.attachment_particle_body_damping, wp.float32, requires_grad=requires_grad
            )
            m.attachment_particle_body_enabled = _to_wp_array(
                self.attachment_particle_body_enabled, wp.bool, requires_grad=False
            )
            m.attachment_particle_body_world = _to_wp_array(
                self.attachment_particle_body_world, wp.int32, requires_grad=False
            )

            # ---------------------
            # triangles

            _set_arrays(Model.AttributeFrequency.TRIANGLE, empty_as_none=True)

            # ---------------------
            # edges

            _set_arrays(Model.AttributeFrequency.EDGE, empty_as_none=True)
            # Build the soft-mesh adjacency from the accumulated bending edges and triangles:
            # keep the builder's edge numbering (it stays aligned with the bending materials) and
            # derive the edge/triangle maps against the final triangles.
            edge_indices = (
                np.array(self.edge_indices, dtype=np.int32).reshape(-1, 4)
                if len(self.edge_indices) > 0
                else np.empty((0, 4), dtype=np.int32)
            )
            m.soft_mesh_adjacency = MeshAdjacency(
                tri_indices=self.tri_indices,
                edge_indices=edge_indices,
                spring_indices=self.spring_indices,
                tet_indices=self.tet_indices,
            )
            # Build the vertex adjacency (cheap) and upload one device copy here, so every consumer
            # (VBD solver, collision pipeline) shares a single MeshAdjacencyData rather than each
            # running init_vertex_adjacency + .to() itself.
            m.soft_mesh_adjacency.init_vertex_adjacency(self.particle_count)
            m.soft_mesh_adjacency_device = m.soft_mesh_adjacency.to(device)

            # ---------------------
            # tetrahedra

            _set_arrays(Model.AttributeFrequency.TETRAHEDRON, empty_as_none=True)

            # -----------------------
            # muscles

            # close the muscle waypoint indices
            muscle_start = copy.copy(self.muscle_start)
            muscle_start.append(len(self.muscle_bodies))

            m.muscle_start = wp.array(muscle_start, dtype=wp.int32)
            _set_arrays("muscle")
            _set_arrays("muscle_point")

            # --------------------------------------
            # rigid bodies

            # Apply inertia verification and correction
            # This catches negative masses/inertias and other critical issues.
            # Neither path mutates the builder — corrected values only appear
            # on the returned Model so that finalize() is side-effect-free.
            body_mass = self.body_mass
            body_inertia = self.body_inertia
            if validate_inertia and len(self.body_mass) > 0 and self.validate_inertia_detailed:
                # Use detailed Python validation with per-body warnings on copies of the builder lists.
                body_mass = list(body_mass)
                body_inertia = list(body_inertia)
                for i in range(len(body_mass)):
                    body_label = self.body_label[i] if i < len(self.body_label) else f"body_{i}"
                    new_mass, new_inertia, was_corrected = verify_and_correct_inertia(
                        body_mass[i],
                        body_inertia[i],
                        self.balance_inertia,
                        self.bound_mass,
                        self.bound_inertia,
                        body_label,
                        relative_tolerance=self.inertia_relative_tolerance,
                        absolute_tolerance=self.inertia_absolute_tolerance,
                        correction=self.inertia_correction,
                    )
                    if was_corrected:
                        body_mass[i] = new_mass
                        body_inertia[i] = new_inertia

            m.body_mass = wp.array(body_mass, dtype=wp.float32, requires_grad=requires_grad)
            m.body_inv_mass = wp.empty(len(body_mass), dtype=wp.float32, requires_grad=requires_grad)
            m.body_inertia = warp_array_from_values(body_inertia, dtype=wp.mat33, requires_grad=requires_grad)
            m.body_inv_inertia = wp.empty(len(body_mass), dtype=wp.mat33, requires_grad=requires_grad)

            if validate_inertia and len(self.body_mass) > 0 and not self.validate_inertia_detailed:
                # Use fast Warp kernel validation, correcting the Model arrays in place on device.
                correction_count = wp.zeros(1, dtype=wp.int32)
                wp.launch(
                    kernel=validate_and_correct_inertia_kernel,
                    dim=len(self.body_mass),
                    inputs=[
                        m.body_mass,
                        m.body_inertia,
                        self.balance_inertia,
                        self.bound_mass if self.bound_mass is not None else 0.0,
                        self.bound_inertia if self.bound_inertia is not None else 0.0,
                        self.inertia_relative_tolerance,
                        self.inertia_absolute_tolerance,
                        self.inertia_correction,
                        correction_count,
                    ],
                )

                # Check if any corrections were made (single int transfer)
                num_corrections = int(correction_count.numpy()[0])
                if num_corrections > 0:
                    warnings.warn(
                        f"Inertia validation corrected {num_corrections} bodies. "
                        f"Set validate_inertia_detailed=True for detailed per-body warnings.",
                        NewtonWarning,
                        stacklevel=3,
                    )

            if len(body_mass) > 0:
                # Stored builder inverses can be stale after edits or importer overrides.
                # Compute from the final properties even when validation is skipped.
                wp.launch(
                    compute_body_inverses_kernel,
                    dim=len(body_mass),
                    inputs=[m.body_mass, m.body_inertia],
                    outputs=[m.body_inv_mass, m.body_inv_inertia],
                )

            _set_arrays(
                Model.AttributeFrequency.BODY,
                exclude=("body_mass", "body_inv_mass", "body_inertia", "body_inv_inertia"),
            )
            m.body_label = self.body_label

            # body colors
            if self.body_color_groups:
                body_colors = np.empty(self.body_count, dtype=int)
                for color in range(len(self.body_color_groups)):
                    body_colors[self.body_color_groups[color]] = color
                m.body_colors = wp.array(body_colors, dtype=int)
                m.body_color_groups = [wp.array(group, dtype=int) for group in self.body_color_groups]

            # joints
            m._has_rod_joints = JointType.ROD in self.joint_type  # pyright: ignore[reportPrivateUsage]
            joint_parent_np = np.asarray(self.joint_parent, dtype=np.int32)
            joint_child_np = np.asarray(self.joint_child, dtype=np.int32)
            joint_articulation_np = np.asarray(self.joint_articulation, dtype=np.int32)

            m.joint_type = wp.array(self.joint_type, dtype=wp.int32)
            m.joint_dof_dim = wp.array(np.array(self.joint_dof_dim), dtype=wp.int32, ndim=2)
            m.joint_label = self.joint_label
            _set_arrays(Model.AttributeFrequency.JOINT)
            _set_arrays(Model.AttributeFrequency.JOINT_COORD)
            _set_arrays(Model.AttributeFrequency.JOINT_DOF)
            # compute joint ancestors
            parent_joint = _build_joint_ancestor(joint_parent_np, joint_child_np, joint_articulation_np)
            m.joint_ancestor = wp.array(parent_joint, dtype=wp.int32)
            m.joint_mimic_joint = wp.array(self.joint_mimic_joint, dtype=wp.int32)
            m.joint_mimic_coeffs = wp.array(self.joint_mimic_coeffs, dtype=wp.vec2)

            # 'close' the start index arrays with a sentinel value
            joint_q_start = copy.copy(self.joint_q_start)
            joint_q_start.append(self.joint_coord_count)
            joint_qd_start = copy.copy(self.joint_qd_start)
            joint_qd_start.append(self.joint_dof_count)
            articulation_start = copy.copy(self.articulation_start)
            articulation_start.append(self.joint_count)
            articulation_end = copy.copy(self.articulation_end)

            # Compute max joints and dofs per articulation for IK/Jacobian kernel launches
            max_joints_per_articulation = 0
            max_dofs_per_articulation = 0
            for art_idx in range(len(self.articulation_start)):
                joint_start = articulation_start[art_idx]
                joint_end = articulation_end[art_idx]
                num_joints = joint_end - joint_start
                max_joints_per_articulation = max(max_joints_per_articulation, num_joints)
                # Compute dofs for this articulation
                dof_start = joint_qd_start[joint_start]
                dof_end = joint_qd_start[joint_end]
                num_dofs = dof_end - dof_start
                max_dofs_per_articulation = max(max_dofs_per_articulation, num_dofs)

            m.joint_q_start = wp.array(joint_q_start, dtype=wp.int32)
            m.joint_qd_start = wp.array(joint_qd_start, dtype=wp.int32)
            m.articulation_start = wp.array(articulation_start, dtype=wp.int32)
            m.articulation_end = wp.array(articulation_end, dtype=wp.int32)

            # Serial ordering is local to each articulation, even when shared
            # bodies or non-tree articulations disable the tiled schedule.
            fk_joint_order = _build_fk_joint_order(
                joint_parent_np,
                joint_child_np,
                joint_articulation_np,
                parent_joint,
                articulation_start,
                articulation_end,
            )
            if fk_joint_order is not None:
                m._fk_joint_order = wp.array(fk_joint_order, dtype=wp.int32)

            from .articulation_cuda import FK_TILE_MAX_LEVEL_WIDTH  # noqa: PLC0415

            fk_topology = _build_fk_level_topology(
                self.articulation_count,
                joint_articulation_np,
                joint_parent_np,
                joint_child_np,
            )
            # Non-tree articulations and levels beyond the tile kernel's
            # shared-memory staging capacity retain the serial FK path.
            if fk_topology is not None:
                (
                    fk_articulation_level_start,
                    fk_level_joint_start,
                    fk_level_joints,
                    fk_level_parent_pos,
                ) = fk_topology
                fk_level_capacity = int(np.max(np.diff(fk_level_joint_start), initial=1))
                if fk_level_capacity <= FK_TILE_MAX_LEVEL_WIDTH:
                    m._fk_articulation_level_start = wp.array(fk_articulation_level_start, dtype=wp.int32)
                    m._fk_level_joint_start = wp.array(fk_level_joint_start, dtype=wp.int32)
                    m._fk_level_joints = wp.array(fk_level_joints, dtype=wp.int32)
                    m._fk_level_parent_pos = wp.array(fk_level_parent_pos, dtype=wp.int32)
                    m._fk_level_capacity = fk_level_capacity
            m.articulation_label = self.articulation_label
            _set_arrays(Model.AttributeFrequency.ARTICULATION)
            m.max_joints_per_articulation = max_joints_per_articulation
            m.max_dofs_per_articulation = max_dofs_per_articulation

            # Snapshot identities so later builder edits cannot change model inspection.
            for family, references in self._BUILDER_GROUP_REFERENCES.items():
                labels = list(getattr(self, f"{family}_label"))
                setattr(m, f"{family}_label", labels)
                setattr(m, f"{family}_count", len(labels))
                setattr(m, f"{family}_world", wp.array(getattr(self, f"{family}_world"), dtype=wp.int32))
                for suffix in references:
                    setattr(m, f"{family}_{suffix}", wp.array(getattr(self, f"_{family}_{suffix}"), dtype=wp.int32))

            # ---------------------
            # Ensure the ``mujoco`` namespace exists so the equality-constraint count (set below)
            # can live on it. The per-row ``equality_constraint_*`` arrays are materialized by the
            # standard custom-attribute pipeline below, which is exempted from the zero-count skip
            # for this frequency so the arrays stay shape-stable (empty) even with no constraints.
            if not hasattr(m, "mujoco"):
                m.mujoco = Model.AttributeNamespace("mujoco")

            # ---------------------
            # per-world start indices
            m.particle_world_start = wp.array(self.particle_world_start, dtype=wp.int32)
            m.body_world_start = wp.array(self.body_world_start, dtype=wp.int32)
            # Variant shape rows were counted as global shapes, in the leading block when no world
            # shape precedes them; no start lies beyond the real shapes.
            m.shape_world_start = wp.array(
                [min(start, shape_count) for start in self.shape_world_start], dtype=wp.int32
            )
            m.joint_world_start = wp.array(self.joint_world_start, dtype=wp.int32)
            m.articulation_world_start = wp.array(self.articulation_world_start, dtype=wp.int32)
            m.joint_dof_world_start = wp.array(self.joint_dof_world_start, dtype=wp.int32)
            m.joint_coord_world_start = wp.array(self.joint_coord_world_start, dtype=wp.int32)
            m.joint_constraint_world_start = wp.array(self.joint_constraint_world_start, dtype=wp.int32)

            # ---------------------
            # counts
            m.joint_count = self.joint_count
            m.joint_dof_count = self.joint_dof_count
            m.joint_coord_count = self.joint_coord_count
            m.joint_constraint_count = self.joint_constraint_count
            m.particle_count = len(self.particle_q)
            m.body_count = self.body_count
            m.shape_count = shape_count
            m.tri_count = len(self.tri_poses)
            m.tet_count = len(self.tet_poses)
            m.edge_count = len(self.edge_rest_angle)
            m.spring_count = len(self.spring_rest_length)
            m.attachment_particle_body_count = self.attachment_particle_body_count
            m.muscle_count = len(self.muscle_start)
            m.articulation_count = len(self.articulation_start)
            m.mujoco.equality_constraint_count = self._equality_constraint_count
            m.mujoco.equality_constraint_world_start = wp.array(self._equality_constraint_world_start, dtype=wp.int32)
            m.actuator_count = self.actuator_count

            m._shape_contact_pair_data = _ShapeContactPairs(
                self.shape_body[:shape_count],
                self.shape_world[:shape_count],
                self.shape_collision_group[:shape_count],
                self.shape_flags[:shape_count],
                shape_collision_filter_packed,
                self.world_count,
            )
            pair_counts = m._shape_contact_pair_data.counts
            pair_counts.setflags(write=False)
            m._shape_contact_pair_counts[None] = pair_counts
            m._shape_contact_pair_count = int(pair_counts.sum())

            # enable ground plane
            m.up_axis = self.up_axis

            # Local worlds followed by a distinct entry for global world -1.
            global_gravity = self._gravity_as_vector()
            local_gravity = self.world_gravity or [global_gravity] * self.world_count
            gravity_vecs = [*local_gravity, global_gravity]
            m.gravity = wp.array(
                gravity_vecs,
                dtype=wp.vec3,
                device=device,
                requires_grad=requires_grad,
            )

            # Create actuators from accumulated entries
            from ..actuators.actuator import Actuator  # noqa: PLC0415
            from ..actuators.clamping.clamping_current_duty import ClampingCurrentDuty  # noqa: PLC0415
            from ..actuators.command_interfaces.command_interface_delay import CommandInterfaceDelay  # noqa: PLC0415

            m.actuators = []
            with_power_supply = self._actuators_with_power_supply()
            for entry in self._actuator_entries.values():
                num_entry_actuators = len(entry.indices)
                for name, values in (
                    ("pos_indices", entry.pos_indices),
                    ("command_interface_args", entry.command_interface_args),
                    ("motor_args", entry.motor_args),
                    ("sensor_args", entry.sensor_args),
                    ("transmission_args", entry.transmission_args),
                ):
                    if values and len(values) != num_entry_actuators:
                        raise ValueError(
                            f"ActuatorEntry of {entry.drive_class.__name__}: {name} has {len(values)} entries "
                            f"for {num_entry_actuators} actuators"
                        )
                for name, values, count, kind in (
                    ("index", entry.indices, self.joint_dof_count, "DOFs"),
                    ("pos_index", entry.pos_indices, self.joint_coord_count, "joint coordinates"),
                ):
                    _check_actuator_index_range(name, values, count, kind, entry.actuator_indices)
                indices = self._build_joint_index_array(entry.indices, device)

                pos_indices_arg = None
                if entry.pos_indices != entry.indices:
                    pos_indices_arg = self._build_joint_index_array(entry.pos_indices, device)

                # Build control from stacked per-DOF arrays + shared kwargs
                control_arrays = self._stack_args_to_arrays(
                    entry.drive_args, device=device, requires_grad=requires_grad
                )
                control = entry.drive_class(**control_arrays, **entry.drive_shared_kwargs)

                # Build the command interface from per-DOF arrays + shared kwargs
                command_interface_obj = None
                if entry.command_interface_class is not None and not (
                    not entry.command_interface_args
                    and not entry.command_interface_shared_kwargs
                    and issubclass(entry.command_interface_class, CommandInterfaceDelay)
                ):
                    command_interface_args = [dict(args) for args in entry.command_interface_args]
                    command_interface_kwargs = dict(entry.command_interface_shared_kwargs)
                    if issubclass(entry.command_interface_class, CommandInterfaceDelay) and command_interface_args:
                        command_interface_kwargs["max_delay"] = max(
                            max(args.pop("max_delay", 1), args["delay_steps"]) for args in command_interface_args
                        )
                    command_interface_arrays = self._stack_args_to_arrays(
                        command_interface_args,
                        device=device,
                        requires_grad=requires_grad,
                        default_dtype=wp.int32,
                    )
                    command_interface_obj = entry.command_interface_class(
                        **command_interface_arrays, **command_interface_kwargs
                    )

                sensor_obj = None
                if entry.sensor_class is not None:
                    sensor_args_per_actuator = [dict(args) for args in entry.sensor_args]
                    index_arrays = {}
                    for name in entry.sensor_class.JOINT_PARAMS:
                        for key in (f"{name}_indices", f"{name}_pos_indices"):
                            index_arrays[key] = self._build_index_array(
                                [args.pop(key) for args in sensor_args_per_actuator], device
                            )
                    sensor_arrays = self._stack_args_to_arrays(
                        sensor_args_per_actuator, device=device, requires_grad=requires_grad, default_dtype=wp.int32
                    )
                    sensor_obj = entry.sensor_class(**sensor_arrays, **index_arrays, **entry.sensor_shared_kwargs)

                motor_obj = None
                if entry.motor_class is not None:
                    motor_arrays = self._stack_args_to_arrays(
                        entry.motor_args, device=device, requires_grad=requires_grad
                    )
                    motor_obj = entry.motor_class(**motor_arrays, **entry.motor_shared_kwargs)
                    missing = [
                        row
                        for row, args in zip(entry.actuator_indices, entry.motor_args, strict=False)
                        if args.get("use_power_supply") and row not in with_power_supply
                    ]
                    if missing:
                        warnings.warn(
                            f"{entry.motor_class.__name__} draws from a power supply, but actuator(s) {missing} "
                            "have no power supply; their supply voltage stays 0 V",
                            NewtonWarning,
                            stacklevel=2,
                        )

                # Build clamping objects from per-DOF arrays + shared kwargs
                clamping_objs = []
                for i, (comp_class, shared_kw) in enumerate(
                    zip(entry.clamping_classes, entry.clamping_shared_kwargs, strict=True)
                ):
                    comp_args_per_actuator = [per_act[i] for per_act in entry.clamping_args]
                    if issubclass(comp_class, ClampingCurrentDuty):
                        comp_args_per_actuator = ClampingCurrentDuty._complete_estimates(
                            comp_args_per_actuator, entry.motor_args
                        )
                    comp_arrays = self._stack_args_to_arrays(
                        comp_args_per_actuator, device=device, requires_grad=requires_grad
                    )
                    clamping_objs.append(comp_class(**comp_arrays, **shared_kw))

                transmission_obj = None
                if entry.transmission_class is not None:
                    transmission_arrays = {
                        key: self._stack_joint_args_to_array(
                            [args[key] for args in entry.transmission_args], device, requires_grad
                        )
                        for key in (entry.transmission_args[0] if entry.transmission_args else ())
                    }
                    transmission_obj = entry.transmission_class(
                        **transmission_arrays, **entry.transmission_shared_kwargs
                    )

                has_rows = len(entry.actuator_indices) == len(entry.indices)
                actuator = Actuator(
                    indices=indices,
                    control=control,
                    clamping=clamping_objs if clamping_objs else None,
                    pos_indices=pos_indices_arg,
                    requires_grad=requires_grad,
                    command_interface=command_interface_obj,
                    motor=motor_obj,
                    sensor=sensor_obj,
                    transmission=transmission_obj,
                    actuator_indices=self._build_index_array(entry.actuator_indices, device) if has_rows else None,
                )

                actuator.register_custom_attributes(self)
                m.actuators.append(actuator)

            m.power_supplies = []
            for entry in self._power_supply_entries.values():
                actuator_counts = [len(actuators) for actuators in entry.actuators]
                m.power_supplies.append(
                    entry.power_supply_class(
                        **entry.power_supply_class.stack(entry.args, device=device, requires_grad=requires_grad),
                        load_start=wp.array(
                            np.concatenate(([0], np.cumsum(actuator_counts))), dtype=wp.int32, device=device
                        ),
                        loads=wp.array(
                            [actuator for actuators in entry.actuators for actuator in actuators],
                            dtype=wp.int32,
                            device=device,
                        ),
                        world=wp.array(entry.world, dtype=wp.int32, device=device),
                        world_count=m.world_count,
                    )
                )

            # Add custom attributes onto the model (with lazy evaluation)
            self._resolve_custom_frequency_articulation_owners()

            # Resolve authoritative counts for custom frequencies
            # Use incremental _custom_frequency_counts as primary source, with safety fallback
            custom_frequency_counts: dict[str, int] = dict(self._custom_frequency_counts)
            frequency_max_lens: dict[str, int] = {}  # Track max len(values) per frequency as fallback

            # First pass: collect max len(values) per frequency as fallback
            for _full_key, custom_attr in self.custom_attributes.items():
                freq_key = custom_attr.frequency
                if isinstance(freq_key, str):
                    attr_len = len(custom_attr.values) if custom_attr.values else 0
                    frequency_max_lens[freq_key] = max(frequency_max_lens.get(freq_key, 0), attr_len)

            # Determine authoritative counts: prefer _custom_frequency_counts, fallback to max lens
            for freq_key, max_len in frequency_max_lens.items():
                if freq_key not in custom_frequency_counts:
                    # Safety fallback: use max observed length
                    custom_frequency_counts[freq_key] = max_len

            # Only MODEL attributes are checked here; non-MODEL ones are filled at runtime via
            # _add_custom_attributes. An empty values list opts into defaults and stays silent;
            # partial population (some values, but fewer than the frequency expects) usually
            # signals a missed row, so it warns, unless a placed copy extended the column.
            for full_key, custom_attr in self.custom_attributes.items():
                freq_key = custom_attr.frequency
                if isinstance(freq_key, str) and custom_attr.assignment == Model.AttributeAssignment.MODEL:
                    attr_count = len(custom_attr.values) if custom_attr.values else 0
                    expected_count = custom_frequency_counts[freq_key]
                    if 0 < attr_count < expected_count and full_key not in self._placement_filled_attribute_keys:
                        warnings.warn(
                            f"Custom attribute '{full_key}' has {attr_count} values but frequency '{freq_key}' "
                            f"expects {expected_count}. Missing values will be filled with defaults.",
                            NewtonWarning,
                            stacklevel=3,
                        )

            # Store custom frequency counts on the model for selection.py and other consumers
            m.custom_frequency_counts = custom_frequency_counts

            # Process custom attributes
            for _full_key, custom_attr in self.custom_attributes.items():
                custom_finalizer = self._custom_attribute_model_finalizers.get(_full_key)
                if custom_finalizer is not None:
                    custom_finalizer(self, m, custom_attr)
                    continue

                freq_key = custom_attr.frequency
                count = m._attribute_frequency_count(freq_key)

                # Keep canonical MuJoCo equality attributes shape-stable at zero rows. This lets
                # callers consume ``model.mujoco.equality_constraint_*`` without branching on
                # whether the model contains any equality constraints.
                if count == 0 and freq_key != "mujoco:equality_constraint":
                    continue

                result = custom_attr.build_array(count, device=device, requires_grad=requires_grad)
                m.add_attribute(
                    custom_attr.name,
                    result,
                    freq_key,
                    custom_attr.assignment,
                    custom_attr.namespace,
                    custom_attr.references,
                )
                m._set_attribute_spec(
                    custom_attr.key, replace(m.attribute_specs[custom_attr.key], default=custom_attr.default)
                )
            # Also covers attributes finalized by their own callback.
            for key, custom_attr in self.custom_attributes.items():
                spec = m.attribute_specs.get(key)
                if spec is not None and custom_attr.notify_flags is not None:
                    m._set_attribute_spec(key, replace(spec, notify_flags=custom_attr.notify_flags))

            self._finalize_custom_frequency_metadata(m, device)
            self._variant_shape_rows.finalize(self, m, validate_inertia=validate_inertia)

            for supply in m.power_supplies:
                supply.reset(m, supply.state())

            m.bvh_build_shapes(
                m,
                bvh_constructor=self.default_bvh_cfg.shape_constructor,
                shape_flags=self.default_bvh_cfg.shape_flags,
            )
            m.bvh_build_particles(m)
            return m

    def _iter_validated_shape_collision_filter_pairs(self, pairs):
        shape_count = len(self.shape_type)
        for shape_a, shape_b in pairs:
            if shape_a < 0 or shape_a >= shape_count or shape_b < 0 or shape_b >= shape_count:
                raise ValueError(
                    f"shape_collision_filter_pairs contains invalid pair ({shape_a}, {shape_b}); "
                    f"shape indices must be in [0, {shape_count})."
                )
            yield (shape_a, shape_b) if shape_a <= shape_b else (shape_b, shape_a)

    def _equality_loop_joint_mask(self) -> np.ndarray | None:
        """Mask of the joints that imported MuJoCo equality constraints target, ``None`` without any.

        Such joints (MJCF equality welds and connects imported as loop joints) never place a body;
        see :func:`~newton._src.utils.topology.tree_joint_mask`. The mask comes from
        :func:`~newton._src.solvers.mujoco.equality.equality_loop_joint_mask`, which
        :class:`~newton.solvers.SolverMuJoCo` applies to the finalized rows.
        """
        target_kind_attr = self.custom_attributes.get("mujoco:equality_constraint_target_kind")
        target_attr = self.custom_attributes.get("mujoco:equality_constraint_target")
        if target_kind_attr is None or target_attr is None or not target_attr.values:
            return None
        from ..solvers.mujoco.equality import equality_loop_joint_mask  # noqa: PLC0415

        kinds = target_kind_attr.values or {}
        if not isinstance(kinds, dict):
            kinds = dict(enumerate(kinds))
        targets = target_attr.values
        if not isinstance(targets, dict):
            targets = dict(enumerate(targets))
        rows = [row for row, target in targets.items() if target is not None]
        kind_default = target_kind_attr.default
        return equality_loop_joint_mask(
            [kind_default if kinds.get(row) is None else kinds[row] for row in rows],
            [targets[row] for row in rows],
            self.joint_count,
        )

    def _weld_group_filter_pairs(self) -> np.ndarray:
        """Shape pairs that filtering tree joints add between weld groups, shape [pair_count, 2].

        A joint with ``collision_filter_parent=True`` filters the colliding shapes of its
        child's weld group against those of its parent's weld group. Weld groups are the
        bodies connected by filtering FIXED or zero-DOF tree joints, so a filtering weld joint
        filters its whole group against itself, while a weld with
        ``collision_filter_parent=False`` leaves its parent and child in separate groups: they
        keep colliding, and a joint below one of them filters that side alone. Tree joints come
        from :func:`~newton._src.utils.topology.tree_joint_mask`, shared with
        :class:`~newton.solvers.SolverMuJoCo`: the joints of articulations and the first world
        joint of every other body, never a joint an imported MuJoCo equality constraint targets.
        Loop-closure joints (MJCF equality welds among them) neither weld nor expand, they keep
        their direct pair. Bodies welded to the world form no group, as in MuJoCo, so a joint
        below one of them filters that body alone. Shapes whose
        :attr:`ShapeConfig.collision_filter_parent` is ``False`` take no part.

        The pairs of two bodies that a filtering joint connects directly are not computed here:
        :meth:`add_joint` and :meth:`add_shape` add them to :attr:`shape_collision_filter_pairs`
        in either order, and :meth:`collapse_fixed_joints` completes them for the bodies it
        merges, so edits to that list before :meth:`finalize` stay in effect. This adds the
        remaining pairs, between bodies that weld groups join without a direct joint.
        """
        empty = np.empty((0, 2), dtype=np.int64)
        body_count = self.body_count
        if self.joint_count == 0 or body_count == 0 or self.shape_count == 0:
            return empty
        joint_parent = np.asarray(self.joint_parent, dtype=np.int64)
        joint_child = np.asarray(self.joint_child, dtype=np.int64)
        joint_type = np.asarray(self.joint_type, dtype=np.int64)
        dof_count = np.asarray(self.joint_dof_dim, dtype=np.int64).reshape(-1, 2).sum(axis=1)
        is_tree = tree_joint_mask(
            joint_parent, joint_child, self.joint_articulation, body_count, self._equality_loop_joint_mask()
        )
        joint_filters = np.asarray(self.joint_collision_filter_parent, dtype=bool)
        is_weld = is_tree & ((joint_type == JointType.FIXED) | (dof_count == 0))
        # A weld with collision_filter_parent=False keeps its two bodies in separate groups.
        welded = is_weld & joint_filters & (joint_parent >= 0)
        if not np.any(welded):
            # Every weld group is a single body: the direct pairs already cover the rule.
            return empty

        # Weld root per body: follow the filtering welds upward to the topmost body of the group,
        # MuJoCo's weld id. A body has one tree joint, so at most one weld leads up from it, and
        # pointer jumping over a forest settles within log2(body_count) + 1 rounds. Welds that
        # close a cycle (add_articulation() rejects a body with two parents, not a ring of them)
        # never settle, or settle every body of the ring on itself.
        children = joint_child[welded]
        root = np.arange(body_count, dtype=np.int64)
        root[children] = joint_parent[welded]
        for _ in range(int(np.log2(body_count)) + 2):
            next_root = root[root]
            if np.array_equal(next_root, root):
                break
            root = next_root
        looped = root[root] != root
        looped[children[root[children] == children]] = True
        if np.any(looped):
            raise ValueError(
                f"Fixed or zero-DOF joints form a cycle among bodies {np.flatnonzero(looped).tolist()}; "
                "the tree joints of an articulation must form a tree"
            )

        # A group welded to the world is no group: each of its bodies stands for itself. The body
        # welded to the world is such a group's root.
        world_welded = np.zeros(body_count, dtype=bool)
        world_welded[joint_child[is_weld & (joint_parent < 0)]] = True
        side = np.where(world_welded[root], np.arange(body_count, dtype=np.int64), root)
        side_body_count = np.bincount(side, minlength=body_count)

        shape_body = np.asarray(self.shape_body, dtype=np.int64)
        shape_flags = np.asarray(self.shape_flags, dtype=np.int64)
        takes_part = (shape_body >= 0) & ((shape_flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0)
        takes_part &= np.asarray(self.shape_collision_filter_parent, dtype=bool)
        shapes = np.flatnonzero(takes_part)
        if shapes.shape[0] == 0:
            return empty
        shape_side = side[shape_body[shapes]]
        order = np.argsort(shape_side, kind="stable")
        shapes = shapes[order]
        shape_side = shape_side[order]
        sides = np.arange(body_count, dtype=np.int64)
        side_start = np.searchsorted(shape_side, sides, side="left")
        side_count = np.searchsorted(shape_side, sides, side="right") - side_start

        def product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            """All (left shape, right shape) pairs of each (left side, right side) task."""
            n_left = side_count[left]
            n_right = side_count[right]
            totals = n_left * n_right
            total = int(totals.sum())
            if total == 0:
                return empty
            task = np.repeat(np.arange(totals.shape[0]), totals)
            local = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(totals) - totals, totals)
            index_left, index_right = np.divmod(local, n_right[task])
            return np.column_stack(
                (shapes[side_start[left][task] + index_left], shapes[side_start[right][task] + index_right])
            )

        filtering = np.asarray(self.joint_collision_filter_parent, dtype=bool) & is_tree & (joint_parent >= 0)
        parent_side = side[np.maximum(joint_parent, 0)]
        child_side = side[joint_child]
        # Joints between two groups, where at least one group is more than its direct body.
        across = filtering & (parent_side != child_side)
        across &= (side_body_count[parent_side] > 1) | (side_body_count[child_side] > 1)
        pairs = product(parent_side[across], child_side[across])
        # Filtering joints inside a group (its welds) filter the group against itself; a
        # two-body group is its direct pair already.
        within = filtering & (parent_side == child_side) & (side_body_count[child_side] > 2)
        groups = np.unique(child_side[within])
        if groups.shape[0]:
            clique = product(groups, groups)
            pairs = np.concatenate((pairs, clique[clique[:, 0] < clique[:, 1]]), axis=0)
        if pairs.shape[0] == 0:
            return empty
        # Leave out the pairs of directly joined bodies; the public list holds those.
        direct = joint_filters & (joint_parent >= 0)
        direct_codes = np.minimum(joint_parent[direct], joint_child[direct]) * body_count + np.maximum(
            joint_parent[direct], joint_child[direct]
        )
        body_a = shape_body[pairs[:, 0]]
        body_b = shape_body[pairs[:, 1]]
        codes = np.minimum(body_a, body_b) * body_count + np.maximum(body_a, body_b)
        pairs = pairs[(body_a != body_b) & ~np.isin(codes, direct_codes)]
        return np.sort(pairs, axis=1)

    def _build_shape_collision_filter_packed(self) -> np.ndarray:
        """Build the canonical filter store handed to :class:`Model`.

        Returns:
            Sorted unique packed pair codes ``(shape_a << 32) | shape_b`` with
            ``shape_a <= shape_b``, shape [pair_count].
        """
        filter_pairs = self._shape_collision_filter_pairs
        chunks: list[np.ndarray] = []
        if isinstance(filter_pairs, _BuilderShapeCollisionFilterPairs):
            explicit_pairs = tuple(self._iter_validated_shape_collision_filter_pairs(filter_pairs.explicit_pairs))
            if explicit_pairs:
                chunks.append(np.asarray(explicit_pairs, dtype=np.int64).reshape((-1, 2)))
            blocks = filter_pairs.blocks
            self._validate_compact_shape_collision_filter_blocks(blocks)
            # Replicated blocks share one local-pair template; replay each
            # group of blocks as a single broadcast offset add.
            starts_by_template: dict[int, tuple[np.ndarray, list[int]]] = {}
            for block in blocks:
                entry = starts_by_template.get(id(block.local_pairs))
                if entry is None:
                    template = np.asarray(block.local_pairs, dtype=np.int64).reshape((-1, 2))
                    starts_by_template[id(block.local_pairs)] = (template, [block.shape_start])
                else:
                    entry[1].append(block.shape_start)
            for template, starts in starts_by_template.values():
                offsets = np.asarray(starts, dtype=np.int64)
                chunks.append((template[None, :, :] + offsets[:, None, None]).reshape((-1, 2)))
        else:
            pairs = tuple(self._iter_validated_shape_collision_filter_pairs(filter_pairs))
            if pairs:
                chunks.append(np.asarray(pairs, dtype=np.int64).reshape((-1, 2)))
        weld_pairs = self._weld_group_filter_pairs()
        if weld_pairs.shape[0]:
            chunks.append(weld_pairs)
        if not chunks:
            return np.empty(0, dtype=np.int64)
        all_pairs = np.concatenate(chunks, axis=0)
        codes = _pack_shape_pair_codes(all_pairs[:, 0], all_pairs[:, 1])
        # Sort + mask instead of np.unique: NumPy's hash-based unique for 1-D
        # integers degrades badly on packed pair codes, and searchsorted needs
        # the sorted order anyway.
        codes.sort()
        if codes.shape[0] > 1:
            codes = codes[np.concatenate(([True], codes[1:] != codes[:-1]))]
        return codes

    def _validate_compact_shape_collision_filter_blocks(self, compact_filter_blocks) -> None:
        shape_count = len(self.shape_type)
        validated_templates = set()
        for block in compact_filter_blocks:
            if block.shape_start < 0 or block.shape_count < 0 or block.shape_start + block.shape_count > shape_count:
                raise ValueError(
                    "shape_collision_filter_pairs contains an invalid compact block "
                    f"starting at {block.shape_start} with {block.shape_count} shapes; "
                    f"shape indices must be in [0, {shape_count})."
                )

            template_key = (id(block.local_pairs), block.shape_count)
            if template_key in validated_templates:
                continue

            for shape_a, shape_b in block.local_pairs:
                if shape_a < 0 or shape_a >= block.shape_count or shape_b < 0 or shape_b >= block.shape_count:
                    raise ValueError(
                        f"shape_collision_filter_pairs contains invalid compact pair ({shape_a}, {shape_b}); "
                        f"local shape indices must be in [0, {block.shape_count})."
                    )
            validated_templates.add(template_key)


_ArrayBackedListDescriptor = tuple[Literal["ctypes", "tuple", "list", "ndarray", "scalar"], Any]
_ArrayBackedAttribute = tuple[np.ndarray, _ArrayBackedListDescriptor]


_ARRAY_BACKED_ATTRIBUTE_DTYPES: dict[str, Any] = {
    "particle_q": wp.vec3,
    "particle_qd": wp.vec3,
    "particle_mass": wp.float32,
    "particle_radius": wp.float32,
    "particle_flags": wp.int32,
    "particle_world": wp.int32,
    "shape_transform": wp.transform,
    "shape_body": wp.int32,
    "shape_material_ke": wp.float32,
    "shape_material_kd": wp.float32,
    "shape_material_kf": wp.float32,
    "shape_material_ka": wp.float32,
    "shape_material_mu": wp.float32,
    # Holds None for "same as mu" until finalize() resolves it, so the merged array is an object array.
    "shape_material_mu_static": wp.float32,
    "shape_material_restitution": wp.float32,
    "shape_material_mu_torsional": wp.float32,
    "shape_material_mu_rolling": wp.float32,
    "shape_material_friction_mode": wp.int32,
    "shape_material_kh": wp.float32,
    "shape_gap": wp.float32,
    "shape_is_solid": wp.bool,
    "shape_margin": wp.float32,
    "shape_scale": wp.vec3,
    "shape_color": wp.vec3,
    "shape_opacity": wp.float32,
    "shape_collision_group": wp.int32,
    "shape_collision_radius": wp.float32,
    "shape_world": wp.int32,
    "spring_indices": wp.int32,
    "spring_rest_length": wp.float32,
    "spring_stiffness": wp.float32,
    "spring_damping": wp.float32,
    "spring_control": wp.float32,
    "tri_indices": wp.int32,
    "tri_poses": wp.mat22,
    "tri_activations": wp.float32,
    "tri_materials": wp.float32,
    "tri_areas": wp.float32,
    "tri_color": wp.vec3,
    "tri_opacity": wp.float32,
    "edge_indices": wp.int32,
    "edge_rest_angle": wp.float32,
    "edge_rest_length": wp.float32,
    "edge_bending_properties": wp.float32,
    "tet_indices": wp.int32,
    "tet_poses": wp.mat33,
    "tet_activations": wp.float32,
    "tet_materials": wp.float32,
    "muscle_params": wp.float32,
    "muscle_bodies": wp.int32,
    "muscle_points": wp.vec3,
    "muscle_activations": wp.float32,
    "body_q": wp.transform,
    "body_qd": wp.spatial_vector,
    "body_com": wp.vec3,
    "body_inertia": wp.mat33,
    "body_inv_inertia": wp.mat33,
    "body_mass": wp.float32,
    "body_inv_mass": wp.float32,
    "body_flags": wp.int32,
    "body_world": wp.int32,
    "joint_q": wp.float32,
    "joint_qd": wp.float32,
    "joint_f": wp.float32,
    "joint_target_q": wp.float32,
    "joint_target_qd": wp.float32,
    "joint_act": wp.float32,
    "joint_articulation": wp.int32,
    "joint_parent": wp.int32,
    "joint_child": wp.int32,
    "joint_X_p": wp.transform,
    "joint_X_c": wp.transform,
    "joint_axis": wp.vec3,
    "joint_armature": wp.float32,
    "joint_target_mode": wp.int32,
    "joint_target_ke": wp.float32,
    "joint_target_kd": wp.float32,
    "joint_stiffness": wp.float32,
    "joint_rest_q": wp.float32,
    "joint_damping": wp.float32,
    "joint_effort_limit": wp.float32,
    "joint_velocity_limit": wp.float32,
    "joint_friction": wp.float32,
    "joint_enabled": wp.bool,
    "joint_limit_lower": wp.float32,
    "joint_limit_upper": wp.float32,
    "joint_limit_ke": wp.float32,
    "joint_limit_kd": wp.float32,
    "joint_world": wp.int32,
    "articulation_world": wp.int32,
}
"""Builder attributes retained as NumPy arrays between replication and finalization, and the Warp dtypes
:meth:`ModelBuilder.finalize` converts them to."""
# could be replaced by introspection if Model instance attribute annotations were moved to class level

_NON_DIFFERENTIABLE_ARRAY_BACKED_ATTRIBUTES = frozenset(
    {
        "shape_color",
        "shape_opacity",
        "tri_color",
        "tri_opacity",
    }
)
"""Floating-point array-backed attributes that ``finalize(requires_grad=True)`` creates without gradients."""


def _group_array_backed_attributes() -> dict[Model.AttributeFrequency | str, tuple[tuple[str, Any, bool], ...]]:
    """Group the array-backed attributes by frequency as ``(name, dtype, differentiable)`` entries."""
    specs = {**Model._CORE_ATTRIBUTE_SPECS, **ModelBuilder._BUILDER_ATTRIBUTE_SPECS}
    groups: dict[Model.AttributeFrequency | str, list[tuple[str, Any, bool]]] = {}
    for name, dtype in _ARRAY_BACKED_ATTRIBUTE_DTYPES.items():
        scalar_dtype = getattr(dtype, "_wp_scalar_type_", dtype)
        differentiable = (
            wp.types.type_is_float(scalar_dtype) and name not in _NON_DIFFERENTIABLE_ARRAY_BACKED_ATTRIBUTES
        )
        groups.setdefault(specs[name].frequency, []).append((name, dtype, differentiable))
    return {frequency: tuple(entries) for frequency, entries in groups.items()}


_ARRAY_BACKED_ATTRIBUTES_BY_FREQUENCY = _group_array_backed_attributes()
"""Array-backed attributes that :meth:`ModelBuilder.finalize` converts, grouped by frequency."""


def _list_for_iteration(values: list[Any] | np.ndarray) -> list[Any]:
    """Return built-in list values for efficient Python iteration."""
    return values.tolist() if isinstance(values, np.ndarray) else values


def _describe_array_backed_list(element: Any) -> _ArrayBackedListDescriptor:
    """Describe how to reconstruct a list element without retaining the element itself."""
    if isinstance(element, ctypes.Array):
        return ("ctypes", type(element))
    if isinstance(element, tuple):
        return ("tuple", None)
    if isinstance(element, list):
        return ("list", np.asarray(element).shape)
    if isinstance(element, np.ndarray):
        return ("ndarray", None)
    return ("scalar", None)


def _materialize_array_backed_list(value: np.ndarray, descriptor: _ArrayBackedListDescriptor) -> list[Any]:
    """Convert an array-backed builder attribute to its original list representation.

    Cyclic GC is disabled during materialization and its previous state is restored afterward.
    """
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    try:
        kind, detail = descriptor
        if kind == "ctypes":
            element_type = detail
            compatible = np.asarray(value, dtype=np.asarray(element_type()).dtype)
            return [element_type.from_buffer_copy(row) for row in compatible]
        if kind == "tuple":
            return list(map(tuple, value.tolist()))
        if kind == "list":
            return value.tolist()
        if kind == "ndarray":
            return [np.array(row, copy=True) for row in value]
        return value.tolist()
    finally:
        if gc_was_enabled:
            gc.enable()


class _ArrayBackedAttributeAccess:
    """Expose an array-backed attribute only while its instance list is absent."""

    def __init__(self, name: str):
        self.name = name

    def __get__(self, instance: ModelBuilder | None, owner: type[ModelBuilder]):
        if instance is None:
            return self

        instance_dict = instance.__dict__
        attributes = instance_dict.get("_array_backed_attributes")
        if attributes is None or self.name not in attributes:
            raise AttributeError(
                f"{type(instance).__name__!r} has neither list nor array storage for attribute {self.name!r}"
            ) from None

        value, descriptor = attributes[self.name]
        if instance_dict.get("_raw_array_access_active", False):
            return value

        materialized = _materialize_array_backed_list(value, descriptor)
        setattr(instance, self.name, materialized)
        return materialized


for _array_backed_attribute_name in _ARRAY_BACKED_ATTRIBUTE_DTYPES:
    setattr(ModelBuilder, _array_backed_attribute_name, _ArrayBackedAttributeAccess(_array_backed_attribute_name))
del _array_backed_attribute_name
