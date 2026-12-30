# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
import re
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import warp as wp

from ..core import quat_between_axes
from ..core.types import Axis, AxisType, Sequence, Transform, vec10
from ..exceptions import NewtonWarning
from ..geometry import GeoType, Mesh, ShapeFlags, compute_inertia_shape
from ..geometry.types import Heightfield
from ..geometry.utils import (
    compute_aabb,
    compute_inertia_box_mesh,
    remesh_convex_hull,
)
from ..sim import JointTargetMode, JointType, ModelBuilder
from ..sim.enums import friction_mode_from_condim
from ..sim.model import Model
from ..solvers.mujoco import dcmotor
from ..solvers.mujoco.collision_masks import compile_collision_masks
from ..solvers.mujoco.constants import (
    _MJCF_ACTUATOR_DEFAULT_TAGS,
    DEFAULT_LIMIT_SOLREF,
    SOLREF_MODE_FORCE_SPACE,
    SOLREF_MODE_MJCF_DEFAULT,
    SOLREF_MODE_RAW,
)
from ..solvers.mujoco.enums import EqType, _ActuatorGainType
from ..solvers.mujoco.equality import _add_equality_constraint
from ..solvers.mujoco.solver_mujoco import SolverMuJoCo
from ..solvers.mujoco.utils import (
    mjc_add_equality_loop_joint,
    mjc_parse_polycoef,
    solref_invalid_mask,
)
from .deprecation import warn_deprecation
from .heightfield import load_heightfield_elevation
from .import_utils import (
    clamp_imported_opacity,
    collapse_massless_fixed_root_joints,
    is_xml_content,
    parse_custom_attributes,
    sanitize_name,
    sanitize_xml_content,
    should_show_collider,
)
from .mesh import _normalize_rows, _scale_mirrors, load_meshes_from_file

logger = logging.getLogger(__name__)

# Inertia helpers are evaluated at 1 kg/m³, so this is the reference mass
# of a cube measuring 0.1 mm on each side.
_MIN_EXPLICIT_MASS_REFERENCE_MASS = 1.0e-12

_ACTUATOR_SHORTCUT_DEFAULTS = {
    "position": {"mujoco:actuator_biastype": 1},  # affine
    "velocity": {"mujoco:actuator_biastype": 1},  # affine
    "muscle": {
        "mujoco:actuator_dyntype": 4,  # muscle
        "mujoco:actuator_gaintype": 2,  # muscle
        "mujoco:actuator_biastype": 2,  # muscle
    },
    "intvelocity": {"mujoco:actuator_biastype": 1, "mujoco:actuator_dyntype": 1},
    "damper": {
        "mujoco:actuator_gaintype": 1,  # affine
        "mujoco:actuator_biastype": 0,  # none
    },
    "adhesion": {"mujoco:actuator_ctrllimited": 1},  # true; <adhesion> has no ctrllimited attribute
}

# All shortcut elements write the same default actuator's mechanical fields.
# Activation and gain/bias parameters also depend on the shortcut's dynamics.
_SHARED_ACTUATOR_NUMERIC_ATTRS = frozenset(
    {"gear", "damping", "armature", "ctrlrange", "forcerange", "cranklength", "lengthrange"}
)
_SHARED_ACTUATOR_DEFAULTS = _SHARED_ACTUATOR_NUMERIC_ATTRS | {"ctrllimited", "forcelimited"}

# Vector attributes that MuJoCo reads with fewer values than their length, keeping
# the remaining components from the default class (MuJoCo's mjcf_read_table.inc).
_SOLVER_LIMIT_VECTORS = frozenset({"solreflimit", "solimplimit", "solreffriction", "solimpfriction"})
_ACTUATOR_VECTORS = frozenset({"gear", "damping"})
_MJCF_PARTIAL_VECTORS = {
    "geom": frozenset({"size", "friction", "solref", "solimp", "fluidcoef"}),
    "site": frozenset({"size"}),
    "joint": _SOLVER_LIMIT_VECTORS,
    "tendon": _SOLVER_LIMIT_VECTORS,
    "pair": frozenset({"friction", "solref", "solreffriction", "solimp"}),
    "equality": frozenset({"solref", "solimp"}),
    # An empty value keeps the inherited one, as MuJoCo reads an empty attribute as unset.
    "camera": frozenset({"focal", "focalpixel", "principal", "principalpixel"}),
    "general": _ACTUATOR_VECTORS | {"dynprm", "gainprm", "biasprm"},
    "actuator": _ACTUATOR_VECTORS,
    **dict.fromkeys(
        ("motor", "position", "velocity", "intvelocity", "pid", "damper", "cylinder", "muscle", "dcmotor"),
        _ACTUATOR_VECTORS,
    ),
}


def _parse_actuator_parameters(value: str) -> vec10:
    # Actuator parameters use zero-padding, unlike parse_vec's shorthand rules.
    values = [float(component) for component in value.split()[:10]]
    return vec10(*values, *([0.0] * (10 - len(values))))


# Whitespace as C's isspace() sees it; MuJoCo's XML reader skips only these around numbers.
_C_WHITESPACE = " \t\n\v\f\r"


def _parse_actuator_float(text: str) -> float:
    # MuJoCo reads numbers with C's strtod, which also accepts hex floats and nan(...).
    text = text.strip(_C_WHITESPACE)
    if text.lstrip("+-")[:2].lower() == "0x":
        return float.fromhex(text)
    if re.fullmatch(r"[+-]?nan\([0-9a-z_]*\)", text, re.ASCII | re.IGNORECASE):
        return float(text.partition("(")[0])
    return float(text)


def _resolve_dcmotor_parameters(root: ET.Element) -> dict[ET.Element, dict[str, str]]:
    # Scalar torque limits need no native backend. Current limits depend on the
    # motor constant MuJoCo infers from the full default hierarchy.
    limits = {}
    current_limit_defaults = {}
    for default in root.iter("default"):
        motor = default.find("dcmotor")
        if motor is None:
            continue
        saturation = motor.get("saturation", "").split()
        if not saturation:
            continue
        torque = _parse_actuator_float(saturation[0])
        if torque == 0.0 and len(saturation) > 1 and _parse_actuator_float(saturation[1]) > 0.0:
            current_limit_defaults[motor] = default.get("class")
        else:
            limits[motor] = {
                "forcerange": f"{-torque} {torque}" if torque > 0.0 else "0 0",
                "forcelimited": "true" if torque > 0.0 else "auto",
            }
    return limits | dcmotor.resolve_native_mjcf_parameters(root, current_limit_defaults)


def _load_mujoco_msh(filename: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Read vertices, faces, normals, and UVs from a MuJoCo binary mesh.

    The file holds four int32 counts (vertices, normals, texture coordinates, faces) followed by
    float32 vertex positions, normals, and texture coordinates, and int32 triangle indices.
    """
    data = np.fromfile(filename, dtype=np.uint8)
    if data.size < 16:
        raise ValueError(f"MuJoCo mesh file is too short: {filename}")
    nvert, nnormal, ntexcoord, nface = (int(v) for v in data[:16].view(np.int32))
    sizes = (3 * nvert * 4, 3 * nnormal * 4, 2 * ntexcoord * 4, 3 * nface * 4)
    if (
        nvert < 4
        or nnormal not in (0, nvert)
        or ntexcoord not in (0, nvert)
        or nface < 0
        or data.size != 16 + sum(sizes)
    ):
        raise ValueError(f"Invalid MuJoCo mesh file: {filename}")
    offset = 16
    arrays = []
    for size, dtype in zip(sizes, (np.float32, np.float32, np.float32, np.int32), strict=True):
        arrays.append(data[offset : offset + size].view(dtype))
        offset += size
    vertices = arrays[0].reshape(-1, 3)
    faces = arrays[3].reshape(-1, 3)
    if np.any(faces < 0) or np.any(faces >= nvert):
        raise ValueError(f"Invalid MuJoCo mesh file: {filename}")
    normals = arrays[1].reshape(-1, 3) if nnormal else None
    texcoords = arrays[2].reshape(-1, 2) if ntexcoord else None
    if texcoords is not None:
        # MuJoCo uploads image rows unchanged; Newton viewers use bottom-origin UVs.
        texcoords[:, 1] = 1.0 - texcoords[:, 1]
    return vertices, faces if nface else None, normals, texcoords


def _is_mujoco_msh(mesh_asset: dict) -> bool:
    """Return whether a parsed MJCF mesh asset is a MuJoCo binary ``.msh`` file."""
    mesh_file, content_type = mesh_asset.get("file"), mesh_asset.get("content_type")
    return bool(mesh_file) and (
        content_type == "model/vnd.mujoco.msh" or (not content_type and mesh_file.lower().endswith(".msh"))
    )


_MESH_INERTIA_MODES = frozenset({"legacy", "exact", "convex", "shell"})
_MJ_MINVAL = 1e-15  # MuJoCo's mjMINVAL


def _combine_meshes(meshes: Sequence[Mesh]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate submeshes into one vertex array and one triangle index array.

    Args:
        meshes: Submeshes of one mesh asset.

    Returns:
        Vertices [m], shape (N, 3), and triangle vertex indices, shape (F, 3).
    """
    offsets = np.cumsum([0] + [len(mesh.vertices) for mesh in meshes[:-1]])
    vertices = np.concatenate([mesh.vertices for mesh in meshes])
    faces = np.concatenate([mesh.indices.reshape(-1, 3) + offset for mesh, offset in zip(meshes, offsets, strict=True)])
    return vertices, faces


def _mesh_hull_faces(
    vertices: np.ndarray, maxhullvert: int, hull_vertices: np.ndarray | None = None
) -> np.ndarray | None:
    """Return the outward-facing triangles of the convex hull that MuJoCo builds for a mesh.

    Uses the qhull options of ``mjCMesh::MakeGraph`` in MuJoCo's ``user_mesh.cc``, including ``Q9``
    when the hull is limited. Like MuJoCo, qhull runs before the mesh's scale and reference pose,
    because they change which vertices a limited hull keeps.

    Args:
        vertices: Mesh vertices [m], shape (N, 3).
        maxhullvert: Hull vertex limit; 0 means no limit.
        hull_vertices: The same vertices before the mesh's scale and reference pose, shape (N, 3).
            Defaults to ``vertices``.

    Returns:
        Hull triangle vertex indices, outward-facing in the frame of ``vertices``, shape (F, 3), or
        ``None`` when the vertices are colocated, collinear or coplanar.
    """
    from scipy.spatial import ConvexHull, QhullError

    options = f"Qt Q9 TA{maxhullvert - 4}" if maxhullvert > 0 else "Qt"
    try:
        hull = ConvexHull(vertices if hull_vertices is None else hull_vertices, qhull_options=options)
    except QhullError:
        return None
    faces = hull.simplices.copy()
    # qhull does not orient simplices; flip those that face the centroid of the hull's vertices,
    # which stays inside the hull under the scale and reference pose.
    relative = vertices[faces] - vertices[np.unique(faces)].mean(axis=0)
    flip = np.einsum("fi,fi->f", relative[:, 0], np.cross(relative[:, 1], relative[:, 2])) < 0.0
    faces[flip] = faces[flip][:, ::-1]
    return faces


def _mesh_mass_properties(
    vertices: np.ndarray,
    faces: np.ndarray,
    mode: str,
    maxhullvert: int,
    hull_vertices: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Return a mesh's unit-density mass, center of mass and inertia for an MJCF ``inertia`` mode.

    Follows ``mjCMesh::Process`` in MuJoCo's ``user_mesh.cc``. A first pass finds the center of
    mass from tetrahedra with their apex at the area-weighted face centroid. A second pass
    recomputes the volume and inertia about that center. ``legacy`` sums absolute tetrahedron
    volumes, ``convex`` uses the convex hull, and ``shell`` puts the mass on the surface.

    Args:
        vertices: Mesh vertices [m], shape (N, 3).
        faces: Triangle vertex indices, shape (F, 3).
        mode: ``"legacy"``, ``"exact"``, ``"convex"``, or ``"shell"``.
        maxhullvert: Hull vertex limit for ``convex``; 0 means no limit.
        hull_vertices: ``vertices`` before the mesh's scale and reference pose, on which MuJoCo
            builds the ``convex`` hull. Defaults to ``vertices``.

    Returns:
        Mass [kg] (volume [m^3] or area [m^2] at unit density), center of mass [m] and inertia
        tensor about it [kg*m^2], or ``None`` when the surface area or volume is below
        MuJoCo's ``mjMINVAL``, where MuJoCo rejects the mesh.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = vertices[np.asarray(faces, dtype=np.int64).reshape(-1, 3)]
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    total_area = areas.sum()
    if total_area < _MJ_MINVAL:
        return None
    facecen = (areas[:, None] * triangles.mean(axis=1)).sum(axis=0) / total_area
    if mode == "convex":
        hull_faces = _mesh_hull_faces(vertices, maxhullvert, hull_vertices)
        if hull_faces is None:
            return None
        triangles = vertices[hull_faces]

    def volumes(apex: np.ndarray) -> np.ndarray:
        """Return the volumes of the tetrahedra between ``apex`` and each triangle."""
        relative = triangles - apex
        signed = np.einsum("fi,fi->f", relative[:, 0], np.cross(relative[:, 1], relative[:, 2])) / 6.0
        return np.abs(signed) if mode == "legacy" else signed

    if mode == "shell":
        com = facecen
    else:
        weights = volumes(facecen)
        if weights.sum() < _MJ_MINVAL:
            return None
        com = (weights[:, None] * (0.75 * triangles.mean(axis=1) + 0.25 * facecen)).sum(axis=0) / weights.sum()
    relative = triangles - com
    weights = areas if mode == "shell" else volumes(com)
    mass = float(weights.sum())
    if mass < _MJ_MINVAL:
        return None
    sums = relative.sum(axis=1)
    second = np.einsum("fi,fj->fij", sums, sums) + relative.transpose(0, 2, 1) @ relative
    second = (weights[:, None, None] * second).sum(axis=0) / (12.0 if mode == "shell" else 20.0)
    return mass, com, np.trace(second) * np.eye(3) - second


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the Hamilton product of two quaternions in (w, x, y, z) order."""
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def _quat_to_matrix_wxyz(q: np.ndarray) -> np.ndarray:
    """Return the rotation matrix of a unit quaternion in (w, x, y, z) order."""
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _mujoco_eig3(matrix: np.ndarray, reltol: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the eigenvalues and eigenvector frame of a symmetric 3x3 matrix as MuJoCo computes them.

    Follows ``mjuu_eig3`` in MuJoCo's ``user_util.cc``: Jacobi rotations accumulated in a quaternion,
    then eigenvalues sorted in decreasing order by quarter turns. The eigenvectors are only defined up
    to sign, so matching MuJoCo's iteration is what makes a fitted primitive's frame match MuJoCo's.

    Args:
        matrix: Symmetric matrix, shape (3, 3).
        reltol: Off-diagonal tolerance relative to the largest element.

    Returns:
        Eigenvalues in decreasing order, shape (3,), and the quaternion (w, x, y, z) of the frame whose
        axes are the corresponding eigenvectors.
    """
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    scale = np.abs(matrix).max()
    tol = scale * max(reltol, 4e-15)
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    for _ in range(500):
        frame = _quat_to_matrix_wxyz(quat)
        diag = frame.T @ matrix @ frame
        eigval = np.diag(diag).copy()
        # Largest off-diagonal element (row, column) and the axis of the rotation that zeroes it.
        if abs(diag[0, 1]) > abs(diag[0, 2]) and abs(diag[0, 1]) > abs(diag[1, 2]):
            row, col, axis = 0, 1, 2
        elif abs(diag[0, 2]) > abs(diag[1, 2]):
            row, col, axis = 0, 2, 1
        else:
            row, col, axis = 1, 2, 0
        if abs(diag[row, col]) <= tol:
            break
        tau = (diag[col, col] - diag[row, row]) / (2.0 * diag[row, col])
        t = 1.0 / (tau + np.sqrt(1.0 + tau * tau)) if tau >= 0.0 else -1.0 / (-tau + np.sqrt(1.0 + tau * tau))
        h = t / (1.0 + np.sqrt(1.0 + t * t))
        rotation = np.zeros(4)
        rotation[0] = 1.0 / np.sqrt(1.0 + h * h)
        rotation[axis + 1] = (h if axis == 1 else -h) * rotation[0]
        quat = _quat_mul_wxyz(quat, rotation)
        quat /= np.linalg.norm(quat)

    eps = scale * max(reltol, 1e-12)
    for j in range(3):
        lead = j % 2
        if eigval[lead] + eps < eigval[lead + 1]:
            eigval[lead], eigval[lead + 1] = eigval[lead + 1], eigval[lead]
            rotation = np.zeros(4)
            rotation[0] = np.sqrt(0.5)
            rotation[(lead + 2) % 3 + 1] = np.sqrt(0.5)
            quat = _quat_mul_wxyz(quat, rotation)
            quat /= np.linalg.norm(quat)
    return eigval, quat


def _mujoco_inertia_box(
    volume: float, com: np.ndarray, inertia: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a mesh's equivalent inertia box in MuJoCo's principal frame.

    Follows ``mjCMesh::Process`` in MuJoCo's ``user_mesh.cc``, which fits primitives to a mesh in this frame.

    Args:
        volume: Volume [m^3], or surface area [m^2] for ``inertia="shell"``: the mass at unit density.
        com: Center of mass [m], shape (3,).
        inertia: Inertia tensor about ``com`` at unit density, shape (3, 3).

    Returns:
        Center of mass [m], box half-sizes [m] in increasing order, and the quaternion (w, x, y, z)
        rotating the box frame to the mesh frame.
    """
    # Mesh vertices are single precision, so MuJoCo stops the iteration at a relative 1e-7.
    eigval, quat = _mujoco_eig3(inertia, 1e-7)
    half_sizes = 0.5 * np.sqrt(np.maximum(6.0 * (eigval.sum() - 2.0 * eigval) / volume, 0.0))
    return np.asarray(com, dtype=np.float64), half_sizes, quat


def _has_inconsistent_orientation(vertices: np.ndarray, faces: np.ndarray) -> bool:
    """Return whether two faces traverse an edge in the same direction, as MuJoCo checks for ``inertia="exact"``.

    Follows ``mjCMesh::Process`` in MuJoCo's ``user_mesh.cc``, which skips faces with an area of at most
    ``sqrt(mjMINVAL)``. Vertices at the same position count as one, because a mesh file loaded as several
    submeshes repeats the vertices that they share.

    Args:
        vertices: Mesh vertices [m], shape (N, 3).
        faces: Triangle vertex indices, shape (F, 3).

    Returns:
        Whether MuJoCo would reject the mesh's faces for ``inertia="exact"``.
    """
    vertices = np.ascontiguousarray(vertices, dtype=np.float64).reshape(-1, 3) + 0.0
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0:
        return False
    triangles = vertices[faces]
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    faces = faces[areas > np.sqrt(_MJ_MINVAL)]
    if len(faces) == 0:
        return False
    vertex_keys = vertices.view(np.dtype((np.void, 3 * vertices.itemsize))).ravel()
    _, unique = np.unique(vertex_keys, return_inverse=True)
    faces = unique.astype(np.int64, copy=False)[faces]
    stride = np.int64(len(vertices) + 1)
    edges = np.concatenate(
        (
            faces[:, 0] * stride + faces[:, 1],
            faces[:, 1] * stride + faces[:, 2],
            faces[:, 2] * stride + faces[:, 0],
        )
    )
    edges.sort()
    return bool(np.any(edges[1:] == edges[:-1]))


def _parse_mesh_ref_pose(mesh_attrib: dict[str, str], label: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse and validate an MJCF mesh reference pose."""
    try:
        refpos = np.array(mesh_attrib.get("refpos", "0 0 0").split(), dtype=np.float32)
    except ValueError as exc:
        raise ValueError(f"{label} has invalid refpos data.") from exc
    try:
        refquat = np.array(mesh_attrib.get("refquat", "1 0 0 0").split(), dtype=np.float32)
    except ValueError as exc:
        raise ValueError(f"{label} has invalid refquat data.") from exc
    if refpos.shape != (3,):
        raise ValueError(f"{label} refpos must have 3 values.")
    if refquat.shape != (4,):
        raise ValueError(f"{label} refquat must have 4 values.")
    refquat_norm = np.linalg.norm(refquat)
    if not np.isfinite(refquat_norm) or refquat_norm == 0.0:
        raise ValueError(f"{label} refquat must be finite and nonzero.")
    if not np.all(np.isfinite(refpos)):
        raise ValueError(f"{label} refpos must contain only finite values.")
    return refpos, refquat / refquat_norm


def _apply_mesh_ref_pose(
    vertices: np.ndarray,
    normals: np.ndarray | None,
    refpos: np.ndarray,
    refquat: np.ndarray,
    scaling: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Subtract the reference position, rotate by inverse quaternion, then scale."""
    rotation = np.asarray(
        wp.quat_to_matrix(wp.quat(refquat[1], refquat[2], refquat[3], refquat[0])),
        dtype=np.float32,
    ).reshape(3, 3)
    vertices = ((vertices - refpos) @ rotation) * scaling
    if normals is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            normals = _normalize_rows((normals @ rotation) / np.asarray(scaling, dtype=np.float64))
    return vertices, normals


def _orient_mesh_faces(faces: np.ndarray, scaling: np.ndarray) -> np.ndarray:
    """Reverse the triangle winding when ``scaling`` mirrors the mesh, keeping faces outward."""
    if not _scale_mirrors(scaling):
        return faces
    faces = np.asarray(faces)
    return faces.reshape(-1, 3)[:, [0, 2, 1]].reshape(faces.shape)


def _undo_mesh_ref_pose(
    vertices: np.ndarray, refpos: np.ndarray, refquat: np.ndarray, scaling: np.ndarray
) -> np.ndarray:
    """Map vertices from :func:`_apply_mesh_ref_pose` back to the frame of the mesh asset."""
    rotation = np.asarray(
        wp.quat_to_matrix(wp.quat(refquat[1], refquat[2], refquat[3], refquat[0])),
        dtype=np.float64,
    ).reshape(3, 3)
    return (np.asarray(vertices, dtype=np.float64) / scaling) @ rotation.T + refpos


def _mjcf_primitive_shell_inertia(geom_type: str, size: Sequence[float]) -> tuple[float, np.ndarray]:
    """Return a primitive's surface area [m^2] and its shell's principal inertia per unit mass [m^2], as MuJoCo computes them."""
    if geom_type == "sphere":
        r = size[0]
        return 4.0 * np.pi * r**2, np.full(3, 2.0 * r**2 / 3.0)
    if geom_type in ("capsule", "cylinder"):
        r, h = size[0], size[1]
        # Caps: a sphere split into two hemispheres, or two disks; side: an open tube.
        cap_area = (4.0 if geom_type == "capsule" else 2.0) * np.pi * r**2
        area = cap_area + 4.0 * np.pi * r * h
        m_cap, m_side = cap_area / area, 1.0 - cap_area / area
        axial = m_side * r**2
        transverse = m_side * (6.0 * r**2 + 4.0 * h**2) / 12.0
        if geom_type == "capsule":
            axial += 2.0 * m_cap * r**2 / 3.0
            transverse += m_cap * (2.0 * r**2 / 3.0 + (h + r / 2.0) ** 2 - r**2 / 4.0)
        else:
            axial += m_cap * r**2 / 2.0
            transverse += m_cap * (r**2 / 4.0 + h**2)
        return area, np.array([transverse, transverse, axial])
    if geom_type == "box":
        l = 2.0 * np.asarray(size[:3], dtype=np.float64)
        face_area = np.array([l[1] * l[2], l[0] * l[2], l[0] * l[1]])  # face pair normal to each axis
        area = 2.0 * face_area.sum()
        inertia = np.zeros(3)
        for k in range(3):
            m = 2.0 * face_area[k] / area
            for a in range(3):
                # Plate about its own centroid plus the offset of the face pair along k.
                inertia[a] += m * ((l @ l - l[k] ** 2) / 12.0 if a == k else l[3 - a - k] ** 2 / 12.0 + l[k] ** 2 / 4.0)
        return area, inertia
    # Ellipsoid: MuJoCo's Thomsen area, and the inertia of a thin layer between two solid ellipsoids.
    r = np.asarray(size[:3], dtype=np.float64)
    p = 1.6075
    area = 4.0 * np.pi * (((r[0] * r[1]) ** p + (r[1] * r[2]) ** p + (r[2] * r[0]) ** p) / 3.0) ** (1.0 / p)

    def solid(radii):
        sq = radii**2
        return np.prod(radii) * (sq.sum() - sq)

    outer = r + 1.0e-6
    return area, (solid(outer) - solid(r)) / (5.0 * (np.prod(outer) - np.prod(r)))


def _default_path_resolver(base_dir: str | None, file_path: str) -> str:
    """Default path resolver - joins base_dir with file_path.

    Args:
        base_dir: Base directory for resolving relative paths (None for XML string input)
        file_path: The 'file' attribute value to resolve

    Returns:
        Resolved absolute file path

    Raises:
        ValueError: If file_path is relative and base_dir is None
    """
    if os.path.isabs(file_path):
        return os.path.normpath(file_path)
    elif base_dir:
        return os.path.abspath(os.path.join(base_dir, file_path))
    else:
        raise ValueError(f"Cannot resolve relative path '{file_path}' without base directory")


def _join_asset_dir(asset_dir: str | None, file_path: str) -> str:
    return os.path.join(asset_dir, file_path) if asset_dir not in (None, ".") else file_path


def _load_and_expand_mjcf(
    source: str,
    path_resolver: Callable[[str | None, str], str] = _default_path_resolver,
    include_stack: set[str] | None = None,
    main_dir: str | None = None,
    inherited_asset_dirs: dict[str, str | None] | None = None,
    inherited_strippath: bool = False,
) -> tuple[ET.Element, str | None]:
    """Load MJCF source and recursively expand <include> elements.

    Args:
        source: File path or XML string
        path_resolver: Callback to resolve file paths. Takes (base_dir, file_path) and returns:
            - For <include> elements: either an absolute file path or XML content directly
            - For asset elements (mesh, texture, etc.): must return an absolute file path
            By default, assets are searched relative to the main model with the compiler asset directory,
            then relative to the included file without that prefix, and finally relative to the included file with it.
        include_stack: File paths on the active include stack for cycle detection
        main_dir: Main model directory for default asset lookup
        inherited_asset_dirs: Including file's effective asset directories by asset tag
        inherited_strippath: Including file's effective strippath setting

    Returns:
        Tuple of (root element, base directory or None for XML string input)

    Raises:
        ValueError: If a circular include is detected
    """
    is_included = include_stack is not None
    if include_stack is None:
        include_stack = set()

    # Load source
    if is_xml_content(source):
        base_dir = None  # No base directory for XML strings
        root = ET.fromstring(sanitize_xml_content(source))
    else:
        # Treat as file path
        filename = os.path.realpath(source)
        if filename in include_stack:
            raise ValueError(f"Circular include detected: {filename}")
        include_stack = include_stack | {filename}
        base_dir = os.path.dirname(source) or "."
        root = ET.parse(source).getroot()

    if not is_included:
        main_dir = base_dir

    # Extract this file's own asset directories BEFORE expanding
    # includes, so nested-include compilers cannot shadow it.
    own_compiler = root.find("compiler")
    own_strippath = None
    own_meshdir = own_texturedir = None
    if own_compiler is not None:
        own_assetdir = own_compiler.attrib.get("assetdir")
        if "strippath" in own_compiler.attrib:
            own_strippath = own_compiler.attrib["strippath"].lower() in {"true", "1"}
        own_meshdir = own_compiler.attrib.get("meshdir", own_assetdir)
        own_texturedir = own_compiler.attrib.get("texturedir", own_meshdir if own_assetdir is None else own_assetdir)

    asset_dir_by_tag = {"mesh": own_meshdir, "hfield": own_meshdir, "texture": own_texturedir}
    # MuJoCo applies compiler asset directories model-wide, so main-model
    # lookups inherit the including file's directories when this file sets none.
    main_asset_dir_by_tag = {
        tag: asset_dir if asset_dir is not None else (inherited_asset_dirs or {}).get(tag)
        for tag, asset_dir in asset_dir_by_tag.items()
    }
    main_strippath = inherited_strippath if own_strippath is None else own_strippath
    own_file_assets = [elem for elem in root.iter() if elem.tag in asset_dir_by_tag and elem.get("file")]

    # Strip consumed asset directories so they don't leak into the parent tree
    # and affect parent-file asset resolution. Other compiler attributes (angle, etc.)
    # are left intact to match MuJoCo's include-as-paste semantics.
    if own_compiler is not None:
        own_compiler.attrib.pop("assetdir", None)
        own_compiler.attrib.pop("meshdir", None)
        own_compiler.attrib.pop("texturedir", None)

    # Find all (parent, include) pairs in a single pass
    include_pairs = [(parent, child) for parent in root.iter() for child in parent if child.tag == "include"]

    for parent, include in include_pairs:
        file_attr = include.get("file")
        if not file_attr:
            continue

        resolved = path_resolver(base_dir, file_attr)

        # Recursive call - each included file extracts its own compiler and
        # resolves its own asset paths before returning.
        included_root, _ = _load_and_expand_mjcf(
            resolved, path_resolver, include_stack, main_dir, main_asset_dir_by_tag, main_strippath
        )

        # Replace include element with children of included root
        idx = list(parent).index(include)
        parent.remove(include)
        for i, child in enumerate(included_root):
            parent.insert(idx + i, child)

    # Resolve only assets authored in this file. Included files resolve their
    # own assets recursively, so custom resolvers see every path exactly once.
    for elem in own_file_assets:
        file_attr = elem.get("file")
        if own_strippath:
            file_attr = os.path.basename(file_attr.replace("\\", "/"))
        resolved_path = _join_asset_dir(asset_dir_by_tag[elem.tag], file_attr)
        asset_base_dir = base_dir
        if path_resolver is _default_path_resolver:
            # MuJoCo prefers assets beside the main model over included-file paths;
            # the included file's own asset directory remains a final fallback.
            main_file = os.path.basename(file_attr.replace("\\", "/")) if main_strippath else file_attr
            main_path = _join_asset_dir(main_asset_dir_by_tag[elem.tag], main_file)
            if os.path.isabs(main_path):
                main_candidate = main_path
            else:
                main_candidate = os.path.join(main_dir, main_path) if main_dir is not None else None
            if main_candidate is not None and os.path.isfile(main_candidate):
                asset_base_dir, resolved_path = main_dir, main_path
            elif (
                is_included
                and base_dir is not None
                and not os.path.isabs(file_attr)
                and os.path.isfile(os.path.join(base_dir, file_attr))
            ):
                resolved_path = file_attr
        if asset_base_dir is None and path_resolver is _default_path_resolver and not os.path.isabs(resolved_path):
            elem.set("file", resolved_path)
        else:
            elem.set("file", path_resolver(asset_base_dir, resolved_path))

    return root, base_dir


AttributeFrequency = Model.AttributeFrequency


_HINGE_ANCHOR_TOLERANCE = 1.0e-4
"""Largest distance from a hinge axis line, in MJCF length units, at which a point counts as lying on it."""


_AXIS_PARALLEL_TOLERANCE = 1.0e-3
"""Sine of the angle below which two joint axes of a body count as parallel.

No meeting point is computed for parallel hinge axes: it is sensitive to small changes in the axes.
"""


_LIMIT_AND_SPRING_DOF_ATTRIBUTES = (
    "mujoco:limit_margin",
    "mujoco:solimplimit",
    "mujoco:solreflimit",
    "mujoco:dof_springdamper",
    "mujoco:dof_passive_stiffness",
    "mujoco:dof_springref",
    "mujoco:dof_ref",
)
"""Custom attributes of slide and ball joints that have no meaning for a free joint."""


def _unit_vector(vector: Any) -> np.ndarray:
    vector = np.array(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0.0 else vector


def _common_hinge_anchor(positions: Sequence[Any], axes: Sequence[np.ndarray], tolerance: float) -> wp.vec3 | None:
    """Find a point shared by a body's hinge axis lines.

    Args:
        positions: Hinge positions [m] in the body frame.
        axes: Unit hinge axes in the body frame.
        tolerance: Largest distance [m] from an axis line at which a point counts as lying on it.

    Returns:
        The first position if it lies on every axis line, otherwise the point where the axis lines meet. ``None`` if
        they do not meet or all axes are parallel within :data:`_AXIS_PARALLEL_TOLERANCE`.
    """
    points = np.array(positions, dtype=np.float64)
    if len(points) == 1:
        return wp.vec3(*points[0])
    directions = np.array(axes, dtype=np.float64)
    # Each projector removes the component along its axis, leaving the offset from that axis line.
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]

    def on_all_axis_lines(point: np.ndarray) -> bool:
        distances = np.linalg.norm(np.einsum("nij,nj->ni", projectors, point - points), axis=1)
        return bool(distances.max() <= tolerance)

    if on_all_axis_lines(points[0]):
        return wp.vec3(*points[0])
    # Axis lines that are all parallel have no single closest point, and nearly parallel ones meet far from the hinges.
    if np.linalg.norm(np.cross(directions, directions[0]), axis=1).max() <= _AXIS_PARALLEL_TOLERANCE:
        return None
    # Least-squares point closest to all axis lines.
    anchor = np.linalg.lstsq(projectors.sum(axis=0), np.einsum("nij,nj->i", projectors, points), rcond=None)[0]
    return wp.vec3(*anchor) if on_all_axis_lines(anchor) else None


def parse_mjcf(
    builder: ModelBuilder,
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
    Importing ``<dcmotor>`` actuators or resolving current-based saturation in ``<dcmotor>``
    defaults requires the optional ``mujoco-core`` package (included in ``newton[sim]``) and raises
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

    Per-DOF MJCF joint provenance is recorded in ``model.mujoco.joint_dof_label`` in Newton's
    linear-first DOF order as ``"{body_label}/{raw_joint_name}"`` (preserving unsanitized MJCF
    joint names, or ``"{body_name}_joint_{idx}"`` / ``"{body_name}_freejoint"`` when unnamed). Native
    ``ball`` and ``free`` joints append ``:rotX``..``:rotZ`` and ``:transX``..``:rotZ`` axis
    suffixes, whereas converted three-hinge ball joints retain the individual hinge names.
    Synthetic base joints added by ``floating`` or ``base_joint`` overrides leave DOF labels
    empty unless an authored free joint remains free under ``floating=True``.

    ``<attach>``, ``<replicate>`` and ``<flexcomp>`` elements are not expanded. The bodies and joints
    they would add are skipped, and a warning naming the elements is logged.

    Args:
        builder: The :class:`ModelBuilder` to add the bodies and joints to.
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

            Cannot be specified together with ``base_joint``. World-root MJCF bodies authored with
            ``mocap="true"`` always import as world-fixed ``BodyFlags.KINEMATIC`` bodies (0 DOF) and
            ignore ``floating``.
        base_joint: Custom joint specification for connecting the root body to the world
            (or to ``parent_body`` if specified). This parameter enables hierarchical composition with
            custom mobility. Dictionary with joint parameters as accepted by
            :meth:`ModelBuilder.add_joint` (e.g., joint type, axes, limits, stiffness).

            Cannot be specified together with ``floating``. World-root MJCF bodies authored with
            ``mocap="true"`` remain world-fixed ``BodyFlags.KINEMATIC`` bodies when ``parent_body == -1``
            and ignore ``base_joint``; attaching a ``mocap="true"`` root to ``parent_body != -1`` raises
            a ``ValueError`` (kinematic bodies must be articulation roots).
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
        parse_visuals: Whether visual geometries (non-collision shapes) should be loaded. If False, visual shapes are not loaded (different from `hide_visuals` which loads but hides them). Default is True.
        parse_mujoco_options: Whether solver options from the MJCF `<option>` tag should be parsed. If True, an authored ``<option gravity="...">`` (or ``<flag gravity="disable"/>``) replaces the gravity of the builder, or of the current world inside ``begin_world()`` / ``end_world()``; the vector is rotated by the up-axis change but not by ``xform``. If False, solver options are not loaded and custom attributes retain their default values; the ``gravity`` and ``filterparent`` flags, which change the Newton model rather than a solver option, are then ignored as well, so the builder gravity is kept. Default is True.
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
            When multiple position actuators share one joint target, the last supplies both gains.
            A velocity actuator takes precedence for damping regardless of order. Use ``ctrl_direct=True``
            to keep independent actuator controls in MuJoCo.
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
        legacy_margin_gap: Temporary migration option for MJCF files authored against MuJoCo <= 3.8. If True,
            ``shape_margin`` is computed as ``mj_margin - mj_gap`` instead of matching the authored margin.
            Defaults to False.

            .. deprecated:: 1.10
                Enabling this temporary flag emits a :class:`~newton.NewtonDeprecationWarning`. Instead, subtract
                the geom gap from each geom margin set directly or through a default class; geoms without a
                margin and contact pair margins are unaffected.
    """
    if legacy_margin_gap:
        warn_deprecation(
            "legacy_margin_gap=True is deprecated. In MJCF files authored against MuJoCo 3.8 or earlier, subtract "
            "the geom gap from each geom margin set directly or through a default class instead; geoms without a "
            "margin and contact pair margins are unaffected."
        )

    # Early validation of base joint parameters
    builder._validate_base_joint_params(floating, base_joint, parent_body)

    if override_root_xform and xform is None:
        raise ValueError("override_root_xform=True requires xform to be set")

    if mesh_maxhullvert is None:
        mesh_maxhullvert = Mesh.MAX_HULL_VERTICES

    if xform is None:
        xform = wp.transform_identity()
    else:
        xform = wp.transform(*xform)

    if path_resolver is None:
        path_resolver = _default_path_resolver

    # Convert Path objects to string
    source = os.fspath(source) if hasattr(source, "__fspath__") else source

    root, base_dir = _load_and_expand_mjcf(source, path_resolver)
    # MuJoCo reads an empty or whitespace-only actuator gain as unset, so the class default applies.
    for element in root.iter():
        if element.tag in {"position", "velocity", "intvelocity", "damper"}:
            for key in ("kp", "kv", "dampratio"):
                if key in element.attrib and not element.attrib[key].strip(_C_WHITESPACE):
                    del element.attrib[key]
    dcmotor_parameters = _resolve_dcmotor_parameters(root)
    mjcf_dirname = base_dir or "."  # Backward compatible fallback for mesh paths
    start_body_count = len(builder.body_mass)

    contact_sections = root.findall("contact")

    use_degrees = True  # angles are in degrees by default
    eulerseq = "xyz"  # default sequence (lowercase = intrinsic axes, per MuJoCo)

    # load joint defaults
    default_joint_limit_lower = builder.default_joint_cfg.limit_lower
    default_joint_limit_upper = builder.default_joint_cfg.limit_upper
    default_joint_limit_ke = builder.default_joint_cfg.limit_ke
    default_joint_limit_kd = builder.default_joint_cfg.limit_kd
    canonical_joint_cfg = ModelBuilder.JointDofConfig()
    default_joint_limit_gains_configured = (
        default_joint_limit_ke != canonical_joint_cfg.limit_ke or default_joint_limit_kd != canonical_joint_cfg.limit_kd
    )
    default_joint_target_ke = builder.default_joint_cfg.target_ke
    default_joint_target_kd = builder.default_joint_cfg.target_kd
    default_joint_damping = builder.default_joint_cfg.damping
    default_joint_armature = builder.default_joint_cfg.armature
    default_joint_effort_limit = builder.default_joint_cfg.effort_limit

    # load shape defaults
    default_shape_density = builder.default_shape_cfg.density

    # Register the MuJoCo custom attributes needed to preserve imported model
    # properties. The operation is idempotent.
    SolverMuJoCo.register_custom_attributes(builder)
    # Bit 1 in one MJCF file may describe different shapes than bit 1 in
    # another. Give every add_mjcf() call a domain so those equal numbers are
    # not mistaken for one shared collision rule. The domain is only a source
    # label; it does not enable or disable collisions. Use the index of the
    # first shape this call can add: shape index ranges never overlap, so the
    # ID is unique, and builder merges offset it like any shape reference.
    collision_mask_domain_key = "mujoco:collision_mask_domain"
    collision_mask_domain = builder.shape_count

    # Process custom attributes defined for different kinds of shapes, bodies, joints, etc.
    builder_custom_attr_shape: list[ModelBuilder.CustomAttribute] = builder.get_custom_attributes_by_frequency(
        [AttributeFrequency.SHAPE]
    )
    builder_custom_attr_body: list[ModelBuilder.CustomAttribute] = builder.get_custom_attributes_by_frequency(
        [AttributeFrequency.BODY]
    )
    builder_custom_attr_joint: list[ModelBuilder.CustomAttribute] = builder.get_custom_attributes_by_frequency(
        [AttributeFrequency.JOINT]
    )
    builder_custom_attr_dof: list[ModelBuilder.CustomAttribute] = builder.get_custom_attributes_by_frequency(
        [AttributeFrequency.JOINT_DOF]
    )
    solreflimit_mode_key = "mujoco:solreflimit_mode"
    has_solreflimit_mode = solreflimit_mode_key in builder.custom_attributes
    solreflimit_gain_baseline_key = "mujoco:solreflimit_gain_baseline"
    has_solreflimit_gain_baseline = solreflimit_gain_baseline_key in builder.custom_attributes
    solref_mode_key = "mujoco:solref_mode"
    has_solref_mode = solref_mode_key in builder.custom_attributes
    joint_dof_label_key = "mujoco:joint_dof_label"
    has_joint_dof_label = joint_dof_label_key in builder.custom_attributes
    builder_custom_attr_eq: list[ModelBuilder.CustomAttribute] = builder.get_custom_attributes_by_frequency(
        ["mujoco:equality_constraint"]
    )
    # MuJoCo actuator custom attributes (from "mujoco:actuator" frequency)
    builder_custom_attr_actuator: list[ModelBuilder.CustomAttribute] = [
        attr for attr in builder.custom_attributes.values() if attr.frequency == "mujoco:actuator"
    ]

    # Merge all <compiler> elements (document order, later wins) — matches MuJoCo.
    compiler_attribs: dict[str, str] = {}
    for c in root.iter("compiler"):
        compiler_attribs.update(c.attrib)
    if compiler_attribs:
        use_degrees = compiler_attribs.get("angle", "degree").lower() == "degree"
        # Per-character case carries the intrinsic/extrinsic axis convention
        # (lowercase = intrinsic / rotates with the frame, uppercase =
        # extrinsic / fixed in the parent frame); keep it.
        eulerseq = compiler_attribs.get("eulerseq", "xyz")
        mesh_dir = compiler_attribs.get("meshdir", ".")
        texture_dir = compiler_attribs.get("texturedir", mesh_dir)
        fitaabb = compiler_attribs.get("fitaabb", "false").lower() == "true"
    else:
        eulerseq = "xyz"
        mesh_dir = "."
        texture_dir = "."
        fitaabb = False

    inertia_from_geom = compiler_attribs.get("inertiafromgeom", "auto").lower()
    if inertia_from_geom not in {"auto", "false", "true"}:
        raise ValueError(
            f"MJCF compiler inertiafromgeom must be 'auto', 'false', or 'true'; got {inertia_from_geom!r}."
        )
    inertia_group_range = tuple(int(value) for value in compiler_attribs.get("inertiagrouprange", "0 5").split())
    if len(inertia_group_range) != 2:
        raise ValueError("MJCF compiler inertiagrouprange must contain exactly 2 integers.")
    bound_mass = float(compiler_attribs.get("boundmass", 0.0))
    bound_inertia = float(compiler_attribs.get("boundinertia", 0.0)) * scale**2
    balance_inertia_value = compiler_attribs.get("balanceinertia", "false").lower()
    if balance_inertia_value not in {"false", "true"}:
        raise ValueError(f"MJCF compiler balanceinertia must be 'false' or 'true'; got {balance_inertia_value!r}.")
    balance_inertia = balance_inertia_value == "true"

    # Like gravity, filterparent changes the Newton model rather than a solver option: it decides
    # whether the imported joints filter parent-child collisions (collision_filter_parent). FIXED
    # joints keep the filter because MuJoCo welds those bodies together.
    filter_parent = True

    # Parse MJCF compiler and option tags for ONCE and WORLD frequency custom attributes
    # WORLD frequency attributes use the current world, -1 outside a world context;
    # add_world() remaps them to the destination world.
    # Use findall for <option> to handle multiple elements after include expansion
    # (later values override earlier ones, matching MuJoCo's merge behavior).
    if parse_mujoco_options:
        builder_custom_attr_option: list[ModelBuilder.CustomAttribute] = builder.get_custom_attributes_by_frequency(
            [AttributeFrequency.ONCE, AttributeFrequency.WORLD]
        )
        if builder_custom_attr_option:
            option_elems = [*root.findall("compiler"), *root.findall("option")]
            for elem in option_elems:
                if elem is not None:
                    parsed = parse_custom_attributes(elem.attrib, builder_custom_attr_option, "mjcf")
                    for key, value in parsed.items():
                        if key in builder.custom_attributes:
                            attribute = builder.custom_attributes[key]
                            attribute.values[builder._model_value_key(attribute)] = value

        flag_attrs = [
            attr
            for attr in builder_custom_attr_option
            if attr.namespace == "mujoco" and (attr.name.startswith("flag_") or attr.name == "enable_sleeping")
        ]
        flag_names = {attr.mjcf_attribute_name for attr in flag_attrs} | {"gravity", "filterparent"}
        gravity_enabled = True
        option_gravity = None
        for option_elem in root.findall("option"):
            if "gravity" in option_elem.attrib:
                values = [float(v) for v in option_elem.attrib["gravity"].split()]
                if len(values) != 3:
                    raise ValueError(f"MJCF option gravity must have 3 values, got {option_elem.attrib['gravity']!r}")
                option_gravity = wp.vec3(*values)
            for flag_elem in option_elem.findall("flag"):
                unknown = set(flag_elem.attrib) - flag_names
                if unknown:
                    warnings.warn(
                        f"MJCF option <flag> has unsupported attribute(s) {sorted(unknown)!r}; ignoring.",
                        NewtonWarning,
                        stacklevel=2,
                    )
                for key, value in parse_custom_attributes(flag_elem.attrib, flag_attrs, "mjcf").items():
                    attribute = builder.custom_attributes[key]
                    attribute.values[builder._model_value_key(attribute)] = value
                if "gravity" in flag_elem.attrib:
                    gravity_enabled = SolverMuJoCo._parse_enable_disable(flag_elem.attrib["gravity"])
                if "filterparent" in flag_elem.attrib:
                    filter_parent = SolverMuJoCo._parse_enable_disable(flag_elem.attrib["filterparent"])
        if not gravity_enabled:
            option_gravity = wp.vec3()
        elif option_gravity is not None:
            # Gravity is world-scoped, so the asset placement xform must not tilt it.
            option_gravity = wp.quat_rotate(quat_between_axes(up_axis, builder.up_axis), option_gravity)
        if option_gravity is not None:
            if builder.current_world >= 0:
                builder.world_gravity[builder.current_world] = option_gravity
            else:
                builder.gravity = option_gravity

    joint_filter_parent = None if filter_parent else False

    class_parent = {}
    class_children = {}
    class_defaults = {"__all__": {}}

    def material_attrib(element: ET.Element) -> dict:
        attrib = element.attrib.copy()
        # Keep base-color roles separate until defaults have been resolved.
        for layer in element.findall("layer"):
            if layer.get("role") == "rgb":
                attrib["texture"] = layer.get("texture")
            elif layer.get("role") == "rgba":
                attrib["texture_rgba"] = layer.get("texture")
        return attrib

    def actuator_attrib(element: ET.Element) -> dict[str, str]:
        # Empty numeric attributes are unset, so they do not replace inherited values.
        attrib = {
            key: value
            for key, value in element.attrib.items()
            if key not in _SHARED_ACTUATOR_NUMERIC_ATTRS or value.strip(_C_WHITESPACE)
        }
        # These shortcuts force clamping, both when writing defaults and on the actual actuator.
        if element.tag in {"damper", "adhesion"}:
            attrib["ctrllimited"] = "true"
        return attrib

    def shortcut_default_resets(element: ET.Element) -> dict[str, str]:
        # Native shortcuts in a default class overwrite shared limits that later siblings inherit.
        if element.tag == "dcmotor":
            return dcmotor_parameters.get(element, {})
        if element.tag in {"position", "pid"}:
            inheritrange = element.get("inheritrange", "").split()
            if inheritrange and _parse_actuator_float(inheritrange[0]) > 0.0:
                return {"ctrlrange": "0 0"}
        return {}

    def parse_default(node, parent):
        nonlocal class_parent
        nonlocal class_children
        nonlocal class_defaults
        class_name = "__all__"
        if "class" in node.attrib:
            class_name = node.attrib["class"]
            class_parent[class_name] = parent
            parent = parent or "__all__"
            if parent not in class_children:
                class_children[parent] = []
            class_children[parent].append(class_name)

        if class_name not in class_defaults:
            class_defaults[class_name] = {}
        for child in node:
            if child.tag == "default":
                parse_default(child, node.get("class"))
            elif child.tag in _MJCF_ACTUATOR_DEFAULT_TAGS:
                defaults = class_defaults[class_name]
                attrib = actuator_attrib(child)
                shared = {key: value for key, value in attrib.items() if key in _SHARED_ACTUATOR_DEFAULTS}
                shared |= shortcut_default_resets(child)
                defaults["actuator"] = merge_attrib(defaults.get("actuator", {}), shared, tag="actuator")
                defaults[child.tag] = {
                    key: value for key, value in attrib.items() if key not in _SHARED_ACTUATOR_DEFAULTS
                }
            else:
                class_defaults[class_name][child.tag] = (
                    material_attrib(child) if child.tag == "material" else child.attrib
                )

    def merge_attrib(default_attrib: dict, incoming_attrib: dict, *, tag: str | None = None) -> dict:
        attrib = default_attrib.copy()
        for key, value in incoming_attrib.items():
            if key in attrib:
                if isinstance(attrib[key], dict):
                    attrib[key] = merge_attrib(attrib[key], value, tag=key)
                elif key in _MJCF_PARTIAL_VECTORS.get(tag, ()):
                    # MuJoCo overrides only the supplied prefix of these vectors.
                    values = value.split()
                    attrib[key] = " ".join(values + attrib[key].split()[len(values) :])
                else:
                    attrib[key] = value
            else:
                attrib[key] = value
        return attrib

    def resolve_defaults(class_name):
        if class_name in class_children:
            for child_name in class_children[class_name]:
                if class_name in class_defaults and child_name in class_defaults:
                    class_defaults[child_name] = merge_attrib(class_defaults[class_name], class_defaults[child_name])
                resolve_defaults(child_name)

    for default in root.findall("default"):
        parse_default(default, None)
    resolve_defaults("__all__")

    def is_ignored_class(name: str) -> bool:
        return any(re.match(pattern, name) for pattern in ignore_classes)

    def resolve_class_defaults(element_class: str | None, ambient_defaults: dict) -> dict:
        """Resolve an explicit default class or retain the ambient defaults."""
        if element_class is not None and element_class in class_defaults:
            return class_defaults[element_class]
        return ambient_defaults

    def resolve_element_attrib(element, tag: str, ambient_defaults: dict | None = None) -> dict:
        """Merge an element's attributes over its class defaults for `tag`; explicit attributes win."""
        if ambient_defaults is None:
            ambient_defaults = class_defaults["__all__"]
        defaults = resolve_class_defaults(element.get("class"), ambient_defaults)
        attrib = material_attrib(element) if tag == "material" else element.attrib
        return merge_attrib(defaults.get(tag, {}), attrib, tag=tag)

    explicit_pair_geom_names: set[str] = set()
    for contact in contact_sections:
        for pair in contact.findall("pair"):
            for geom_key in ("geom1", "geom2"):
                geom_name = pair.get(geom_key)
                if geom_name:
                    explicit_pair_geom_names.add(geom_name)

    mesh_assets = {}
    texture_assets = {}
    material_assets = {}
    hfield_assets = {}
    for asset in root.findall("asset"):
        for mesh in asset.findall("mesh"):
            mesh_attrib = resolve_element_attrib(mesh, "mesh")
            mesh_file = mesh_attrib.get("file")
            mesh_name = mesh_attrib.get("name")
            mesh_scale = np.array(mesh_attrib.get("scale", "1.0 1.0 1.0").split(), dtype=np.float32)
            maxhullvert = int(mesh_attrib.get("maxhullvert", str(mesh_maxhullvert)))
            # MuJoCo defaults to "legacy" inertia; its convex hull is unlimited unless maxhullvert is authored.
            inertia_mode = mesh_attrib.get("inertia", "legacy")
            if inertia_mode not in _MESH_INERTIA_MODES:
                raise ValueError(
                    f"MJCF mesh {mesh_name or mesh_file!r} has unsupported inertia {inertia_mode!r}; "
                    f"expected one of {sorted(_MESH_INERTIA_MODES)}."
                )
            inertia_hullvert = max(int(mesh_attrib.get("maxhullvert", "-1")), 0)

            if mesh_file:
                fname = os.path.join(mesh_dir, mesh_file)
                # handle stl relative paths
                if not os.path.isabs(fname):
                    fname = os.path.abspath(os.path.join(mjcf_dirname, fname))
                name = mesh_name or ".".join(os.path.basename(fname).split(".")[:-1])
                refpos, refquat = _parse_mesh_ref_pose(mesh.attrib, f"MJCF mesh {name!r}")
                mesh_assets[name] = {
                    "file": fname,
                    "content_type": mesh_attrib.get("content_type"),
                    "scale": mesh_scale,
                    "refpos": refpos,
                    "refquat": refquat,
                    "maxhullvert": maxhullvert,
                    "inertia": inertia_mode,
                    "inertia_hullvert": inertia_hullvert,
                }
            elif "vertex" in mesh_attrib:
                name = mesh_name
                if not name:
                    raise ValueError("Inline MJCF mesh assets require a name.")
                try:
                    vertices = np.array(mesh_attrib["vertex"].split(), dtype=np.float32)
                except ValueError as exc:
                    raise ValueError(f"Inline MJCF mesh {name!r} has invalid vertex data.") from exc
                if len(vertices) % 3 != 0:
                    raise ValueError(
                        f"Inline MJCF mesh {name!r} vertex data must contain a multiple of 3 values; "
                        f"got {len(vertices)}."
                    )
                if len(vertices) < 9:
                    raise ValueError(f"Inline MJCF mesh {name!r} must contain at least 3 vertices.")
                vertices = vertices.reshape(-1, 3)

                faces = None
                face_data = mesh_attrib.get("face", "").strip()
                if face_data:
                    try:
                        faces = np.array(face_data.split(), dtype=np.int32)
                    except ValueError as exc:
                        raise ValueError(f"Inline MJCF mesh {name!r} has invalid face data.") from exc
                    if len(faces) % 3 != 0:
                        raise ValueError(
                            f"Inline MJCF mesh {name!r} face data must contain a multiple of 3 values; got {len(faces)}."
                        )
                    if np.any(faces < 0) or np.any(faces >= len(vertices)):
                        raise ValueError(f"Inline MJCF mesh {name!r} face data contains an invalid vertex index.")
                    faces = faces.reshape(-1, 3)

                normals = None
                if "normal" in mesh_attrib:
                    try:
                        normals = np.array(mesh_attrib["normal"].split(), dtype=np.float32)
                    except ValueError as exc:
                        raise ValueError(f"Inline MJCF mesh {name!r} has invalid normal data.") from exc
                    if len(normals) not in (3, 3 * len(vertices)):
                        raise ValueError(
                            f"Inline MJCF mesh {name!r} normal data must contain 3 shared values or 3 values per vertex; "
                            f"got {len(normals)} values for {len(vertices)} vertices."
                        )
                    normals = normals.reshape(-1, 3)
                    if len(normals) == 1:
                        normals = np.repeat(normals, len(vertices), axis=0)

                texcoords = None
                if "texcoord" in mesh_attrib:
                    try:
                        texcoords = np.array(mesh_attrib["texcoord"].split(), dtype=np.float32)
                    except ValueError as exc:
                        raise ValueError(f"Inline MJCF mesh {name!r} has invalid texcoord data.") from exc
                    if len(texcoords) != 2 * len(vertices):
                        raise ValueError(
                            f"Inline MJCF mesh {name!r} texcoord data must contain 2 values per vertex; "
                            f"got {len(texcoords)} values for {len(vertices)} vertices."
                        )
                    texcoords = texcoords.reshape(-1, 2)

                refpos, refquat = _parse_mesh_ref_pose(mesh.attrib, f"Inline MJCF mesh {name!r}")

                mesh_assets[name] = {
                    "vertices": vertices,
                    "faces": faces,
                    "normals": normals,
                    "texcoords": texcoords,
                    "refpos": refpos,
                    "refquat": refquat,
                    "scale": mesh_scale,
                    "maxhullvert": maxhullvert,
                    "inertia": inertia_mode,
                    "inertia_hullvert": inertia_hullvert,
                }
        for texture in asset.findall("texture"):
            tex_name = texture.attrib.get("name")
            tex_file = texture.attrib.get("file")
            builtin = texture.attrib.get("builtin", "none")
            if tex_name and not tex_file and builtin != "none":
                # Procedural MuJoCo textures (checker, gradient, flat) have no image; keep their
                # mean color so textured geoms such as floors keep their authored tone.
                rgb1 = np.array(texture.attrib.get("rgb1", "0.8 0.8 0.8").split(), dtype=np.float32)[:3]
                rgb2 = np.array(texture.attrib.get("rgb2", "0.5 0.5 0.5").split(), dtype=np.float32)[:3]
                # Flat textures fill everything but the bottom face of cube textures with rgb1.
                mean = rgb1 if builtin == "flat" else 0.5 * (rgb1 + rgb2)
                texture_assets[tex_name] = {"builtin_color": tuple(float(v) for v in mean)}
                continue
            if not tex_name or not tex_file:
                continue
            tex_path = os.path.join(texture_dir, tex_file)
            if not os.path.isabs(tex_path):
                tex_path = os.path.abspath(os.path.join(mjcf_dirname, tex_path))
            texture_assets[tex_name] = {"file": tex_path}
        for material in asset.findall("material"):
            mat_name = material.attrib.get("name")
            if not mat_name:
                continue
            mat_attrib = resolve_element_attrib(material, "material")
            texture = mat_attrib.get("texture") or mat_attrib.get("texture_rgba")
            # Default to a neutral tint only when MJCF supplies a base-color texture.
            default_rgba = "1 1 1 1" if texture else None
            material_assets[mat_name] = {
                "rgba": mat_attrib.get("rgba", default_rgba),
                "texture": texture,
            }
            for key in ("roughness", "metallic"):
                value = float(mat_attrib.get(key, "-1"))
                # Negative values mean unspecified in MJCF; keep mesh-file defaults.
                if value >= 0.0:
                    material_assets[mat_name][key] = value
        for hfield in asset.findall("hfield"):
            hfield_name = hfield.attrib.get("name")
            if not hfield_name:
                continue
            # Parse attributes
            nrow = int(hfield.attrib.get("nrow", "100"))
            ncol = int(hfield.attrib.get("ncol", "100"))
            # MJCF requires all four sizes; do not turn an invalid base into
            # the solver's sentinel for native fields without MJCF metadata.
            size_str = hfield.attrib.get("size", "")
            size_arr = np.array(size_str.split(), dtype=np.float32)
            if size_arr.size != 4:
                raise ValueError(f"MJCF heightfield {hfield_name!r} size must contain exactly four values")
            if not np.all(np.isfinite(size_arr)) or np.any(size_arr <= 0.0):
                raise ValueError(f"MJCF heightfield {hfield_name!r} size values must be finite and positive")
            size = tuple(size_arr)
            # Parse optional file path
            file_attr = hfield.attrib.get("file")
            file_path = None
            if file_attr:
                file_path = file_attr
                if not os.path.isabs(file_path):
                    file_path = os.path.abspath(os.path.join(mjcf_dirname, file_path))
            # Parse optional inline elevation data
            elevation_str = hfield.attrib.get("elevation")
            elevation_data = None
            if elevation_str and not file_attr:
                elevation_arr = np.array(elevation_str.split(), dtype=np.float32)
                if elevation_arr.size == nrow * ncol:
                    elevation_data = elevation_arr.reshape(nrow, ncol)
                elif verbose:
                    logger.warning(
                        "hfield '%s' elevation has %s values, expected %s (%sx%s), ignoring",
                        hfield_name,
                        elevation_arr.size,
                        nrow * ncol,
                        nrow,
                        ncol,
                    )
            hfield_assets[hfield_name] = {
                "nrow": nrow,
                "ncol": ncol,
                "size": size,  # (size_x, size_y, size_z, size_base)
                "file": file_path,
                "elevation": elevation_data,
            }

    # meshes loaded from files, keyed by file and load arguments, so a mesh asset
    # referenced by several geoms (e.g. visual and collision, or mirrored links) is parsed once
    mesh_file_cache: dict[tuple, list[Mesh]] = {}
    # unit-density mass properties of each mesh asset and scale in its inertia mode, or None where MuJoCo rejects it
    mesh_inertia_cache: dict[tuple, tuple[float, np.ndarray, np.ndarray] | None] = {}
    # vertices of .msh files without faces, keyed by file, or None for a file with faces
    msh_vertices_without_faces: dict[str, np.ndarray | None] = {}
    # inertia="exact" mesh assets whose face orientation has been checked
    exact_orientation_checked: set[str] = set()

    def mesh_hull_source(mesh_name: str) -> np.ndarray | None:
        """Return the vertices of a mesh asset without faces, whose faces MuJoCo takes from their convex hull."""
        mesh_asset = mesh_assets[mesh_name]
        if "vertices" in mesh_asset:
            return mesh_asset["vertices"] if mesh_asset["faces"] is None else None
        if not _is_mujoco_msh(mesh_asset):
            return None
        path = mesh_asset["file"]
        if path not in msh_vertices_without_faces:
            vertices, faces, _, _ = _load_mujoco_msh(path)
            msh_vertices_without_faces[path] = vertices if faces is None else None
        return msh_vertices_without_faces[path]

    def mode_sets_mass(mesh_name: str) -> bool:
        """Return whether a mesh asset's mass properties come from mesh_inertia() rather than from Mesh().

        Mesh() computes exact properties, but of the collision hull for a mesh without faces.
        """
        return mesh_assets[mesh_name]["inertia"] != "exact" or mesh_hull_source(mesh_name) is not None

    def mesh_inertia(
        mesh_name: str, scaling: np.ndarray, maxhullvert: int, meshes: list[Mesh] | None = None
    ) -> tuple[float, np.ndarray, np.ndarray] | None:
        """Return a mesh asset's unit-density mass properties in its ``inertia`` mode, as MuJoCo computes them.

        Args:
            mesh_name: Name of the ``<mesh>`` asset.
            scaling: Per-axis scale of the asset times the import scale.
            maxhullvert: Collision hull vertex limit.
            meshes: The asset's submeshes as a geom loaded them, so the file need not be loaded again.

        Returns:
            Mass [kg], center of mass [m] and inertia tensor about it [kg*m^2], or ``None`` when the mesh
            has too little surface area or volume for its mode, where MuJoCo rejects it.
        """
        key = (mesh_name, tuple(float(v) for v in np.asarray(scaling, dtype=np.float64).reshape(-1)))
        if key not in mesh_inertia_cache:
            mesh_asset = mesh_assets[mesh_name]
            mode, hullvert = mesh_asset["inertia"], mesh_asset["inertia_hullvert"]
            refpos, refquat = mesh_asset["refpos"], mesh_asset["refquat"]
            source = mesh_hull_source(mesh_name)
            if source is None:
                # MuJoCo reads a mesh file as one mesh, so combine its submeshes. A material override changes
                # only how a file splits into submeshes, so reuse a geom's load, except for a limited hull:
                # qhull's choice can depend on the vertex order, so it uses the asset loaded without overrides.
                if meshes is None or (mode == "convex" and hullvert > 0):
                    meshes = load_mesh_asset_geometry(mesh_name, scaling, maxhullvert)
                vertices, faces = _combine_meshes(meshes)
                hull_vertices = _undo_mesh_ref_pose(vertices, refpos, refquat, scaling)
            else:
                # MuJoCo gives a mesh without faces the faces of its convex hull, limited only by an
                # authored maxhullvert (mjCMesh::CopyGraph); Newton's collision hull may keep fewer.
                hull_vertices = np.asarray(source, dtype=np.float64)
                vertices = _apply_mesh_ref_pose(hull_vertices, None, refpos, refquat, scaling)[0]
                faces = _mesh_hull_faces(vertices, hullvert, hull_vertices)
            properties = (
                None if faces is None else _mesh_mass_properties(vertices, faces, mode, hullvert, hull_vertices)
            )
            if properties is None:
                logger.warning(
                    'MJCF mesh %r has too little surface area or volume for inertia="%s" and adds no mass; '
                    "MuJoCo rejects it.%s",
                    mesh_name,
                    mode,
                    "" if mode == "shell" else ' Use inertia="shell" to give a surface mesh mass.',
                )
            mesh_inertia_cache[key] = properties
        return mesh_inertia_cache[key]

    def load_mesh_asset(
        mesh_name: str,
        scaling: np.ndarray,
        maxhullvert: int,
        override_color: tuple[float, float, float] | None = None,
        override_texture: str | None = None,
    ) -> list[Mesh]:
        """Load a mesh asset's submeshes with the mass properties of its ``inertia`` mode.

        Args:
            mesh_name: Name of the ``<mesh>`` asset.
            scaling: Per-axis scale of the asset times the import scale.
            maxhullvert: Collision hull vertex limit.
            override_color: Optional material color.
            override_texture: Optional material texture.

        Returns:
            Submeshes whose mass properties add up to the whole mesh.
        """
        meshes = load_mesh_asset_geometry(mesh_name, scaling, maxhullvert, override_color, override_texture)
        if not mode_sets_mass(mesh_name):
            if mesh_name not in exact_orientation_checked:
                exact_orientation_checked.add(mesh_name)
                mesh_asset = mesh_assets[mesh_name]
                vertices, faces = _combine_meshes(meshes)
                vertices = _undo_mesh_ref_pose(vertices, mesh_asset["refpos"], mesh_asset["refquat"], scaling)
                if _has_inconsistent_orientation(vertices, faces):
                    logger.warning(
                        'MJCF mesh %r has faces with inconsistent orientation, which MuJoCo rejects for inertia="exact"; '
                        "Newton uses its exact signed volume anyway.",
                        mesh_name,
                    )
            # Newton's mesh mass properties already use the exact signed volume.
            return meshes
        properties = mesh_inertia(mesh_name, scaling, maxhullvert, meshes)
        if properties is None:
            # MuJoCo rejects such a mesh; give it no mass rather than another mode's mass.
            shares = [(0.0, np.zeros(3), np.zeros((3, 3)))] * len(meshes)
        else:
            mass, com, inertia = properties
            # Split the properties by surface area so the submeshes add up to the whole mesh. A color or
            # texture override loads a mesh file as one submesh instead of one per material.
            areas = np.array(
                [
                    np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
                    for t in (mesh.vertices[mesh.indices.reshape(-1, 3)] for mesh in meshes)
                ]
            )
            shares = [(mass * float(share), com, inertia * float(share)) for share in areas / areas.sum()]
        for mesh, (mass, com, inertia) in zip(meshes, shares, strict=True):
            mesh.mass = mass
            mesh.com = wp.vec3(com)
            mesh.inertia = wp.mat33(inertia)
            mesh.has_inertia = True
        return meshes

    def load_mesh_asset_geometry(
        mesh_name: str,
        scaling: np.ndarray,
        maxhullvert: int,
        override_color: tuple[float, float, float] | None = None,
        override_texture: str | None = None,
    ) -> list[Mesh]:
        """Load a mesh asset's submeshes, with exact mass properties only for ``inertia="exact"``.

        Args:
            mesh_name: Name of the ``<mesh>`` asset.
            scaling: Per-axis scale of the asset times the import scale.
            maxhullvert: Collision hull vertex limit.
            override_color: Optional material color.
            override_texture: Optional material texture.

        Returns:
            Submeshes after the asset's scale and reference pose.
        """
        mesh_asset = mesh_assets[mesh_name]
        # Mesh() computes exact mass properties; other modes are set by load_mesh_asset().
        compute_exact = mesh_asset["inertia"] == "exact"
        mesh_file = mesh_asset.get("file")
        if _is_mujoco_msh(mesh_asset):
            vertices, faces, normals, texcoords = _load_mujoco_msh(mesh_file)
        elif mesh_file:
            refpos = mesh_asset["refpos"]
            refquat = mesh_asset["refquat"]
            has_ref_pose = not (np.all(refpos == 0.0) and np.array_equal(refquat, (1.0, 0.0, 0.0, 0.0)))
            file_scale = (1.0, 1.0, 1.0) if has_ref_pose else scaling
            cache_key = None
            if override_texture is None or isinstance(override_texture, str):
                cache_key = (
                    os.fspath(mesh_asset["file"]),
                    tuple(float(v) for v in np.asarray(file_scale, dtype=np.float32).reshape(-1)),
                    maxhullvert,
                    None if override_color is None else tuple(float(v) for v in override_color),
                    override_texture,
                    compute_exact,
                )
            cached = mesh_file_cache.get(cache_key) if cache_key is not None else None
            if cached is None:
                cached = load_meshes_from_file(
                    mesh_asset["file"],
                    scale=file_scale,
                    maxhullvert=maxhullvert,
                    override_color=override_color,
                    override_texture=override_texture,
                    compute_inertia=compute_exact,
                    # MuJoCo's mass properties and fitted primitives depend on how it splits polygons.
                    triangulate_obj_like_mujoco=True,
                )
                if cache_key is not None:
                    mesh_file_cache[cache_key] = cached
            # hand out copies so per geom edits (e.g. dropping a texture) do not leak between shapes
            meshes = [mesh.copy() for mesh in cached]
            if not has_ref_pose:
                return meshes

            transformed_meshes = []
            for mesh in meshes:
                vertices, normals = _apply_mesh_ref_pose(mesh.vertices, mesh.normals, refpos, refquat, scaling)
                transformed_meshes.append(
                    Mesh(
                        vertices=vertices,
                        indices=_orient_mesh_faces(mesh.indices, scaling),
                        normals=normals,
                        uvs=mesh.uvs,
                        compute_inertia=mesh.has_inertia and compute_exact,
                        is_solid=mesh.is_solid,
                        maxhullvert=mesh.maxhullvert,
                        color=mesh.color,
                        roughness=mesh.roughness,
                        metallic=mesh.metallic,
                        texture=mesh.texture,
                    )
                )
            return transformed_meshes
        else:
            vertices = mesh_asset["vertices"]
            faces = mesh_asset["faces"]
            normals = mesh_asset["normals"]
            texcoords = mesh_asset["texcoords"]

        vertices, normals = _apply_mesh_ref_pose(
            vertices, normals, mesh_asset["refpos"], mesh_asset["refquat"], scaling
        )

        if faces is not None:
            faces = _orient_mesh_faces(faces, scaling)
        else:
            hull_vertices, faces = remesh_convex_hull(vertices, maxhullvert=maxhullvert)
            if normals is not None or texcoords is not None:
                source_index_by_vertex = {}
                for index, vertex in enumerate(vertices):
                    source_index_by_vertex.setdefault(tuple(vertex), index)
                source_indices = np.array(
                    [source_index_by_vertex[tuple(vertex)] for vertex in hull_vertices],
                    dtype=np.int32,
                )
                if normals is not None:
                    normals = normals[source_indices]
                if texcoords is not None:
                    texcoords = texcoords[source_indices]
            vertices = hull_vertices

        return [
            Mesh(
                vertices,
                faces,
                normals=normals,
                uvs=texcoords,
                compute_inertia=compute_exact,
                maxhullvert=maxhullvert,
                color=override_color,
                texture=override_texture,
            )
        ]

    axis_xform = wp.transform(wp.vec3(0.0), quat_between_axes(up_axis, builder.up_axis))
    xform = xform * axis_xform

    def parse_float(attrib, key, default) -> float:
        if key in attrib:
            if key in ("kp", "kv", "dampratio", "inheritrange"):
                return _parse_actuator_float(attrib[key])
            return float(attrib[key])
        else:
            return default

    # Whitelist of MJCF attributes whose ``mujoco.MjSpec.to_xml()`` can emit a
    # one-value shorthand for an otherwise multi-component vector (e.g.
    # ``solreflimit="0.02"`` for the ``(0.02, 1.0)`` default). For these keys
    # ``parse_vec`` pads the remaining components from the registered default
    # so the ``save_to_mjcf`` → re-import round-trip works. All other
    # multi-component callers keep the historical "replicate" semantics so a
    # ``vec5`` or ``vec6`` attribute does not silently change meaning.
    _SOLREF_SHORTHAND_KEYS = frozenset({"solref", "solreflimit", "solrefcontact", "solreffriction"})

    def parse_vec(attrib, key, default):
        if key in attrib:
            out = np.array(attrib[key].split(), dtype=np.float32)
        else:
            out = np.array(default, dtype=np.float32)

        length = len(out)
        # ``default`` can be ``None`` for callers that don't have a fixed
        # length (e.g. ``actuatorfrcrange``); in that case there's nothing
        # to pad against, so just return the parsed vector as-is.
        if length == 1 and default is not None and len(default) != 1:
            if key in _SOLREF_SHORTHAND_KEYS and len(default) >= 2:
                # MuJoCo's solref-style shorthand: trailing components fall
                # back to the registered default (e.g. dampratio=1.0).
                # SolverMuJoCo._solref_value_transformer applies the same rule
                # to the mujoco:solref and mujoco:solreflimit custom attributes.
                padded = (out[0], *(float(default[i]) for i in range(1, len(default))))
                return wp.types.vector(len(default), wp.float32)(*padded)
            # Legacy "replicate to fill" behaviour for vec3 attributes that
            # accept a single value (e.g. ``size="0.05"`` for a sphere).
            if len(default) == 3:
                return wp.types.vector(3, wp.float32)(out[0], out[0], out[0])
            # Unexpected shorthand on a multi-component attribute: warn so
            # silent semantic drift is visible in CI, and replicate to keep
            # the historical behaviour.
            warnings.warn(
                f"MJCF attribute {key!r} provided a single value but expects "
                f"{len(default)} components; replicating to fill. If this is a "
                f"MuJoCo shorthand please extend ``parse_vec``'s whitelist.",
                NewtonWarning,
                stacklevel=2,
            )
            return wp.types.vector(len(default), wp.float32)(*([float(out[0])] * len(default)))

        return wp.types.vector(length, wp.float32)(out)

    autolimits = compiler_attribs.get("autolimits", "true").lower() == "true"

    def is_limited(attrib: dict[str, Any], limited_key: str, range_key: str) -> bool:
        """Resolve a tri-state ``*limited`` attribute the way MuJoCo's compiler does."""
        limited = attrib.get(limited_key, "auto").lower()
        if limited in ("true", "false"):
            return limited == "true"
        has_range = range_key in attrib and any(parse_vec(attrib, range_key, None))
        if has_range and not autolimits:
            raise ValueError(
                f"MJCF element '{attrib.get('name', 'unnamed')}' has '{range_key}' but no '{limited_key}' "
                f'while compiler autolimits is false; set {limited_key}="true" or "false" explicitly.'
            )
        return has_range

    def is_slides_and_ball_base(joint_attribs: Sequence[dict[str, str]]) -> bool:
        """Whether a body's joints are slides along its X, Y and Z axes, followed by a ball joint at its origin.

        They can reach every pose, and their velocities are those of the body's origin, like those of a free joint.
        """
        if [attrib.get("type", "hinge") for attrib in joint_attribs] != ["slide", "slide", "slide", "ball"]:
            return False
        axes = [_unit_vector(parse_vec(attrib, "axis", (0.0, 0.0, 1.0))) for attrib in joint_attribs[:3]]
        if not np.allclose(axes, np.eye(3), rtol=0.0, atol=_AXIS_PARALLEL_TOLERANCE):
            return False
        return np.linalg.norm(parse_vec(joint_attribs[3], "pos", (0.0, 0.0, 0.0))) <= _HINGE_ANCHOR_TOLERANCE

    def warn_invalid_joint_solreflimit(joint_attrib: dict[str, Any]) -> None:
        if "solreflimit" not in joint_attrib:
            return
        solreflimit = parse_vec(joint_attrib, "solreflimit", DEFAULT_LIMIT_SOLREF)
        if not bool(solref_invalid_mask(solreflimit)):
            return
        warnings.warn(
            f"MJCF joint {joint_attrib.get('name', 'unnamed')!r}: invalid "
            f"solreflimit={joint_attrib['solreflimit']!r} (expected two "
            "same-sign non-zero components or the '0 0' sentinel); Newton "
            "joint_limit_ke/kd are not derived from this native value, which "
            "is forwarded to MuJoCo via mujoco.solreflimit (SOLREF_MODE_RAW). "
            "MuJoCo may silently disable the limit or divide by zero — fix the "
            "authored solreflimit or set model.mujoco.solreflimit_mode = "
            "SOLREF_MODE_FORCE_SPACE to switch to Newton force-space scaling.",
            NewtonWarning,
            stacklevel=3,
        )

    def imported_joint_solreflimit_mode(joint_attrib: dict[str, Any]) -> int:
        """Return native/raw or generic-gain provenance for an imported MJCF joint."""
        if "solreflimit" in joint_attrib:
            return SOLREF_MODE_RAW
        if default_joint_limit_gains_configured:
            return SOLREF_MODE_FORCE_SPACE
        return SOLREF_MODE_MJCF_DEFAULT

    def quat_from_euler_mjcf(e: wp.vec3, seq: str) -> wp.quat:
        """Convert MJCF euler to quaternion respecting per-character ``eulerseq`` case.

        For each character, lowercase is intrinsic (the axis rotates with the
        frame; right-multiply) and uppercase is extrinsic (the axis stays fixed
        in the parent frame; left-multiply). The default ``"xyz"`` yields
        ``qx*qy*qz``; ``"XYZ"`` yields ``qz*qy*qx``; mixed cases yield the
        corresponding hybrid.
        """
        half = np.asarray([float(e[0]), float(e[1]), float(e[2])]) * 0.5
        c = np.cos(half)
        s = np.sin(half)

        def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            aw, ax, ay, az = a
            bw, bx, by, bz = b
            return np.array(
                [
                    aw * bw - ax * bx - ay * by - az * bz,
                    aw * bx + ax * bw + ay * bz - az * by,
                    aw * by - ax * bz + ay * bw + az * bx,
                    aw * bz + ax * by - ay * bx + az * bw,
                ]
            )

        result = np.array([1.0, 0.0, 0.0, 0.0])  # identity (w, x, y, z)
        for n, ch in enumerate(seq):
            axis_idx = "xyz".index(ch.lower())
            q = np.zeros(4)
            q[0] = c[n]
            q[1 + axis_idx] = s[n]
            result = qmul(result, q) if ch.islower() else qmul(q, result)

        return wp.quat(float(result[1]), float(result[2]), float(result[3]), float(result[0]))

    def parse_orientation(attrib) -> wp.quat:
        if "quat" in attrib:
            wxyz = np.array(attrib["quat"].split(), dtype=float)
            return wp.normalize(wp.quat(*wxyz[1:], wxyz[0]))
        if "euler" in attrib:
            euler = np.array(attrib["euler"].split(), dtype=float)
            if use_degrees:
                euler *= np.pi / 180
            # Keep MuJoCo-compatible semantics for non-XYZ sequences.
            return quat_from_euler_mjcf(wp.vec3(euler), eulerseq)
        if "axisangle" in attrib:
            axisangle = np.array(attrib["axisangle"].split(), dtype=float)
            angle = axisangle[3]
            if use_degrees:
                angle *= np.pi / 180
            axis = wp.normalize(wp.vec3(*axisangle[:3]))
            return wp.quat_from_axis_angle(axis, float(angle))
        if "xyaxes" in attrib:
            xyaxes = np.array(attrib["xyaxes"].split(), dtype=float)
            xaxis = wp.normalize(wp.vec3(*xyaxes[:3]))
            yaxis = wp.vec3(*xyaxes[3:])
            zaxis = wp.normalize(wp.cross(xaxis, yaxis))
            yaxis = wp.normalize(wp.cross(zaxis, xaxis))
            rot_matrix = np.array([xaxis, yaxis, zaxis]).T
            return wp.quat_from_matrix(wp.mat33(rot_matrix))
        if "zaxis" in attrib:
            zaxis = np.array(attrib["zaxis"].split(), dtype=float)
            zaxis /= np.linalg.norm(zaxis)
            return quat_from_zaxis(zaxis)
        return wp.quat_identity()

    def quat_from_zaxis(zaxis: np.ndarray) -> wp.quat:
        """Rotate local +Z onto the unit vector ``zaxis`` like MuJoCo's ``mjuu_z2quat``."""
        axis = np.array([-zaxis[1], zaxis[0], 0.0])
        axis_norm_sq = np.dot(axis, axis)
        # Match MuJoCo's mjuu_z2quat, including mjuu_normvec's mjEPS cutoff.
        if axis_norm_sq < 1e-14:
            axis = np.array([1.0, 0.0, 0.0])
            axis_norm = 0.0
        else:
            axis_norm = np.sqrt(axis_norm_sq)
            axis /= axis_norm
        half_angle = 0.5 * np.arctan2(axis_norm, zaxis[2])
        return wp.quat(*(axis * np.sin(half_angle)), np.cos(half_angle))

    def parse_fromto_transform(
        attrib, incoming_xform: wp.transform | None = None, zero_length_error: str | None = None
    ) -> tuple[wp.transform, float]:
        """Parse a MuJoCo fromto segment into its transform and half-length."""
        values = np.array(parse_vec(attrib, "fromto", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)), dtype=np.float64)
        start = values[0:3]
        end = values[3:6]

        position = wp.vec3(*((start + end) * 0.5 * scale))
        # Match MuJoCo's compiler, which points local +Z from the second endpoint to the first.
        direction = start - end
        length = float(np.linalg.norm(direction))
        # MuJoCo rejects authored fromto segments shorter than 1e-7, so test the length before
        # applying the import scale; longer short segments keep their length.
        if length < 1.0e-7:
            if zero_length_error is not None:
                raise ValueError(zero_length_error)
            local_xform = wp.transform(position, wp.quat_identity())
            half_length = 0.0
        else:
            local_xform = wp.transform(position, quat_from_zaxis(direction / length))
            half_length = length * 0.5 * scale

        # Build the segment frame locally, then compose it with the parent frame so the parent's
        # rotation about the segment axis is kept (MuJoCo composes the frame after the segment).
        if incoming_xform is not None:
            local_xform = incoming_xform * local_xform
        return local_xform, half_length

    def parse_shapes(
        defaults,
        body_name,
        link,
        geoms,
        density,
        visible=True,
        just_visual=False,
        incoming_xform=None,
        label_prefix="",
        contribute_inertia=True,
        target_builder=None,
    ):
        shape_builder = builder if target_builder is None else target_builder
        shapes = []
        name_key = (label_prefix, body_name, just_visual)
        for geo_count, geom in enumerate(geoms):
            geom_class = geom.attrib.get("class")
            if geom_class is not None and is_ignored_class(geom_class):
                continue
            geom_defaults = resolve_class_defaults(geom_class, defaults)
            geom_attrib = merge_attrib(geom_defaults.get("geom", {}), geom.attrib, tag="geom")

            raw_geom_name = geom.attrib.get("name")
            geom_name = geom_attrib.get("name")
            if geom_name is None:
                # Keep the usual index unless another list (e.g. a <frame>) or an authored geom has the label.
                taken = used_geom_names.setdefault(label_prefix, set())
                suffix = "_visual" if just_visual else ""
                geom_name = f"{body_name}_geom_{geo_count}{suffix}"
                if geom_name in taken:
                    # Otherwise take the lowest unused index; every index below the hint is taken.
                    index = next_geom_index.get(name_key, 0)
                    while (geom_name := f"{body_name}_geom_{index}{suffix}") in taken:
                        index += 1
                    next_geom_index[name_key] = index + 1
                taken.add(geom_name)
            geom_type = geom_attrib.get("type", "sphere")
            fit_to_mesh = False
            if "mesh" in geom_attrib:
                if geom_type in {"sphere", "capsule", "cylinder", "ellipsoid", "box"}:
                    fit_to_mesh = True
                else:
                    geom_type = "mesh"
            if "hfield" in geom_attrib:
                geom_type = "hfield"

            ignore_geom = False
            for pattern in ignore_names:
                if re.match(pattern, geom_name):
                    ignore_geom = True
                    break
            if ignore_geom:
                continue

            geom_size = parse_vec(geom_attrib, "size", [1.0, 1.0, 1.0]) * scale
            geom_pos = parse_vec(geom_attrib, "pos", (0.0, 0.0, 0.0)) * scale
            geom_rot = parse_orientation(geom_attrib)
            tf = wp.transform(geom_pos, geom_rot)
            if incoming_xform is not None:
                tf = incoming_xform * tf

            if "fromto" in geom_attrib and geom_type in {"box", "ellipsoid"}:
                # MuJoCo spans the segment along local Z and uses size[0] for both cross-section axes.
                tf, geom_half_length = parse_fromto_transform(geom_attrib, incoming_xform)
                geom_size = np.array([geom_size[0], geom_size[0], geom_half_length], dtype=np.float32)

            geom_density = parse_float(geom_attrib, "density", density)
            geom_mass_explicit = None
            explicit_mass_handled = False

            # MuJoCo: explicit mass attribute (from <geom mass="..."> or class defaults).
            # Skip density-based mass contribution and compute inertia directly from mass.
            if "mass" in geom_attrib:
                geom_mass_explicit = parse_float(geom_attrib, "mass", 0.0)
                geom_density = 0.0

            geom_group = int(geom_attrib.get("group", 0))
            if not contribute_inertia or not (inertia_group_range[0] <= geom_group <= inertia_group_range[1]):
                geom_density = 0.0
                geom_mass_explicit = None

            primitive_shell_inertia = geom_attrib.get("shellinertia", "false").lower() == "true" and geom_type in {
                "sphere",
                "capsule",
                "cylinder",
                "ellipsoid",
                "box",
            }
            if primitive_shell_inertia and not (np.isfinite(geom_density) and geom_density >= 0.0):
                # The shape gets no density below, so validate it here like ShapeConfig would.
                raise ValueError(f"density must be finite and >= 0 (got {geom_density}).")

            shape_cfg = builder.default_shape_cfg.copy()
            # Keep floor colliders in MuJoCo's default visible groups.
            shape_cfg.is_visible = visible or (not just_visual and geom_type == "plane" and 0 <= geom_group <= 2)
            shape_cfg.has_shape_collision = not just_visual
            shape_cfg.has_particle_collision = not just_visual
            shape_cfg.density = 0.0 if primitive_shell_inertia else geom_density

            # Respect MJCF contype/conaffinity=0: disable automatic broadphase contacts
            # while keeping the shape as a collider for explicit <pair> contacts.
            contype = int(geom_attrib.get("contype", 1))
            conaffinity = int(geom_attrib.get("conaffinity", 1))
            if contype == 0 and conaffinity == 0 and not just_visual:
                shape_cfg.collision_group = 0

            # Parse MJCF friction: "slide [torsion [roll]]"
            # Can't use parse_vec - it would replicate single values to all dimensions
            if "friction" in geom_attrib:
                friction_values = np.array(geom_attrib["friction"].split(), dtype=np.float32)

                if len(friction_values) >= 1:
                    # MJCF has one sliding coefficient: it replaces the whole friction pair, so a
                    # builder default mu_static only applies to geoms without an explicit friction.
                    shape_cfg.mu = float(friction_values[0])
                    shape_cfg.mu_static = None

                if len(friction_values) >= 2:
                    shape_cfg.mu_torsional = float(friction_values[1])

                if len(friction_values) >= 3:
                    shape_cfg.mu_rolling = float(friction_values[2])

            if "condim" in geom_attrib:
                shape_cfg.friction_mode = friction_mode_from_condim(int(geom_attrib["condim"]))

            # MuJoCo 3.9 margin/gap match shape_margin/shape_gap (identity import).
            # legacy_margin_gap=True restores the pre-3.9 mj_margin - mj_gap form.
            mj_gap = float(geom_attrib.get("gap", "0")) * scale
            if "margin" in geom_attrib:
                mj_margin = float(geom_attrib["margin"]) * scale
                if legacy_margin_gap:
                    newton_margin = mj_margin - mj_gap
                    if newton_margin < 0.0:
                        warnings.warn(
                            f"Geom '{geom_name}': legacy translation yields "
                            f"negative margin (mj_margin={mj_margin}, "
                            f"mj_gap={mj_gap}).",
                            NewtonWarning,
                            stacklevel=2,
                        )
                    shape_cfg.margin = newton_margin
                else:
                    shape_cfg.margin = mj_margin
            if "gap" in geom_attrib:
                shape_cfg.gap = mj_gap

            custom_attributes = (
                parse_custom_attributes(geom_attrib, builder_custom_attr_shape, parsing_mode="mjcf")
                if shape_builder is builder
                else {}
            )
            if shape_builder is builder:
                # Preserve both source masks and the namespace in which their
                # bit positions were authored for a possible MuJoCo round trip.
                if "mujoco:contype" in builder.custom_attributes:
                    custom_attributes["mujoco:contype"] = contype & 0xFFFFFFFF
                if "mujoco:conaffinity" in builder.custom_attributes:
                    custom_attributes["mujoco:conaffinity"] = conaffinity & 0xFFFFFFFF
                custom_attributes[collision_mask_domain_key] = collision_mask_domain
            if has_solref_mode and shape_builder is builder:
                # Authored solref → RAW (forwarded verbatim); unauthored →
                # MJCF_DEFAULT (force-space scaling is strictly opt-in for
                # shapes — no auto-promote, unlike joint limits). See
                # docs/solvers/mujoco.rst > "Shape-material contact
                # stiffness and damping".
                custom_attributes[solref_mode_key] = (
                    SOLREF_MODE_RAW if "solref" in geom_attrib else SOLREF_MODE_MJCF_DEFAULT
                )
            shape_label = f"{label_prefix}/{geom_name}" if label_prefix else geom_name
            shape_kwargs = {
                "label": shape_label,
                "body": link,
                "cfg": shape_cfg,
                "custom_attributes": custom_attributes,
            }

            material_name = geom_attrib.get("material")
            material_info = material_assets.get(material_name, {})
            rgba = geom_attrib.get("rgba", material_info.get("rgba"))
            material_color = None
            builtin_color = texture_assets.get(material_info.get("texture"), {}).get("builtin_color")
            if builtin_color is not None and "rgba" not in geom_attrib:
                # MuJoCo multiplies the material rgba (default white) with the texture color.
                tint = np.array((rgba or "1 1 1 1").split(), dtype=np.float32)
                tint = np.pad(tint, (0, max(0, 4 - tint.size)), constant_values=1.0)
                rgba = " ".join(str(v) for v in (*(np.array(builtin_color) * tint[:3]), tint[3]))
            if rgba is not None:
                rgba_values = np.array(rgba.split(), dtype=np.float32)
                if len(rgba_values) >= 3:
                    material_color = (
                        float(rgba_values[0]),
                        float(rgba_values[1]),
                        float(rgba_values[2]),
                    )
                    shape_kwargs["color"] = material_color
                if len(rgba_values) >= 4:
                    opacity = clamp_imported_opacity(rgba_values[3], "MJCF geom rgba")
                    if opacity is not None:
                        shape_kwargs["opacity"] = opacity

            texture = None
            texture_name = material_info.get("texture")
            if texture_name:
                texture_asset = texture_assets.get(texture_name)
                if texture_asset and "file" in texture_asset:
                    # Pass texture path directly for lazy loading by the viewer
                    texture = texture_asset["file"]

            # Fit primitive to mesh: load mesh vertices, compute fitted sizes,
            # and override geom_size / tf so the primitive handlers below work
            # transparently.
            if fit_to_mesh:
                mesh_name = geom_attrib.get("mesh")
                if mesh_name is None or mesh_name not in mesh_assets:
                    if verbose:
                        logger.warning("mesh asset for fitting not found for %s, skipping geom", geom_name)
                    continue
                else:
                    scaling = np.asarray(mesh_assets[mesh_name]["scale"]) * scale
                    maxhullvert = mesh_assets[mesh_name].get("maxhullvert", mesh_maxhullvert)

                    m_meshes = load_mesh_asset_geometry(mesh_name, scaling, maxhullvert)
                    # Combine all sub-meshes into one vertex array for fitting.
                    all_vertices, all_faces = _combine_meshes(m_meshes)

                    fitscale = parse_float(geom_attrib, "fitscale", 1.0)

                    # Both fits work in the mesh's principal-axis frame from the mode's mass
                    # properties, as mjCMesh::FitGeom does on the mesh MuJoCo has moved to it.
                    properties = mesh_inertia(mesh_name, scaling, maxhullvert, m_meshes)
                    if properties is None:
                        # MuJoCo rejects the mesh (mesh_inertia() warns); keep the exact volume's box.
                        com, half_extents, principal_rot = compute_inertia_box_mesh(all_vertices, all_faces.flatten())
                        # Sort half-extents so the largest is last (Z), matching MuJoCo's
                        # convention where capsule/cylinder axis aligns with Z.
                        he_arr = np.array([*half_extents])
                        sort_order = np.argsort(he_arr)
                        he = he_arr[sort_order]

                        # The columns of rot_mat are the principal axes in the mesh frame, in
                        # eigenvalue order; reorder them to match the sorted half-extents,
                        # so the axis with the largest half-extent becomes the geom's Z.
                        rot_mat = np.array(wp.quat_to_matrix(principal_rot)).reshape(3, 3)
                        sorted_mat = rot_mat[:, sort_order]
                        if np.linalg.det(sorted_mat) < 0:
                            sorted_mat[:, 0] = -sorted_mat[:, 0]
                        fit_rot = wp.quat_from_matrix(wp.mat33(*sorted_mat.flatten().tolist()))
                    else:
                        # MuJoCo's principal frame, whose half-sizes increase so the largest is along Z.
                        # Another eigensolver may pick a frame a half turn about an axis away: the same
                        # primitive, but a different geom_quat than MuJoCo's.
                        com, he, principal_quat = _mujoco_inertia_box(*properties)
                        sorted_mat = _quat_to_matrix_wxyz(principal_quat)
                        fit_rot = wp.quat(*principal_quat[1:], principal_quat[0])
                    com = np.array([*com], dtype=np.float64)
                    center = com

                    if fitaabb:
                        # AABB mode: compute the bounding box in the principal-axis frame.
                        principal_vertices = (np.asarray(all_vertices, dtype=np.float64) - com) @ sorted_mat
                        aabb_min, aabb_max = compute_aabb(principal_vertices)
                        half_sizes = (aabb_max - aabb_min) / 2.0
                        center = com + sorted_mat @ ((aabb_min + aabb_max) / 2.0)

                        if geom_type == "sphere":
                            geom_size = np.array([np.max(half_sizes)]) * fitscale
                        elif geom_type in {"capsule", "cylinder"}:
                            r = max(half_sizes[0], half_sizes[1])
                            h = half_sizes[2]
                            if geom_type == "capsule":
                                h = max(h - r, 0.0)
                            geom_size = np.array([r, h]) * fitscale
                        elif geom_type in {"box", "ellipsoid"}:
                            geom_size = half_sizes * fitscale
                        else:
                            if verbose:
                                logger.warning("unsupported fit type %s for %s", geom_type, geom_name)
                            fit_to_mesh = False
                    else:
                        # Equivalent inertia box mode (default): compute the box whose inertia tensor
                        # matches the mesh's in its inertia mode.
                        if geom_type == "sphere":
                            geom_size = np.array([np.mean(he)]) * fitscale
                        elif geom_type in {"capsule", "cylinder"}:
                            r = (he[0] + he[1]) / 2.0
                            h = he[2]
                            if geom_type == "capsule":
                                # Subtract r/2 (not full r) to match MuJoCo.
                                h = max(h - r / 2.0, 0.0)
                            geom_size = np.array([r, h]) * fitscale
                        elif geom_type in {"box", "ellipsoid"}:
                            geom_size = he * fitscale
                        else:
                            if verbose:
                                logger.warning("unsupported fit type %s for %s", geom_type, geom_name)
                            fit_to_mesh = False

                    if fit_to_mesh:
                        # Shift the geom origin to the fitted center and rotate to the
                        # principal-axis frame.
                        tf = tf * wp.transform(wp.vec3(*center), fit_rot)

            geom_shape_start = len(shapes)
            if geom_type == "sphere":
                s = shape_builder.add_shape_sphere(
                    xform=tf,
                    radius=geom_size[0],
                    **shape_kwargs,
                )
                shapes.append(s)

            elif geom_type == "box":
                s = shape_builder.add_shape_box(
                    xform=tf,
                    hx=geom_size[0],
                    hy=geom_size[1],
                    hz=geom_size[2],
                    **shape_kwargs,
                )
                shapes.append(s)

            elif geom_type == "mesh" and parse_meshes:
                mesh_attrib = geom_attrib.get("mesh")
                if mesh_attrib is None:
                    if verbose:
                        logger.warning("mesh attribute not defined for %s, skipping", geom_name)
                    continue
                elif mesh_attrib not in mesh_assets:
                    if verbose:
                        logger.warning("mesh asset %s not found, skipping", geom_attrib["mesh"])
                    continue
                mesh_asset = mesh_assets[geom_attrib["mesh"]]
                mesh_label = mesh_asset.get("file", geom_attrib["mesh"])
                mesh_scale = mesh_asset["scale"]
                scaling = np.array(mesh_scale) * scale
                # as per the Mujoco XML reference, ignore geom size attribute

                # get maxhullvert value from mesh assets
                maxhullvert = mesh_assets[geom_attrib["mesh"]].get("maxhullvert", mesh_maxhullvert)

                m_meshes = load_mesh_asset(
                    geom_attrib["mesh"],
                    scaling,
                    maxhullvert,
                    override_color=material_color,
                    override_texture=texture,
                )
                explicit_mesh_density = None
                # A mesh that its inertia mode gives no mass adds none (see load_mesh_asset); a zero
                # density keeps compute_inertia_shape() from falling back to the exact volume.
                if mode_sets_mass(geom_attrib["mesh"]) and all(m.has_inertia and m.mass == 0.0 for m in m_meshes):
                    explicit_mesh_density = 0.0
                    explicit_mass_handled = True
                elif geom_mass_explicit is not None and geom_mass_explicit > 0.0 and link >= 0:
                    unit_density_mass = sum(
                        compute_inertia_shape(
                            GeoType.MESH,
                            wp.vec3(1.0),
                            m_mesh,
                            density=1.0,
                            is_solid=shape_cfg.is_solid,
                            thickness=shape_cfg.margin,
                        )[0]
                        for m_mesh in m_meshes
                    )
                    if unit_density_mass > 0.0:
                        explicit_mesh_density = geom_mass_explicit / unit_density_mass
                        explicit_mass_handled = True
                for m_mesh in m_meshes:
                    if "roughness" in material_info:
                        m_mesh.roughness = material_info["roughness"]
                    if "metallic" in material_info:
                        m_mesh.metallic = material_info["metallic"]
                    if m_mesh.texture is not None and m_mesh.uvs is None:
                        if verbose:
                            logger.warning("mesh %s has a texture but no UVs; texture will be ignored.", mesh_label)
                        m_mesh.texture = None
                    # Mesh shapes must not use cfg.sdf_*; SDFs are built on the mesh itself.
                    mesh_shape_kwargs = dict(shape_kwargs)
                    mesh_cfg = shape_cfg.copy()
                    mesh_cfg.sdf_max_resolution = None
                    mesh_cfg.sdf_target_voxel_size = None
                    mesh_cfg.sdf_narrow_band_range = (-0.1, 0.1)
                    if explicit_mesh_density is not None:
                        mesh_cfg.density = explicit_mesh_density
                    mesh_shape_kwargs["cfg"] = mesh_cfg
                    s = shape_builder.add_shape_mesh(
                        xform=tf,
                        mesh=m_mesh,
                        **mesh_shape_kwargs,
                    )
                    shapes.append(s)

            elif geom_type in {"capsule", "cylinder"}:
                if "fromto" in geom_attrib:
                    tf, geom_height = parse_fromto_transform(geom_attrib, incoming_xform)
                    geom_radius = geom_size[0]

                else:
                    geom_radius = geom_size[0]
                    geom_height = geom_size[1]

                if geom_type == "cylinder":
                    s = shape_builder.add_shape_cylinder(
                        xform=tf,
                        radius=geom_radius,
                        half_height=geom_height,
                        **shape_kwargs,
                    )
                    shapes.append(s)
                else:
                    s = shape_builder.add_shape_capsule(
                        xform=tf,
                        radius=geom_radius,
                        half_height=geom_height,
                        **shape_kwargs,
                    )
                    shapes.append(s)

            elif geom_type == "hfield" and parse_meshes:
                hfield_name = geom_attrib.get("hfield")
                if hfield_name is None:
                    if verbose:
                        logger.warning("hfield attribute not defined for %s, skipping", geom_name)
                    continue
                elif hfield_name not in hfield_assets:
                    if verbose:
                        logger.warning("hfield asset '%s' not found, skipping", hfield_name)
                    continue

                hfield_asset = hfield_assets[hfield_name]
                nrow, ncol = hfield_asset["nrow"], hfield_asset["ncol"]

                # MuJoCo's row conventions are PER SOURCE (verified against
                # mujoco 3.10/3.11 with mj_ray probes on asymmetric fields):
                # it reverses rows when parsing the inline XML ``elevation``
                # string and when loading PNG images (row 0 lands at maximum
                # y, the image-top convention), but loads its custom binary
                # format as stored (row 0 = minimum y, which already matches
                # Newton's grid).
                if hfield_asset["elevation"] is not None:
                    elevation = hfield_asset["elevation"]
                    flip_rows = True
                elif hfield_asset["file"] is not None:
                    elevation = load_heightfield_elevation(hfield_asset["file"], nrow, ncol)
                    flip_rows = hfield_asset["file"].lower().endswith(".png")
                else:
                    elevation = np.zeros((nrow, ncol), dtype=np.float32)
                    flip_rows = False

                # Reproduce MuJoCo's elevation normalization exactly:
                # (v - min) / (max - min), with CONSTANT data compiling to
                # zeros (surface at the geom origin — verified against
                # mujoco 3.10/3.11).
                elevation = np.asarray(elevation, dtype=np.float32)
                e_min, e_max = float(elevation.min()), float(elevation.max())
                if e_max > e_min:
                    elevation = (elevation - e_min) / (e_max - e_min)
                else:
                    elevation = np.zeros_like(elevation)

                if flip_rows:
                    elevation = elevation[::-1]
                elevation = np.ascontiguousarray(elevation)

                # Convert MuJoCo size (size_x, size_y, size_z, size_base) to Newton format.
                # In MuJoCo, the heightfield's lowest point (data=0) is at the geom origin,
                # so min_z=0 and max_z=size_z. Preserve the base separately for MuJoCo.
                mj_size_x, mj_size_y, mj_size_z, mj_size_base = hfield_asset["size"]
                if shape_builder is builder:
                    custom_attributes["mujoco:hfield_base"] = mj_size_base * scale
                heightfield = Heightfield(
                    data=elevation,
                    nrow=nrow,
                    ncol=ncol,
                    hx=mj_size_x * scale,
                    hy=mj_size_y * scale,
                    min_z=0.0,
                    max_z=mj_size_z * scale,
                )

                # Heightfields are always static — don't pass body from shape_kwargs
                hfield_kwargs = {k: v for k, v in shape_kwargs.items() if k != "body"}
                s = shape_builder.add_shape_heightfield(
                    xform=tf,
                    heightfield=heightfield,
                    **hfield_kwargs,
                )
                shapes.append(s)

            elif geom_type == "plane":
                # Use xform directly - plane has local normal (0,0,1) and passes through origin
                # The transform tf positions and orients the plane in world space
                # MuJoCo planes are always infinite for collision; pass 0 extents.
                s = shape_builder.add_shape_plane(
                    xform=tf,
                    width=0.0,
                    length=0.0,
                    **shape_kwargs,
                )
                shapes.append(s)

            elif geom_type == "ellipsoid":
                s = shape_builder.add_shape_ellipsoid(
                    xform=tf,
                    rx=geom_size[0],
                    ry=geom_size[1],
                    rz=geom_size[2],
                    **shape_kwargs,
                )
                shapes.append(s)

            else:
                if verbose:
                    logger.warning("MJCF parsing shape %s issue: geom type %s is unsupported", geom_name, geom_type)

            if shape_builder is builder and raw_geom_name and len(shapes) > geom_shape_start:
                # Preserve the first shape for multi-part meshes and visual/collider copies.
                raw_geom_name_to_idx.setdefault(raw_geom_name, shapes[geom_shape_start])

            if primitive_shell_inertia and link >= 0 and not shape_builder.body_lock_inertia[link]:
                if geom_type in {"capsule", "cylinder"}:
                    shell_size = (geom_radius, geom_height)
                elif geom_type == "sphere":
                    shell_size = geom_size[:1]
                else:
                    shell_size = geom_size
                # MuJoCo rejects non-positive sizes; leave them to the solid path rather than divide by zero area.
                if min(shell_size) > 0.0:
                    unit_area, unit_inertia = _mjcf_primitive_shell_inertia(geom_type, shell_size)
                    shell_mass = float(
                        geom_mass_explicit if geom_mass_explicit is not None else geom_density * unit_area
                    )
                    if shell_mass > 0.0:
                        inertia = wp.mat33(np.diag(unit_inertia * shell_mass))
                        shape_builder._update_body_mass(link, shell_mass, inertia, tf.p, tf.q)
                    explicit_mass_handled = geom_mass_explicit is not None

            # Handle explicit mass: compute inertia using existing functions, add to body.
            # Visual geoms can still contribute authored mass when parse_visuals=True.
            if geom_mass_explicit is not None and geom_mass_explicit > 0.0 and link >= 0 and not explicit_mass_handled:
                from ..geometry.inertia import (  # noqa: PLC0415
                    compute_inertia_box_from_mass,
                    compute_inertia_capsule,
                    compute_inertia_cylinder,
                    compute_inertia_ellipsoid,
                    compute_inertia_sphere,
                )

                # Compute inertia by calling functions with density=1.0, then scale by mass ratio
                # This avoids manual volume computation - functions handle it internally
                com = wp.vec3()  # center of mass (at origin for primitives)
                inertia_tensor = wp.mat33()
                inertia_computed = False

                if geom_type == "sphere":
                    r = geom_size[0]
                    m_computed, com, inertia_tensor = compute_inertia_sphere(1.0, r)
                    if m_computed >= _MIN_EXPLICIT_MASS_REFERENCE_MASS:
                        inertia_tensor = inertia_tensor * (geom_mass_explicit / m_computed)
                        inertia_computed = True
                elif geom_type == "box":
                    # Box has a direct mass-based function - no scaling needed
                    # geom_size is already half-extents, so use directly
                    hx, hy, hz = geom_size[0], geom_size[1], geom_size[2]
                    inertia_tensor = compute_inertia_box_from_mass(geom_mass_explicit, hx, hy, hz)
                    inertia_computed = True
                elif geom_type == "cylinder":
                    m_computed, com, inertia_tensor = compute_inertia_cylinder(1.0, geom_radius, geom_height)
                    if m_computed >= _MIN_EXPLICIT_MASS_REFERENCE_MASS:
                        inertia_tensor = inertia_tensor * (geom_mass_explicit / m_computed)
                        inertia_computed = True
                elif geom_type == "capsule":
                    m_computed, com, inertia_tensor = compute_inertia_capsule(1.0, geom_radius, geom_height)
                    if m_computed >= _MIN_EXPLICIT_MASS_REFERENCE_MASS:
                        inertia_tensor = inertia_tensor * (geom_mass_explicit / m_computed)
                        inertia_computed = True
                elif geom_type == "ellipsoid":
                    rx, ry, rz = geom_size[0], geom_size[1], geom_size[2]
                    m_computed, com, inertia_tensor = compute_inertia_ellipsoid(1.0, rx, ry, rz)
                    if m_computed >= _MIN_EXPLICIT_MASS_REFERENCE_MASS:
                        inertia_tensor = inertia_tensor * (geom_mass_explicit / m_computed)
                        inertia_computed = True
                else:
                    warnings.warn(
                        f"explicit mass ({geom_mass_explicit}) on geom '{geom_name}' "
                        f"with type '{geom_type}' is not supported — mass will be ignored",
                        NewtonWarning,
                        stacklevel=2,
                    )

                # Add explicit mass and computed inertia to body (skip if inertia is locked by <inertial>)
                if inertia_computed and not shape_builder.body_lock_inertia[link]:
                    com_body = wp.transform_point(tf, com)
                    shape_builder._update_body_mass(link, geom_mass_explicit, inertia_tensor, com_body, tf.q)

        return shapes

    def accumulate_inertia_from_unloaded_geoms(defaults, body_name, link, geoms, incoming_xform=None, label_prefix=""):
        """Accumulate inertia from geoms not loaded as shapes, via a scratch builder."""
        if link < 0 or not geoms:
            return
        inertia_builder = ModelBuilder()
        inertia_link = inertia_builder.add_link()
        parse_shapes(
            defaults,
            body_name,
            inertia_link,
            geoms,
            density=default_shape_density,
            just_visual=True,
            visible=False,
            incoming_xform=incoming_xform,
            label_prefix=label_prefix,
            target_builder=inertia_builder,
        )
        mass = inertia_builder.body_mass[inertia_link]
        if mass > 0.0 and not builder.body_lock_inertia[link]:
            builder._update_body_mass(
                link,
                mass,
                inertia_builder.body_inertia[inertia_link],
                inertia_builder.body_com[inertia_link],
                wp.quat_identity(),
            )

    def _parse_sites_impl(defaults, body_name, link, sites, incoming_xform=None, label_prefix=""):
        """Parse site elements from MJCF."""
        from ..geometry import GeoType  # noqa: PLC0415

        site_shapes = []
        for site_count, site in enumerate(sites):
            site_class = site.attrib.get("class")
            if site_class is not None and is_ignored_class(site_class):
                continue
            site_attrib = resolve_element_attrib(site, "site", defaults)

            raw_site_name = site.attrib.get("name")
            site_name = site_attrib.get("name", f"{body_name}_site_{site_count}")

            # Check if site should be ignored by name
            ignore_site = False
            for pattern in ignore_names:
                if re.match(pattern, site_name):
                    ignore_site = True
                    break
            if ignore_site:
                continue

            # Parse site type (defaults to sphere if not specified)
            site_type = site_attrib.get("type", "sphere")

            # Parse site size matching MuJoCo behavior:
            # - Default is [0.005, 0.005, 0.005]
            # - Partial values fill remaining with defaults (NOT replicating first value)
            # - size="0.001" → [0.001, 0.005, 0.005] (matches MuJoCo)
            # Note: This differs from parse_vec which would replicate single values
            site_size = np.array([0.005, 0.005, 0.005], dtype=np.float32)
            if "size" in site_attrib:
                size_values = np.array(site_attrib["size"].split(), dtype=np.float32)
                for i, val in enumerate(size_values):
                    if i < 3:
                        site_size[i] = val
            site_size *= scale

            if "fromto" in site_attrib:
                if "pos" in site_attrib:
                    raise ValueError(f"MJCF site '{site_name}' cannot define both pos and fromto")
                if site_type not in {"capsule", "cylinder", "ellipsoid", "box"}:
                    raise ValueError(f"MJCF site '{site_name}' cannot use fromto with type '{site_type}'")
                site_xform, half_length = parse_fromto_transform(
                    site_attrib,
                    incoming_xform,
                    zero_length_error=f"MJCF site '{site_name}' has a zero-length fromto segment",
                )
                if site_type in {"capsule", "cylinder"}:
                    site_size[1] = half_length
                else:
                    site_size = np.array([site_size[0], site_size[0], half_length], dtype=np.float32)
            else:
                site_pos = parse_vec(site_attrib, "pos", (0.0, 0.0, 0.0)) * scale
                site_xform = wp.transform(site_pos, parse_orientation(site_attrib))
                if incoming_xform is not None:
                    site_xform = incoming_xform * site_xform

            site_size = wp.vec3(site_size)

            # Map MuJoCo site types to Newton GeoType
            type_map = {
                "sphere": GeoType.SPHERE,
                "box": GeoType.BOX,
                "capsule": GeoType.CAPSULE,
                "cylinder": GeoType.CYLINDER,
                "ellipsoid": GeoType.ELLIPSOID,
            }
            geo_type = type_map.get(site_type, GeoType.SPHERE)

            # Sites are typically hidden by default
            visible = False

            # MuJoCo ignores the third size component of a cylinder site, whereas
            # Newton interprets a cylinder's scale[2] as its barrel radius.
            if geo_type == GeoType.CYLINDER:
                site_size[2] = 0.0

            # Add site using builder.add_site()
            site_label = f"{label_prefix}/{site_name}" if label_prefix else site_name
            s = builder.add_site(
                body=link,
                xform=site_xform,
                type=geo_type,
                scale=site_size,
                label=site_label,
                visible=visible,
            )
            site_shapes.append(s)
            site_name_to_idx[sanitize_name(site_name)] = s
            if raw_site_name:
                raw_site_name_to_idx[raw_site_name] = s

        return site_shapes

    tracking_camera_names: list[str] = []
    builder_custom_attr_camera: list[ModelBuilder.CustomAttribute] = builder.get_custom_attributes_by_frequency(
        [Model.AttributeFrequency.CAMERA]
    )

    def _parse_cameras_impl(defaults, body_name, link, cameras, incoming_xform=None, label_prefix=""):
        """Parse camera elements from MJCF into model cameras.

        Camera frames follow MuJoCo's convention (look along local -Z, +Y up), which matches
        :meth:`ModelBuilder.add_camera`, so the frame is used as authored.
        """
        for camera_count, camera in enumerate(cameras):
            camera_class = camera.attrib.get("class")
            if camera_class is not None and is_ignored_class(camera_class):
                continue
            camera_attrib = resolve_element_attrib(camera, "camera", defaults)
            camera_name = camera_attrib.get("name", f"{body_name}_camera_{camera_count}")
            if any(re.match(pattern, camera_name) for pattern in ignore_names):
                continue

            if camera_attrib.get("projection", "perspective") == "orthographic":
                logger.warning("MJCF camera '%s' is orthographic, which is not supported; skipping.", camera_name)
                continue
            if camera_attrib.get("mode", "fixed") != "fixed":
                tracking_camera_names.append(camera_name)

            camera_pos = parse_vec(camera_attrib, "pos", (0.0, 0.0, 0.0)) * scale
            camera_xform = wp.transform(camera_pos, parse_orientation(camera_attrib))
            if incoming_xform is not None:
                camera_xform = incoming_xform * camera_xform

            # MuJoCo's resolution defaults to 1 1.
            resolution = (1, 1)
            resolution_authored = False
            if "resolution" in camera_attrib:
                res = np.array(camera_attrib["resolution"].split(), dtype=float)
                if len(res) >= 2 and res[0] > 0 and res[1] > 0:
                    resolution = (int(res[0]), int(res[1]))
                    resolution_authored = True

            # MuJoCo switches to intrinsic parameters when a sensor size is authored; fovy is
            # then ignored. Pixel-valued intrinsics convert through the sensor pixel pitch.
            intrinsics: dict[str, Any] = {}
            sensorsize = np.array(camera_attrib.get("sensorsize", "0 0").split(), dtype=float)
            if len(sensorsize) >= 2 and sensorsize[0] > 0.0 and sensorsize[1] > 0.0:
                pitch = sensorsize[:2] / np.array(resolution, dtype=float)
                # An attribute that is empty and has no inherited value reads as zero.
                pairs = {}
                for attr in ("focal", "focalpixel", "principal", "principalpixel"):
                    values = np.array(camera_attrib.get(attr, "").split(), dtype=float)[:2]
                    pairs[attr] = np.pad(values, (0, 2 - len(values)))
                # MuJoCo takes each pixel-valued component that is nonzero over its length-valued twin.
                focal, focal_pixel = pairs["focal"], pairs["focalpixel"]
                focal = np.where(focal_pixel != 0.0, focal_pixel * pitch, focal)
                if focal[0] <= 0.0 or focal[1] <= 0.0:
                    fovy = float(camera_attrib.get("fovy", 45.0))
                    fy = 0.5 * sensorsize[1] / np.tan(0.5 * np.radians(fovy))
                    focal = np.array([fy, fy])
                principal, principal_pixel = pairs["principal"], pairs["principalpixel"]
                principal = np.where(principal_pixel != 0.0, principal_pixel * pitch, principal)
                # add_camera takes one focal length; fold an anisotropic fx into the horizontal
                # aperture and offset so their ratios to the focal length are preserved.
                x_to_y = focal[1] / focal[0]
                intrinsics = {
                    "focal_length": float(focal[1]) * scale,
                    "horizontal_aperture": float(sensorsize[0] * x_to_y) * scale,
                    "vertical_aperture": float(sensorsize[1]) * scale,
                    "horizontal_aperture_offset": float(principal[0] * x_to_y) * scale,
                    # MuJoCo's principal point moves down the image as y grows; Newton's offset moves up.
                    "vertical_aperture_offset": -float(principal[1]) * scale,
                }
                # The aperture spans the resolution exactly, which fixes the pixel shape. MuJoCo's
                # renderer ignores the 1 1 default and fits the frustum to the viewport, so without an
                # authored resolution take square sensor pixels; renders at the sensor's aspect ratio
                # then reproduce the authored frustum.
                pixel_grid = resolution if resolution_authored else sensorsize[:2]
                intrinsics["pixel_aspect_ratio"] = float(
                    (intrinsics["horizontal_aperture"] * pixel_grid[1])
                    / (intrinsics["vertical_aperture"] * pixel_grid[0])
                )
            else:
                # fovy is in degrees regardless of the compiler angle setting.
                intrinsics = {"fov": float(np.radians(float(camera_attrib.get("fovy", 45.0))))}

            camera_label = f"{label_prefix}/{camera_name}" if label_prefix else camera_name
            camera_custom_attrs = (
                parse_custom_attributes(camera_attrib, builder_custom_attr_camera, parsing_mode="mjcf")
                if builder_custom_attr_camera
                else None
            )
            builder.add_camera(
                link,
                xform=camera_xform,
                label=camera_label,
                custom_attributes=camera_custom_attrs,
                **intrinsics,
            )

    def get_frame_xform(frame_element, incoming_xform: wp.transform) -> wp.transform:
        """Compute composed transform for a frame element."""
        frame_pos = parse_vec(frame_element.attrib, "pos", (0.0, 0.0, 0.0)) * scale
        frame_rot = parse_orientation(frame_element.attrib)
        return incoming_xform * wp.transform(frame_pos, frame_rot)

    def _process_body_geoms(
        geoms,
        defaults: dict,
        body_name: str,
        link: int,
        incoming_xform: wp.transform | None = None,
        label_prefix: str = "",
        infer_inertia_from_geoms: bool = False,
    ) -> list:
        """Process geoms for a body, partitioning into visuals and colliders.

        This helper applies the same filtering/partitioning logic for geoms whether
        they appear directly in a <body> or inside a <frame> within a body.

        Args:
            geoms: Iterable of geom XML elements to process.
            defaults: The current defaults dictionary.
            body_name: Name of the parent body (for naming).
            link: The body index.
            incoming_xform: Optional transform to apply to geoms.
            label_prefix: Hierarchical label prefix for shape labels.
            infer_inertia_from_geoms: Whether selected geoms contribute body inertia.

        Returns:
            List of visual shape indices (if parse_visuals is True).
        """
        visuals = []
        colliders = []
        required_colliders = []

        for geo_count, geom in enumerate(geoms):
            geom_class = geom.attrib.get("class")
            if geom_class is not None and is_ignored_class(geom_class):
                continue
            geom_attrib = resolve_element_attrib(geom, "geom", defaults)

            geom_name = geom_attrib.get("name", f"{body_name}_geom_{geo_count}")

            contype = geom_attrib.get("contype", 1)
            conaffinity = geom_attrib.get("conaffinity", 1)
            collides_with_anything = not (int(contype) == 0 and int(conaffinity) == 0)

            # Explicit pairs override contact masks, so their geoms must survive visual filtering.
            geom_label = f"{label_prefix}/{geom_name}" if label_prefix else geom_name
            is_explicit_pair_geom = any(
                geom_label == name or geom_label.endswith(f"/{name}") for name in explicit_pair_geom_names
            )
            if is_explicit_pair_geom:
                required_colliders.append(geom)
            elif geom_class is not None:
                neither_visual_nor_collider = True
                for pattern in visual_classes:
                    if re.match(pattern, geom_class):
                        visuals.append(geom)
                        neither_visual_nor_collider = False
                        break
                for pattern in collider_classes:
                    if re.match(pattern, geom_class):
                        colliders.append(geom)
                        neither_visual_nor_collider = False
                        break
                if neither_visual_nor_collider:
                    if no_class_as_colliders and collides_with_anything:
                        colliders.append(geom)
                    else:
                        visuals.append(geom)
            else:
                no_class_class = "collision" if no_class_as_colliders else "visual"
                if verbose:
                    logger.info(
                        "MJCF parsing shape %s issue: no class defined for geom, assuming %s", geom_name, no_class_class
                    )
                if no_class_as_colliders and collides_with_anything:
                    colliders.append(geom)
                else:
                    visuals.append(geom)

        visual_shape_indices = []

        unloaded_geoms = []
        if parse_visuals_as_colliders:
            loaded_geom_ids = {id(geom) for geom in visuals}
            unloaded_geoms = [geom for geom in colliders if id(geom) not in loaded_geom_ids]
            colliders = visuals
        elif parse_visuals:
            s = parse_shapes(
                defaults,
                body_name,
                link,
                geoms=visuals,
                density=default_shape_density,
                just_visual=True,
                visible=not hide_visuals,
                incoming_xform=incoming_xform,
                label_prefix=label_prefix,
                contribute_inertia=infer_inertia_from_geoms,
            )
            visual_shape_indices.extend(s)
        else:
            loaded_geom_ids = {id(geom) for geom in colliders}
            unloaded_geoms = [geom for geom in visuals if id(geom) not in loaded_geom_ids]

        if infer_inertia_from_geoms:
            accumulate_inertia_from_unloaded_geoms(
                defaults,
                body_name,
                link,
                unloaded_geoms,
                incoming_xform=incoming_xform,
                label_prefix=label_prefix,
            )

        colliders.extend(required_colliders)

        show_colliders = should_show_collider(
            force_show_colliders,
            model_has_visual_shapes=True,
            parse_visuals_as_colliders=parse_visuals_as_colliders,
        )

        collider_shape_indices = parse_shapes(
            defaults,
            body_name,
            link,
            geoms=colliders,
            density=default_shape_density,
            visible=show_colliders,
            incoming_xform=incoming_xform,
            label_prefix=label_prefix,
            contribute_inertia=infer_inertia_from_geoms,
        )
        collider_shapes.extend(collider_shape_indices)

        return visual_shape_indices

    def process_frames(
        frames,
        parent_body: int,
        defaults: dict,
        childclass: str | None,
        world_xform: wp.transform,
        body_relative_xform: wp.transform | None = None,
        label_prefix: str = "",
        track_root_boundaries: bool = False,
        infer_inertia_from_geoms: bool = False,
    ):
        """Process frame elements, composing transforms with children.

        Frames are pure coordinate transformations that can wrap bodies, geoms, sites, and nested frames.

        Args:
            frames: Iterable of frame XML elements to process.
            parent_body: The parent body index (-1 for world).
            defaults: The current defaults dictionary.
            childclass: The current childclass for body inheritance.
            world_xform: World transform for positioning child bodies.
            body_relative_xform: Body-relative transform for geoms/sites. If None, uses world_xform
                (appropriate for static geoms at worldbody level).
            label_prefix: Hierarchical label prefix for child entity labels.
            track_root_boundaries: If True, record root body boundaries for articulation splitting.
            infer_inertia_from_geoms: Whether frame geoms contribute to the parent body's inertia.
        """
        # Stack entries: (frame, world_xform, body_relative_xform, frame_defaults, frame_childclass)
        # For worldbody frames, body_relative equals world (static geoms use world coords)
        if body_relative_xform is None:
            frame_stack = [(f, world_xform, world_xform, defaults, childclass) for f in frames]
        else:
            frame_stack = [(f, world_xform, body_relative_xform, defaults, childclass) for f in frames]

        while frame_stack:
            frame, frame_world, frame_body_rel, frame_defaults, frame_childclass = frame_stack.pop()
            frame_local = get_frame_xform(frame, wp.transform_identity())
            composed_world = frame_world * frame_local
            composed_body_rel = frame_body_rel * frame_local

            # Resolve childclass for this frame's children
            _childclass = frame.get("childclass") or frame_childclass

            # Compute merged defaults for this frame's children
            _defaults = resolve_class_defaults(_childclass, frame_defaults)

            # Process child bodies (need world transform)
            for child_body in frame.findall("body"):
                if track_root_boundaries:
                    cb_name = sanitize_name(child_body.attrib.get("name", f"body_{builder.body_count}"))
                    root_body_boundaries.append((len(joint_indices), cb_name))
                parse_body(
                    child_body,
                    parent_body,
                    _defaults,
                    childclass=_childclass,
                    incoming_xform=composed_world,
                    parent_label_path=label_prefix,
                    # Inside a body, frame_body_rel is relative to it; at worldbody level it is a world pose.
                    incoming_relative_xform=None if body_relative_xform is None else composed_body_rel,
                )

            # Process child geoms (need body-relative transform)
            # Use the same visual/collider partitioning logic as parse_body
            child_geoms = frame.findall("geom")
            if child_geoms:
                body_name = "world" if parent_body == -1 else builder.body_label[parent_body]
                frame_visual_shapes = _process_body_geoms(
                    child_geoms,
                    _defaults,
                    body_name,
                    parent_body,
                    incoming_xform=composed_body_rel,
                    label_prefix=label_prefix,
                    infer_inertia_from_geoms=infer_inertia_from_geoms,
                )
                visual_shapes.extend(frame_visual_shapes)

            # Process child sites (need body-relative transform)
            if parse_sites:
                child_sites = frame.findall("site")
                if child_sites:
                    body_name = "world" if parent_body == -1 else builder.body_label[parent_body]
                    _parse_sites_impl(
                        _defaults,
                        body_name,
                        parent_body,
                        child_sites,
                        incoming_xform=composed_body_rel,
                        label_prefix=label_prefix,
                    )

            # Process child cameras (need body-relative transform)
            if parse_cameras:
                child_cameras = frame.findall("camera")
                if child_cameras:
                    body_name = "world" if parent_body == -1 else builder.body_label[parent_body]
                    camera_xform = composed_body_rel
                    if body_relative_xform is None and parent_body != -1:
                        # Worldbody frames compose world transforms; mount cameras relative to parent_body.
                        camera_xform = wp.transform_inverse(builder.body_q[parent_body]) * composed_world
                    _parse_cameras_impl(
                        _defaults,
                        body_name,
                        parent_body,
                        child_cameras,
                        incoming_xform=camera_xform,
                        label_prefix=label_prefix,
                    )

            # Add nested frames to stack with current defaults and childclass (in reverse to maintain order)
            frame_stack.extend(
                (f, composed_world, composed_body_rel, _defaults, _childclass) for f in reversed(frame.findall("frame"))
            )

    def gather_frame_children(body, tags: tuple[str, ...], defaults: dict, childclass: str | None):
        """Collect ``tags`` elements written directly in ``body`` or inside nested ``<frame>`` elements.

        MuJoCo folds a ``<frame>`` into its children at compile time, so a ``<joint>``, ``<freejoint>`` or
        ``<inertial>`` inside a frame belongs to the enclosing body.

        Returns:
            A list of ``(element, frame_xform, element_defaults)`` tuples in document order. ``frame_xform`` is the
            unscaled transform of the enclosing frames relative to the body (``None`` for direct children).
        """
        found = []

        # Iterative depth-first walk in document order (no recursion, so deeply nested frames are fine).
        stack = [(iter(body), None, defaults, childclass)]
        while stack:
            children, node_xform, node_defaults, node_class = stack[-1]
            child = next(children, None)
            if child is None:
                stack.pop()
                continue
            if child.tag in tags:
                found.append((child, node_xform, node_defaults))
            elif child.tag == "frame":
                frame_class = child.get("childclass") or node_class
                frame_defaults = resolve_class_defaults(frame_class, node_defaults)
                local = wp.transform(parse_vec(child.attrib, "pos", (0.0, 0.0, 0.0)), parse_orientation(child.attrib))
                stack.append(
                    (iter(child), local if node_xform is None else node_xform * local, frame_defaults, frame_class)
                )
        return found

    def authored_geom_names(elements) -> set[str]:
        """Names of the geoms in elements and their nested frames, which all share one label prefix."""
        names = set()
        # A stack, not recursion, so deeply nested frames cannot hit the recursion limit.
        stack = list(elements)
        while stack:
            element = stack.pop()
            names.update(geom.attrib["name"] for geom in element.findall("geom") if "name" in geom.attrib)
            stack.extend(element.findall("frame"))
        return names

    def parse_body(
        body,
        parent,
        incoming_defaults: dict,
        childclass: str | None = None,
        incoming_xform: Transform | None = None,
        parent_label_path: str = "",
        incoming_relative_xform: Transform | None = None,
    ):
        """Parse a body element from MJCF.

        Args:
            body: The XML body element.
            parent: Parent body index. For root bodies in the MJCF, this will be the parent_body
                parameter from parse_mjcf (-1 for world, or a body index for hierarchical composition).
                For nested bodies within the MJCF tree, this is the parent body index in the tree.
            incoming_defaults: Default attributes dictionary.
            childclass: Child class name for inheritance.
            incoming_xform: Accumulated transform from parent (may include frame offsets).
            parent_label_path: The hierarchical label path of the parent body (XPath-style).
            incoming_relative_xform: ``incoming_xform`` relative to the parent body, if known. The joint
                frame is then composed from local transforms instead of differencing world poses, which
                would lose single precision deep in a kinematic chain.

        Note:
            Root bodies (direct children of <worldbody>) are automatically detected by checking if
            parent matches the parent_body parameter from parse_mjcf. Only root bodies respect the
            floating/base_joint parameters; nested bodies use their defined joints from the MJCF.
        """
        nonlocal approximated_spring_rest
        # Infer if this is a root body by checking if parent matches the outer parent_body parameter
        # Root bodies are direct children of <worldbody>, where parent == parent_body (closure variable)
        is_mjcf_root = parent == parent_body
        body_class = body.get("childclass")
        if body_class is None:
            body_class = childclass
            defaults = incoming_defaults
        else:
            if is_ignored_class(body_class):
                return
            defaults = resolve_class_defaults(body_class, incoming_defaults)
        body_attrib = body.attrib
        body_name = body_attrib.get("name", f"body_{builder.body_count}")
        body_name = sanitize_name(body_name)
        body_frame_children = gather_frame_children(
            body, ("joint", "freejoint", "inertial"), defaults, body.get("childclass") or childclass
        )
        has_inertial_definition = any(e.tag == "inertial" for e, _, _ in body_frame_children)
        has_joint_definition = any(e.tag in ("joint", "freejoint") for e, _, _ in body_frame_children)
        mocap_raw = body_attrib.get("mocap", "false").strip().lower()
        if mocap_raw not in ("true", "false", "1", "0"):
            raise ValueError(f"MJCF body '{body_name}' mocap must be 'true' or 'false'; got {mocap_raw!r}.")
        is_mocap_body = mocap_raw in ("true", "1")
        if is_mocap_body:
            if not is_mjcf_root:
                raise ValueError(f"MJCF body '{body_name}' with mocap=\"true\" must be a child of <worldbody>.")
            if has_joint_definition:
                raise ValueError(f"MJCF body '{body_name}' with mocap=\"true\" cannot declare joints.")
        if (
            inertia_from_geom == "false"
            and not ignore_inertial_definitions
            and has_joint_definition
            and not has_inertial_definition
        ):
            raise ValueError(
                f"MJCF body '{body_name}' requires an <inertial> element when compiler inertiafromgeom=\"false\"."
            )
        infer_body_inertia_from_geoms = ignore_inertial_definitions or inertia_from_geom == "true"
        if inertia_from_geom == "auto" and not has_inertial_definition:
            infer_body_inertia_from_geoms = True
        # Build XPath-style hierarchical label path for this body
        body_label_path = f"{parent_label_path}/{body_name}" if parent_label_path else body_name
        used_geom_names.setdefault(body_label_path, set()).update(authored_geom_names([body]))
        body_pos = parse_vec(body_attrib, "pos", (0.0, 0.0, 0.0))
        body_ori = parse_orientation(body_attrib)

        # Create local transform from parsed position and orientation
        local_xform = wp.transform(body_pos * scale, body_ori)

        parent_xform = incoming_xform if incoming_xform is not None else xform
        if override_root_xform and is_mjcf_root:
            world_xform = parent_xform
        else:
            world_xform = parent_xform * local_xform

        # For joint positioning, compute body position relative to the actual parent body
        if parent >= 0:
            if incoming_relative_xform is not None:
                relative_xform = incoming_relative_xform * local_xform
            else:
                # Look up parent body's world transform and compute relative position
                parent_body_xform = builder.body_q[parent]
                relative_xform = wp.transform_inverse(parent_body_xform) * world_xform
            body_pos_for_joints = relative_xform.p
            body_ori_for_joints = relative_xform.q
        else:
            # World parent: use the composed world_xform (includes frame/import root transforms)
            body_pos_for_joints = world_xform.p
            body_ori_for_joints = world_xform.q

        joint_armature = []
        joint_name = []
        raw_joint_names = []
        joint_pos = []
        joint_custom_attributes: dict[str, Any] = {}
        dof_custom_attributes: dict[str, dict[int, Any]] = {}

        linear_axes = []
        angular_axes = []
        # Hinge names, positions, and unit axes in MJCF order, to decide whether one Newton joint can represent them.
        hinge_names = []
        hinge_positions = []
        hinge_axes = []
        # (slide name, hinge name) of the first slide that is not parallel to a hinge listed before it.
        rotated_slide: tuple[str, str] | None = None
        joint_type = None
        # Builder DOF array -> the six values for an MJCF free joint.
        free_dof_values: dict[str, list[float]] = {}

        freejoint_entry = next(((e, x, d) for e, x, d in body_frame_children if e.tag == "freejoint"), None)
        if freejoint_entry is not None:
            freejoint = freejoint_entry[0]
            # <freejoint> is a <joint type="free"> that takes no default classes.
            authored_freejoint_name = freejoint.attrib.get("name")
            freejoint_name = authored_freejoint_name or f"{body_name}_freejoint"
            joint_attribs = [({**freejoint.attrib, "type": "free", "name": freejoint_name}, authored_freejoint_name)]
        else:
            joint_attribs = []
            for joint, frame_xform, joint_defaults in body_frame_children:
                if joint.tag != "joint":
                    continue
                attrib = resolve_element_attrib(joint, "joint", joint_defaults)
                if frame_xform is not None:
                    # Express the joint in the body frame by applying the enclosing <frame> transforms.
                    attrib = dict(attrib)
                    pos = wp.transform_point(frame_xform, wp.vec3(*parse_vec(attrib, "pos", (0.0, 0.0, 0.0))))
                    axis = wp.quat_rotate(frame_xform.q, wp.vec3(*parse_vec(attrib, "axis", (0.0, 0.0, 1.0))))
                    attrib["pos"] = f"{pos[0]!r} {pos[1]!r} {pos[2]!r}"
                    attrib["axis"] = f"{axis[0]!r} {axis[1]!r} {axis[2]!r}"
                joint_attribs.append((attrib, joint.attrib.get("name")))

        # Multiple MJCF joints in a body are combined into one Newton joint whose DOFs
        # are ordered linear-first, independent of MJCF declaration order. Per-DOF
        # custom attributes are therefore collected per motion type (parallel to
        # linear_axes/angular_axes) and only assigned DOF indices after the loop.
        linear_dof_attrs: list[dict[str, Any]] = []
        angular_dof_attrs: list[dict[str, Any]] = []
        # (sanitized MJCF joint name, authored MJCF joint name, is_linear, index into linear/angular_dof_attrs, inert range)
        mjcf_joint_dof_slots: list[tuple[str, str | None, bool, int, tuple[float, float] | None]] = []
        # frictionloss for a native <joint type="ball"/>; captured in the ball branch
        # and read by the add_joint_ball call. Default 0.0 matches MJCF.
        ball_friction = 0.0
        ball_damping = default_joint_damping
        ball_stiffness = builder.default_joint_cfg.stiffness

        def authored_free_dof_values(dof_attribs: Sequence[dict[str, str]]) -> dict[str, list[float]]:
            # Free joints don't take the builder's joint defaults, so unauthored values stay 0.
            return {
                "joint_armature": [parse_float(attrib, "armature", 0.0) * armature_scale for attrib in dof_attribs],
                "joint_damping": [parse_float(attrib, "damping", 0.0) for attrib in dof_attribs],
                "joint_friction": [parse_float(attrib, "frictionloss", 0.0) for attrib in dof_attribs],
                "joint_stiffness": [parse_float(attrib, "stiffness", 0.0) for attrib in dof_attribs],
            }

        # Newton has no joint that combines a ball joint with others, except for a free joint.
        combines_ball_joint = len(joint_attribs) > 1 and any(
            attrib.get("type") == "ball" for attrib, _ in joint_attribs
        )
        # A base joint that replaces the root's joints is placed at the first of them, which the loop below collects.
        has_replaced_joints = base_joint is not None or (floating is not None and not floating)
        is_free_base = (
            combines_ball_joint
            and parent == -1
            and not has_replaced_joints
            and is_slides_and_ball_base([attrib for attrib, _ in joint_attribs])
        )
        if is_free_base:
            joint_type = JointType.FREE
            unsupported_names = []
            for i, (joint_attrib, authored_joint_name) in enumerate(joint_attribs):
                raw_joint_name = authored_joint_name or f"{body_name}_joint_{i}"
                if authored_joint_name:
                    raw_joint_names.append(authored_joint_name)
                    free_base_joint_names.add(authored_joint_name)
                joint_name.append(sanitize_name(raw_joint_name))
                if (
                    is_limited(joint_attrib, "limited", "range")
                    or parse_float(joint_attrib, "stiffness", 0.0) != 0.0
                    or any(parse_vec(joint_attrib, "springdamper", (0.0, 0.0)))
                ):
                    unsupported_names.append(raw_joint_name)
                dof_attr = parse_custom_attributes(
                    joint_attrib,
                    builder_custom_attr_dof,
                    parsing_mode="mjcf",
                    context={"use_degrees": use_degrees, "joint_type": joint_attrib["type"]},
                )
                for key in _LIMIT_AND_SPRING_DOF_ATTRIBUTES:
                    dof_attr.pop(key, None)
                is_ball = joint_attrib["type"] == "ball"
                dof_label = f"{body_label_path}/{raw_joint_name}" if body_label_path else raw_joint_name
                for suffix in (":rotX", ":rotY", ":rotZ") if is_ball else ("",):
                    label_attr = {joint_dof_label_key: f"{dof_label}{suffix}"} if has_joint_dof_label else {}
                    (angular_dof_attrs if is_ball else linear_dof_attrs).append(dof_attr | label_attr)
            dof_attribs = [attrib for attrib, _ in joint_attribs]
            free_dof_values = authored_free_dof_values(dof_attribs + dof_attribs[-1:] * 2)
            free_dof_values["joint_stiffness"] = [0.0] * 6
            if unsupported_names:
                logger.warning(
                    "MJCF body '%s': joints %s are imported as one free joint. Ignoring the limits and springs of %s.",
                    body_label_path,
                    joint_name,
                    unsupported_names,
                )
            is_rotated = np.linalg.norm(np.array(world_xform.q)[:3]) > _AXIS_PARALLEL_TOLERANCE
            # Equal armature or damping acts the same along any axes, but dry friction is limited per axis.
            depends_on_axes = any(free_dof_values["joint_friction"][:3]) or any(
                len(set(values[:3])) > 1 for values in free_dof_values.values()
            )
            if is_rotated and depends_on_axes:
                logger.warning(
                    "MJCF body '%s': slide joints %s are imported as part of a free joint, so their "
                    "armature, damping and frictionloss apply along the world axes instead of the body's axes.",
                    body_label_path,
                    joint_name[:3],
                )

        for i, (joint_attrib, authored_joint_name) in enumerate([] if is_free_base else joint_attribs):
            # default to hinge if not specified
            joint_type_str = joint_attrib.get("type", "hinge")

            raw_joint_name = authored_joint_name or joint_attrib.get("name") or f"{body_name}_joint_{i}"
            if authored_joint_name:
                raw_joint_names.append(authored_joint_name)
            joint_name.append(sanitize_name(raw_joint_name))
            joint_pos.append(parse_vec(joint_attrib, "pos", (0.0, 0.0, 0.0)) * scale)
            joint_range = parse_vec(joint_attrib, "range", (default_joint_limit_lower, default_joint_limit_upper))
            joint_armature.append(parse_float(joint_attrib, "armature", default_joint_armature) * armature_scale)

            if joint_type_str == "free":
                joint_type = JointType.FREE
                joint_custom_attributes = parse_custom_attributes(
                    joint_attrib, builder_custom_attr_joint, parsing_mode="mjcf"
                )
                free_dof_values = authored_free_dof_values([joint_attrib] * 6)
                dof_attr = parse_custom_attributes(
                    joint_attrib,
                    builder_custom_attr_dof,
                    parsing_mode="mjcf",
                    context={"use_degrees": use_degrees, "joint_type": joint_type_str},
                )
                dof_attr.pop("mujoco:dof_passive_stiffness", None)
                dof_attr.pop("mujoco:dof_springref", None)
                if has_joint_dof_label:
                    dof_label_prefix = f"{body_label_path}/{raw_joint_name}" if body_label_path else raw_joint_name
                    linear_dof_attrs.extend(
                        {**dof_attr, joint_dof_label_key: f"{dof_label_prefix}:{axis}"}
                        for axis in ("transX", "transY", "transZ")
                    )
                    angular_dof_attrs.extend(
                        {**dof_attr, joint_dof_label_key: f"{dof_label_prefix}:{axis}"}
                        for axis in ("rotX", "rotY", "rotZ")
                    )
                else:
                    linear_dof_attrs.extend(dof_attr for _ in range(3))
                    angular_dof_attrs.extend(dof_attr for _ in range(3))
                break
            if joint_type_str == "fixed":
                joint_type = JointType.FIXED
                break
            if joint_type_str == "ball":
                joint_type = JointType.BALL
                warn_invalid_joint_solreflimit(joint_attrib)
                dof_attr = parse_custom_attributes(
                    joint_attrib,
                    builder_custom_attr_dof,
                    parsing_mode="mjcf",
                    context={"use_degrees": use_degrees, "joint_type": joint_type_str},
                )
                dof_attr.pop("mujoco:dof_passive_stiffness", None)
                dof_attr.pop("mujoco:dof_springref", None)
                if has_solreflimit_mode:
                    # The raw vec2 cannot distinguish authored
                    # solreflimit="0 0" from the "not authored" sentinel.
                    # Track whether MJCF provided a raw value or merely
                    # inherited MuJoCo's implicit default.
                    dof_attr[solreflimit_mode_key] = imported_joint_solreflimit_mode(joint_attrib)
                if has_solreflimit_gain_baseline:
                    dof_attr[solreflimit_gain_baseline_key] = wp.vec2(default_joint_limit_ke, default_joint_limit_kd)
                # ball joint has 3 angular DOFs; replicate attribute values across all of them
                mjcf_joint_dof_slots.append((joint_name[-1], raw_joint_name, False, len(angular_dof_attrs), None))
                if has_joint_dof_label:
                    dof_label_prefix = f"{body_label_path}/{raw_joint_name}" if body_label_path else raw_joint_name
                    angular_dof_attrs.extend(
                        {**dof_attr, joint_dof_label_key: f"{dof_label_prefix}:{axis}"}
                        for axis in ("rotX", "rotY", "rotZ")
                    )
                else:
                    angular_dof_attrs.extend(dof_attr for _ in range(3))
                # Lift frictionloss and damping into the builder's per-DOF arrays
                # so they reach the MuJoCo spec on export.
                ball_friction = parse_float(joint_attrib, "frictionloss", 0.0)
                ball_damping = parse_float(joint_attrib, "damping", default_joint_damping)
                ball_stiffness = parse_float(joint_attrib, "stiffness", builder.default_joint_cfg.stiffness)
                break
            is_angular = joint_type_str == "hinge"
            is_linear = joint_type_str == "slide"
            if is_linear:
                mjcf_slide_joint_names.add(joint_name[-1])
            axis_vec = parse_vec(joint_attrib, "axis", (0.0, 0.0, 1.0))
            # Only convert deg->rad when an explicit range is given; the default
            # sentinel (+/-MAXVAL) represents "unlimited" and must not be scaled.
            has_range = "range" in joint_attrib
            limit_lower = np.deg2rad(joint_range[0]) if has_range and is_angular and use_degrees else joint_range[0]
            limit_upper = np.deg2rad(joint_range[1]) if has_range and is_angular and use_degrees else joint_range[1]
            if has_range and is_linear:
                limit_lower *= scale
                limit_upper *= scale
            # MJCF ranges use absolute qpos, while Newton joint coordinates use qpos - ref.
            # SolverMuJoCo adds ref back when it builds jnt_range.
            if has_range:
                joint_ref_value = parse_float(joint_attrib, "ref", 0.0)
                if is_angular and use_degrees:
                    joint_ref_value = np.deg2rad(joint_ref_value)
                elif is_linear:
                    joint_ref_value *= scale
                limit_lower -= joint_ref_value
                limit_upper -= joint_ref_value
            inert_range = None
            if has_range and not is_limited(joint_attrib, "limited", "range"):
                limit_lower, limit_upper = default_joint_limit_lower, default_joint_limit_upper
                # Native inheritrange still reads the inert range, without degree conversion.
                inert_range = (
                    joint_range[0] * scale if is_linear else joint_range[0],
                    joint_range[1] * scale if is_linear else joint_range[1],
                )

            # ``solreflimit`` is a native MuJoCo solver parameter, not a
            # force-space gain. Preserve it through the custom attribute and
            # keep Newton's generic joint-limit gains at their configured
            # defaults instead of assigning an inertia-independent conversion.
            limit_ke = default_joint_limit_ke
            limit_kd = default_joint_limit_kd
            warn_invalid_joint_solreflimit(joint_attrib)

            effort_limit = default_joint_effort_limit
            actuatorfrclimited = joint_attrib.get("actuatorfrclimited", "auto").lower()
            if actuatorfrclimited not in {"auto", "false", "true"}:
                raise ValueError(
                    f"Joint {joint_name[-1]!r} actuatorfrclimited must be 'auto', 'false', or 'true'; "
                    f"got {actuatorfrclimited!r}."
                )
            if "actuatorfrcrange" in joint_attrib or actuatorfrclimited == "true":
                # MuJoCo reads an empty attribute as unspecified.
                actuatorfrcrange = [float(value) for value in joint_attrib.get("actuatorfrcrange", "").split()]
                actuatorfrcrange = actuatorfrcrange or [0.0, 0.0]
                if len(actuatorfrcrange) != 2:
                    raise ValueError("Joint actuatorfrcrange must contain exactly two values.")
                lower, upper = actuatorfrcrange
                if (
                    actuatorfrclimited == "auto"
                    and compiler_attribs.get("autolimits", "true").lower() == "false"
                    and (lower != 0.0 or upper != 0.0)
                ):
                    raise ValueError(
                        f"Joint {joint_name[-1]!r} has actuatorfrcrange but requires explicit "
                        'actuatorfrclimited="true" or "false" when autolimits="false".'
                    )
                force_limited = actuatorfrclimited == "true" or (actuatorfrclimited == "auto" and lower < upper)
                if force_limited:
                    if lower >= upper:
                        raise ValueError("Joint actuatorfrcrange lower bound must be smaller than upper bound.")
                    effort_limit = max(abs(lower), abs(upper))

            rest_q = builder.default_joint_cfg.rest_q
            if "springref" in joint_attrib or "ref" in joint_attrib:
                rest_q = parse_float(joint_attrib, "springref", 0.0) - parse_float(joint_attrib, "ref", 0.0)
                if is_angular:
                    if use_degrees:
                        rest_q = np.deg2rad(rest_q)
                else:
                    rest_q *= scale

            ax = ModelBuilder.JointDofConfig(
                axis=axis_vec,
                limit_lower=limit_lower,
                limit_upper=limit_upper,
                limit_ke=limit_ke,
                limit_kd=limit_kd,
                target_ke=default_joint_target_ke,
                target_kd=default_joint_target_kd,
                damping=parse_float(joint_attrib, "damping", default_joint_damping),
                stiffness=parse_float(joint_attrib, "stiffness", builder.default_joint_cfg.stiffness),
                rest_q=rest_q,
                armature=joint_armature[-1],
                friction=parse_float(joint_attrib, "frictionloss", 0.0),
                effort_limit=effort_limit,
                actuator_mode=JointTargetMode.NONE,  # Will be set by parse_actuators
            )
            # Only store custom attribute values that were explicitly specified in the source.
            dof_attr = parse_custom_attributes(
                joint_attrib,
                builder_custom_attr_dof,
                parsing_mode="mjcf",
                context={"use_degrees": use_degrees, "joint_type": joint_type_str},
            )
            dof_attr.pop("mujoco:dof_passive_stiffness", None)
            dof_attr.pop("mujoco:dof_springref", None)
            if is_linear:
                for attr_name in ("mujoco:dof_ref", "mujoco:limit_margin"):
                    if attr_name in dof_attr:
                        dof_attr[attr_name] *= scale
            if has_solreflimit_mode:
                # The mode keeps native MJCF semantics separate from
                # Newton-authored force-space ``joint_limit_ke``/``kd``:
                # authored solreflimit is raw MuJoCo data, while an
                # unauthored limit starts from MuJoCo's implicit default
                # and only switches to Newton scaling after the generic
                # gains are edited.
                dof_attr[solreflimit_mode_key] = imported_joint_solreflimit_mode(joint_attrib)
            if has_solreflimit_gain_baseline:
                dof_attr[solreflimit_gain_baseline_key] = wp.vec2(limit_ke, limit_kd)
            if has_joint_dof_label:
                dof_attr[joint_dof_label_key] = (
                    f"{body_label_path}/{raw_joint_name}" if body_label_path else raw_joint_name
                )

            # Keep each DOF's attributes next to its axis so both share Newton's DOF order.
            if is_angular:
                hinge_names.append(joint_name[-1])
                hinge_positions.append(joint_pos[-1])
                hinge_axes.append(_unit_vector(axis_vec))
                mjcf_joint_dof_slots.append(
                    (joint_name[-1], authored_joint_name, False, len(angular_dof_attrs), inert_range)
                )
                angular_axes.append(ax)
                angular_dof_attrs.append(dof_attr)
            else:
                if rotated_slide is None:
                    slide_axis = _unit_vector(axis_vec)
                    for hinge_name, hinge_axis in zip(hinge_names, hinge_axes, strict=True):
                        if np.linalg.norm(np.cross(slide_axis, hinge_axis)) > _AXIS_PARALLEL_TOLERANCE:
                            rotated_slide = (joint_name[-1], hinge_name)
                            break
                mjcf_joint_dof_slots.append(
                    (joint_name[-1], authored_joint_name, True, len(linear_dof_attrs), inert_range)
                )
                linear_axes.append(ax)
                linear_dof_attrs.append(dof_attr)

        # Assign DOF indices in Newton's order: all linear DOFs, then all angular DOFs.
        for dof_index, dof_attr in enumerate(linear_dof_attrs + angular_dof_attrs):
            for key, value in dof_attr.items():
                dof_custom_attributes.setdefault(key, {})[dof_index] = value
        num_linear_dofs = len(linear_dof_attrs)
        mjcf_joint_dof_offsets = [
            (name, raw_name, slot if is_linear_slot else num_linear_dofs + slot, inert_range)
            for name, raw_name, is_linear_slot, slot, inert_range in mjcf_joint_dof_slots
        ]

        body_custom_attributes = parse_custom_attributes(body_attrib, builder_custom_attr_body, parsing_mode="mjcf")
        link = builder.add_link(
            xform=world_xform,  # Use the composed world transform
            label=body_label_path,
            is_kinematic=is_mocap_body,
            custom_attributes=body_custom_attributes,
        )
        body_name_to_idx[body_name] = link

        if joint_type is None:
            joint_type = JointType.D6
            if len(linear_axes) == 0:
                if len(angular_axes) == 0:
                    joint_type = JointType.FIXED
                elif len(angular_axes) == 1:
                    joint_type = JointType.REVOLUTE
                elif convert_3d_hinge_to_ball_joints and len(angular_axes) == 3:
                    joint_type = JointType.BALL
                    if any(axis.stiffness != 0.0 and axis.rest_q not in (None, 0.0) for axis in angular_axes):
                        approximated_spring_rest = True
                    for axis in angular_axes:
                        axis.rest_q = 0.0
            elif len(linear_axes) == 1 and len(angular_axes) == 0:
                joint_type = JointType.PRISMATIC

        def add_mjcf_free_joint(label: str) -> int:
            joint_idx = builder.add_joint_free(
                link, label=label, custom_attributes=joint_custom_attributes | dof_custom_attributes
            )
            qd_start = builder.joint_qd_start[joint_idx]
            for array_name, values in free_dof_values.items():
                getattr(builder, array_name)[qd_start : qd_start + 6] = values
            return joint_idx

        # Handle base joint overrides for root bodies or FREE joints with explicit parameters
        # Only apply base_joint logic when:
        # (1) This is an MJCF root body AND (base_joint or floating are explicitly set OR parent_body is set)
        # (2) This is a FREE joint AND it's an MJCF root being attached with parent_body
        #
        # NOTE: For root bodies in the MJCF, parent will equal the parent_body parameter from parse_mjcf.
        # For nested bodies in the MJCF tree, parent will be a different body index within the tree.
        # We check is_mjcf_root (parent == parent_body) to distinguish these cases.

        # has_override_params: True if user explicitly provided base_joint or floating parameters
        has_override_params = base_joint is not None or floating is not None

        # has_hierarchical_composition: True if we're doing hierarchical composition (parent_body != -1)
        has_hierarchical_composition = parent_body != -1

        # is_free_joint_with_override: True if this is a FREE joint at MJCF root with hierarchical composition
        # This handles the case where a MJCF with a <freejoint> is being attached to an existing body
        is_free_joint_with_override = joint_type == JointType.FREE and is_mjcf_root and has_hierarchical_composition

        if (not is_mocap_body or has_hierarchical_composition) and (
            (is_mjcf_root and (has_override_params or has_hierarchical_composition)) or is_free_joint_with_override
        ):
            # Extract joint position (used for transform calculation)
            joint_pos = joint_pos[0] if len(joint_pos) > 0 else wp.vec3(0.0, 0.0, 0.0)
            # Rotate joint_pos by body orientation before adding to body position
            rotated_joint_pos = wp.quat_rotate(body_ori_for_joints, joint_pos)
            _xform = wp.transform(body_pos_for_joints + rotated_joint_pos, body_ori_for_joints)

            # Add base joint based on parameters
            if base_joint is not None:
                if override_root_xform:
                    base_parent_xform = _xform
                    base_child_xform = wp.transform_identity()
                else:
                    # Split xform: position goes to parent, rotation to child (inverted)
                    # so the custom base joint's axis isn't rotated by xform.
                    base_parent_xform = wp.transform(_xform.p, wp.quat_identity())
                    base_child_xform = wp.transform((0.0, 0.0, 0.0), wp.quat_inverse(_xform.q))
                joint_indices.append(
                    builder._add_base_joint(
                        child=link,
                        base_joint=base_joint,
                        label=f"{body_label_path}/base_joint",
                        parent_xform=base_parent_xform,
                        child_xform=base_child_xform,
                        parent=parent,
                    )
                )
            elif floating is not None and floating and parent == -1:
                # floating=True only makes sense when connecting to world
                floating_label = f"{body_label_path}/floating_base"
                if joint_type == JointType.FREE:
                    # The MJCF root is already a free joint, so keep its parameters.
                    joint_idx = add_mjcf_free_joint(floating_label)
                    for jn in joint_name:
                        joint_name_to_idx[jn] = joint_idx
                else:
                    joint_idx = builder._add_base_joint(child=link, floating=True, label=floating_label, parent=parent)
                joint_indices.append(joint_idx)
            else:
                # Fixed joint to world or to parent_body
                # When parent_body is set, _xform is already relative to parent body (computed via effective_xform)
                joint_indices.append(
                    builder._add_base_joint(
                        child=link,
                        floating=False,
                        label=f"{body_label_path}/fixed_base",
                        parent_xform=_xform,
                        parent=parent,
                    )
                )

        else:
            if combines_ball_joint and not is_free_base:
                names = [name or f"{body_name}_joint_{i}" for i, (_, name) in enumerate(joint_attribs)]
                raise ValueError(
                    f"MJCF body '{body_label_path}' combines a ball joint with other joints ({', '.join(names)}), which "
                    "Newton cannot represent as one joint. The only supported combination is a free base: slide joints "
                    "along the X, Y and Z axes of a root body, in that order, followed by a ball joint at its origin."
                )
            # The body's MJCF joints become one Newton joint, which applies slides in the parent frame before hinges
            # about a single anchor. Warn about joints that this cannot represent. Hinges rotate about the anchor, so
            # it must lie on every hinge axis line; a slide's position does not affect its motion.
            if hinge_positions:
                # Hinge positions are scaled, so scale the tolerance with them.
                hinge_anchor = _common_hinge_anchor(hinge_positions, hinge_axes, _HINGE_ANCHOR_TOLERANCE * scale)
                if hinge_anchor is None:
                    hinge_anchor = wp.vec3(*hinge_positions[0])
                    logger.warning(
                        "MJCF body '%s': hinge joints %s cannot be merged about a common point: their axes are "
                        "nearly parallel or do not meet. The imported Newton joint rotates all of them about the "
                        "position of '%s', which changes the body's motion.",
                        body_label_path,
                        hinge_names,
                        hinge_names[0],
                    )
                joint_pos = hinge_anchor
            else:
                joint_pos = joint_pos[0] if len(joint_pos) > 0 else wp.vec3(0.0, 0.0, 0.0)
            if rotated_slide is not None:
                warn_deprecation(
                    f"MJCF body '{body_label_path}': slide joint '{rotated_slide[0]}' is listed after hinge joint "
                    f"'{rotated_slide[1]}' and is not parallel to its axis. The imported Newton joint applies the "
                    "slide before the hinge, which changes the body's motion. Importing such bodies is deprecated "
                    "and will raise an error in a future release."
                )
            if len(joint_name) == 0:
                joint_name = [f"{body_name}_joint"]
            joint_label_name = "_".join(joint_name)
            joint_label = f"{body_label_path}/{joint_label_name}"
            if joint_type == JointType.FREE:
                if parent != -1:
                    raise ValueError(
                        f"Free joints must have the world body as parent; "
                        f"joint '{joint_label}' on body '{body_label_path}' has parent body index {parent}."
                    )
                joint_idx = add_mjcf_free_joint(joint_label)
                joint_indices.append(joint_idx)
                # Map free joint names so actuators can target them
                for jn in joint_name:
                    joint_name_to_idx[jn] = joint_idx
                for raw_jn in raw_joint_names:
                    raw_joint_name_to_idx[raw_jn] = joint_idx
            elif joint_type == JointType.BALL and not angular_axes:
                # MJCF <joint type="ball"/>: native ball joint with a single DOF entry.
                # (The 3-hinge->ball conversion fills angular_axes and uses the generic path below.)
                if parent == -1:
                    parent_xform_for_joint = world_xform * wp.transform(joint_pos, wp.quat_identity())
                else:
                    rotated_joint_pos = wp.quat_rotate(body_ori_for_joints, joint_pos)
                    parent_xform_for_joint = wp.transform(body_pos_for_joints + rotated_joint_pos, body_ori_for_joints)
                joint_idx = builder.add_joint_ball(
                    parent=parent,
                    child=link,
                    parent_xform=parent_xform_for_joint,
                    child_xform=wp.transform(joint_pos, wp.quat_identity()),
                    armature=joint_armature[-1] if joint_armature else None,
                    friction=ball_friction,
                    damping=ball_damping,
                    stiffness=ball_stiffness,
                    collision_filter_parent=joint_filter_parent,
                    label=joint_label,
                    custom_attributes=joint_custom_attributes | dof_custom_attributes,
                )
                joint_indices.append(joint_idx)
                for jn in joint_name:
                    joint_name_to_idx[jn] = joint_idx
                for raw_jn in raw_joint_names:
                    raw_joint_name_to_idx[raw_jn] = joint_idx
            else:
                # When parent is world (-1), use world_xform to respect the xform argument
                if parent == -1:
                    parent_xform_for_joint = world_xform * wp.transform(joint_pos, wp.quat_identity())
                else:
                    # Rotate joint_pos by body orientation before adding to body position
                    rotated_joint_pos = wp.quat_rotate(body_ori_for_joints, joint_pos)
                    parent_xform_for_joint = wp.transform(body_pos_for_joints + rotated_joint_pos, body_ori_for_joints)

                joint_idx = builder.add_joint(
                    joint_type,
                    parent=parent,
                    child=link,
                    linear_axes=linear_axes,
                    angular_axes=angular_axes,
                    collision_filter_parent=None if joint_type == JointType.FIXED else joint_filter_parent,
                    label=joint_label,
                    parent_xform=parent_xform_for_joint,
                    child_xform=wp.transform(joint_pos, wp.quat_identity()),
                    custom_attributes=joint_custom_attributes | dof_custom_attributes,
                )
                joint_indices.append(joint_idx)

                # Populate per-MJCF-joint DOF mapping for actuator resolution
                # This allows actuators to target specific DOFs when multiple MJCF joints are combined
                if mjcf_joint_dof_offsets:
                    qd_start = builder.joint_qd_start[joint_idx]
                    for mjcf_name, raw_mjcf_name, dof_offset, inert_range in mjcf_joint_dof_offsets:
                        mjcf_joint_name_to_dof[mjcf_name] = qd_start + dof_offset
                        if raw_mjcf_name is not None:
                            raw_mjcf_joint_name_to_dof[raw_mjcf_name] = qd_start + dof_offset
                        if inert_range is not None:
                            disabled_joint_ranges[qd_start + dof_offset] = inert_range

                # Map raw MJCF joint names to Newton joint index for tendon/actuator resolution
                for jn in joint_name:
                    joint_name_to_idx[jn] = joint_idx
                for raw_jn in raw_joint_names:
                    raw_joint_name_to_idx[raw_jn] = joint_idx

        # -----------------
        # add shapes (using shared helper for visual/collider partitioning)

        geoms = body.findall("geom")
        body_visual_shapes = _process_body_geoms(
            geoms,
            defaults,
            body_name,
            link,
            label_prefix=body_label_path,
            infer_inertia_from_geoms=infer_body_inertia_from_geoms,
        )
        visual_shapes.extend(body_visual_shapes)

        # Parse sites (non-colliding reference points)
        if parse_sites:
            sites = body.findall("site")
            if sites:
                _parse_sites_impl(
                    defaults,
                    body_name,
                    link,
                    sites=sites,
                    label_prefix=body_label_path,
                )

        if parse_cameras:
            cameras = body.findall("camera")
            if cameras:
                _parse_cameras_impl(defaults, body_name, link, cameras, label_prefix=body_label_path)

        if not infer_body_inertia_from_geoms and not ignore_inertial_definitions and has_inertial_definition:
            # MuJoCo keeps the last <inertial> when the body and its frames hold several.
            inertial, inertial_frame_xform, inertial_defaults = next(
                entry for entry in reversed(body_frame_children) if entry[0].tag == "inertial"
            )
            if "inertial" in inertial_defaults:
                inertial_attrib = merge_attrib(inertial_defaults["inertial"], inertial.attrib)
            else:
                inertial_attrib = inertial.attrib
            # overwrite inertial parameters if defined
            inertial_pos = parse_vec(inertial_attrib, "pos", (0.0, 0.0, 0.0)) * scale
            inertial_rot = parse_orientation(inertial_attrib)

            inertial_frame = wp.transform(inertial_pos, inertial_rot)
            if inertial_frame_xform is not None:
                inertial_frame = wp.transform(inertial_frame_xform.p * scale, inertial_frame_xform.q) * inertial_frame
            com = inertial_frame.p
            if inertial_attrib.get("diaginertia") is not None:
                diaginertia = parse_vec(inertial_attrib, "diaginertia", (0.0, 0.0, 0.0))
                if len(diaginertia) != 3:
                    raise ValueError(
                        f"MJCF diaginertia for body '{body_label_path}' must contain 3 values; got {len(diaginertia)}."
                    )
                I_m = np.zeros((3, 3))
                I_m[0, 0] = diaginertia[0] * scale**2
                I_m[1, 1] = diaginertia[1] * scale**2
                I_m[2, 2] = diaginertia[2] * scale**2
            else:
                fullinertia = inertial_attrib.get("fullinertia", "0 0 0 0 0 0")
                fullinertia = np.array(fullinertia.split(), dtype=np.float32)
                if fullinertia.shape[0] != 6:
                    raise ValueError(
                        f"MJCF fullinertia for body '{body_label_path}' must contain 6 values; "
                        f"got {fullinertia.shape[0]}."
                    )
                I_m = np.zeros((3, 3))
                I_m[0, 0] = fullinertia[0] * scale**2
                I_m[1, 1] = fullinertia[1] * scale**2
                I_m[2, 2] = fullinertia[2] * scale**2
                I_m[0, 1] = fullinertia[3] * scale**2
                I_m[0, 2] = fullinertia[4] * scale**2
                I_m[1, 2] = fullinertia[5] * scale**2
                I_m[1, 0] = I_m[0, 1]
                I_m[2, 0] = I_m[0, 2]
                I_m[2, 1] = I_m[1, 2]

            rot = wp.quat_to_matrix(inertial_frame.q)
            rot_np = np.array(rot).reshape(3, 3)
            I_m = rot_np @ I_m @ rot_np.T
            I_m = wp.mat33(I_m)
            m = float(inertial_attrib.get("mass", "0"))
            builder.body_mass[link] = m
            builder.body_inv_mass[link] = 1.0 / m if m > 0.0 else 0.0
            builder.body_com[link] = com
            builder.body_inertia[link] = I_m
            if any(x for x in I_m):
                builder.body_inv_inertia[link] = wp.inverse(I_m)
            else:
                builder.body_inv_inertia[link] = I_m
            # Lock inertia so subsequent shapes (e.g. from child <frame> elements)
            # don't modify the explicitly specified mass/com/inertia.  This matches
            # MuJoCo's behavior where <inertial> completely overrides geom contributions.
            builder.body_lock_inertia[link] = True

        # -----------------
        # recurse

        for child in body.findall("body"):
            _childclass = body.get("childclass")
            if _childclass is None:
                _childclass = childclass
                _incoming_defaults = defaults
            else:
                _incoming_defaults = resolve_class_defaults(_childclass, defaults)
            parse_body(
                child,
                link,
                _incoming_defaults,
                childclass=_childclass,
                incoming_xform=world_xform,
                parent_label_path=body_label_path,
                incoming_relative_xform=wp.transform_identity(),
            )

        # Process frame elements within this body
        # Use body's childclass if declared, otherwise inherit from parent
        frame_childclass = body.get("childclass") or childclass
        frame_defaults = resolve_class_defaults(frame_childclass, defaults)
        process_frames(
            body.findall("frame"),
            parent_body=link,
            defaults=frame_defaults,
            childclass=frame_childclass,
            world_xform=world_xform,
            body_relative_xform=wp.transform_identity(),  # Geoms/sites need body-relative coords
            label_prefix=body_label_path,
            infer_inertia_from_geoms=infer_body_inertia_from_geoms,
        )

    def parse_common_attributes(attribs):
        return {
            "name": attribs.get("name"),
            "active": attribs.get("active", "true").lower() == "true",
        }

    def equality_label(common: dict[str, Any]) -> str | None:
        if articulation_label and common["name"]:
            return f"{articulation_label}/{common['name']}"
        return common["name"]

    def parse_weld_relpose(relpose: str) -> wp.transform:
        """Parse a weld ``relpose``, scaling its position and normalizing its quaternion like other MJCF quaternions."""
        values = relpose.split()
        pos = wp.vec3(*[float(x) * scale for x in values[:3]])
        if all(float(x) == 0.0 for x in values[3:7]):
            # All zeros is MuJoCo's "keep the relative pose at qpos0", which normalizing would turn into identity.
            return wp.transform(pos, wp.quat(0.0, 0.0, 0.0, 0.0))
        return wp.transform(pos, parse_orientation({"quat": " ".join(values[3:7])}))

    def parse_equality_constraints(equality):
        def get_site_body_and_anchor(site_name: str) -> tuple[int, wp.vec3] | None:
            """Look up a site by name and return its body index and position (anchor).

            Returns:
                Tuple of (body_idx, anchor_position) or None if site not found or not a site.
            """
            site_key = sanitize_name(site_name)
            if site_key not in site_name_to_idx:
                if verbose:
                    logger.warning("Site '%s' not found", site_name)
                return None
            site_idx = site_name_to_idx[site_key]
            if not (builder.shape_flags[site_idx] & ShapeFlags.SITE):
                if verbose:
                    logger.warning("Shape '%s' is not a site", site_name)
                return None
            body_idx = builder.shape_body[site_idx]
            site_xform = builder.shape_transform[site_idx]
            anchor = wp.vec3(site_xform[0], site_xform[1], site_xform[2])
            return (body_idx, anchor)

        def add_converted_loop_joint(
            eq_type: EqType,
            body1: int,
            body2: int,
            anchor: wp.vec3,
            relpose: wp.transform | None,
            torquescale: float,
            common: dict[str, Any],
            custom_attrs: dict[str, Any],
            world_xform: wp.transform | None = None,
        ) -> None:
            try:
                mjc_add_equality_loop_joint(
                    builder,
                    eq_type,
                    body1,
                    body2,
                    anchor,
                    relpose,
                    torquescale,
                    equality_label(common),
                    common["active"],
                    custom_attrs,
                    world_xform=world_xform,
                )
            except ValueError:
                if verbose:
                    logger.warning("Equality constraint '%s' has no valid body reference. Skipping.", common["name"])
                return

        for connect in equality.findall("connect"):
            attribs = resolve_element_attrib(connect, "equality")
            common = parse_common_attributes(attribs)
            custom_attrs = parse_custom_attributes(attribs, builder_custom_attr_eq, parsing_mode="mjcf")
            body1_name = sanitize_name(attribs.get("body1", "")) if attribs.get("body1") else None
            body2_name = sanitize_name(attribs.get("body2", "worldbody")) if attribs.get("body2") else None
            anchor = attribs.get("anchor")
            site1 = attribs.get("site1")
            site2 = attribs.get("site2")

            if body1_name and anchor:
                if verbose:
                    logger.info("Connect constraint: %s to %s at anchor %s", body1_name, body2_name, anchor)

                anchor_vec = wp.vec3(*[float(x) * scale for x in anchor.split()]) if anchor else None

                body1_idx = body_name_to_idx.get(body1_name, -1) if body1_name else -1
                body2_idx = body_name_to_idx.get(body2_name, -1) if body2_name else -1

                if convert_mjc_equality_constraints:
                    add_converted_loop_joint(
                        EqType.CONNECT,
                        body1_idx,
                        body2_idx,
                        anchor_vec,
                        None,
                        0.0,
                        common,
                        custom_attrs,
                    )
                else:
                    _add_equality_constraint(
                        builder,
                        constraint_type=EqType.CONNECT,
                        body1=body1_idx,
                        body2=body2_idx,
                        anchor=anchor_vec,
                        label=equality_label(common),
                        enabled=common["active"],
                        custom_attributes=custom_attrs,
                    )
            elif site1:
                if site2:
                    # Site-based connect: both site1 and site2 must be specified
                    site1_info = get_site_body_and_anchor(site1)
                    site2_info = get_site_body_and_anchor(site2)
                    if site1_info is None or site2_info is None:
                        if verbose:
                            logger.warning("Connect constraint '%s' failed.", common["name"])
                        continue
                    body1_idx, anchor_vec = site1_info
                    body2_idx, _ = site2_info
                    if verbose:
                        logger.info(
                            "Connect constraint (site-based): site '%s' on body %s to body %s",
                            site1,
                            body1_idx,
                            body2_idx,
                        )
                    if convert_mjc_equality_constraints:
                        add_converted_loop_joint(
                            EqType.CONNECT,
                            body1_idx,
                            body2_idx,
                            anchor_vec,
                            None,
                            0.0,
                            common,
                            custom_attrs,
                        )
                    else:
                        _add_equality_constraint(
                            builder,
                            constraint_type=EqType.CONNECT,
                            body1=body1_idx,
                            body2=body2_idx,
                            anchor=anchor_vec,
                            label=equality_label(common),
                            enabled=common["active"],
                            custom_attributes=custom_attrs,
                        )
                else:
                    if verbose:
                        logger.warning(
                            "Connect constraint '%s' has site1 but no site2. When using sites, both site1 "
                            "and site2 must be specified. Skipping.",
                            common["name"],
                        )

        for weld in equality.findall("weld"):
            attribs = resolve_element_attrib(weld, "equality")
            common = parse_common_attributes(attribs)
            custom_attrs = parse_custom_attributes(attribs, builder_custom_attr_eq, parsing_mode="mjcf")
            body1_name = sanitize_name(attribs.get("body1", "")) if attribs.get("body1") else None
            body2_name = sanitize_name(attribs.get("body2", "worldbody")) if attribs.get("body2") else None
            anchor = attribs.get("anchor", "0 0 0")
            relpose = attribs.get("relpose", "0 1 0 0 0 0 0")
            torquescale = parse_float(attribs, "torquescale", 1.0)
            site1 = attribs.get("site1")
            site2 = attribs.get("site2")

            if body1_name:
                if verbose:
                    logger.info("Weld constraint: %s to %s", body1_name, body2_name)

                anchor_vec = wp.vec3(*[float(x) * scale for x in anchor.split()])

                body1_idx = body_name_to_idx.get(body1_name, -1) if body1_name else -1
                body2_idx = body_name_to_idx.get(body2_name, -1) if body2_name else -1

                relpose_transform = parse_weld_relpose(relpose)

                if convert_mjc_equality_constraints:
                    # A world-side anchor or relpose is in MJCF world coordinates, which the import xform places.
                    add_converted_loop_joint(
                        EqType.WELD,
                        body1_idx,
                        body2_idx,
                        anchor_vec,
                        relpose_transform,
                        torquescale,
                        common,
                        custom_attrs,
                        world_xform=xform,
                    )
                else:
                    _add_equality_constraint(
                        builder,
                        constraint_type=EqType.WELD,
                        body1=body1_idx,
                        body2=body2_idx,
                        anchor=anchor_vec,
                        relpose=relpose_transform,
                        torquescale=torquescale,
                        label=equality_label(common),
                        enabled=common["active"],
                        custom_attributes=custom_attrs,
                    )
            elif site1:
                if site2:
                    # Site-based weld: both site1 and site2 must be specified
                    site1_info = get_site_body_and_anchor(site1)
                    site2_info = get_site_body_and_anchor(site2)
                    if site1_info is None or site2_info is None:
                        if verbose:
                            logger.warning("Weld constraint '%s' failed.", common["name"])
                        continue
                    body1_idx, _ = site1_info
                    body2_idx, anchor_vec = site2_info
                    relpose_transform = parse_weld_relpose(relpose)
                    if verbose:
                        logger.info("Weld constraint (site-based): body %s to body %s", body1_idx, body2_idx)
                    if convert_mjc_equality_constraints:
                        # A world site's anchor is already in builder coordinates; a world-side relpose is not.
                        add_converted_loop_joint(
                            EqType.WELD,
                            body1_idx,
                            body2_idx,
                            anchor_vec,
                            relpose_transform,
                            torquescale,
                            common,
                            custom_attrs,
                            world_xform=xform if body1_idx < 0 else None,
                        )
                    else:
                        _add_equality_constraint(
                            builder,
                            constraint_type=EqType.WELD,
                            body1=body1_idx,
                            body2=body2_idx,
                            anchor=anchor_vec,
                            relpose=relpose_transform,
                            torquescale=torquescale,
                            label=equality_label(common),
                            enabled=common["active"],
                            custom_attributes=custom_attrs,
                        )
                else:
                    if verbose:
                        logger.warning(
                            "Weld constraint '%s' has site1 but no site2. When using sites, both site1 and "
                            "site2 must be specified. Skipping.",
                            common["name"],
                        )

        for joint in equality.findall("joint"):
            attribs = resolve_element_attrib(joint, "equality")
            common = parse_common_attributes(attribs)
            custom_attrs = parse_custom_attributes(attribs, builder_custom_attr_eq, parsing_mode="mjcf")
            joint1_name = attribs.get("joint1")
            joint2_name = attribs.get("joint2")
            polycoef = attribs.get("polycoef", "0 1 0 0 0")

            if joint1_name:
                if verbose:
                    logger.info(
                        "Joint constraint: %s coupled to %s with polycoef %s", joint1_name, joint2_name, polycoef
                    )

                merged_names = [n for n in (joint1_name, joint2_name) if n in free_base_joint_names]
                if merged_names:
                    logger.warning(
                        "Skipping joint equality '%s': %s imported as part of a free joint.",
                        common["name"] or "unnamed",
                        " and ".join(f"'{n}'" for n in merged_names) + (" are" if len(merged_names) > 1 else " is"),
                    )
                    continue

                endpoints = []
                for name in (joint1_name, joint2_name):
                    if not name:
                        # MuJoCo fixes joint1 to the polynomial's constant term when joint2 is omitted.
                        endpoints.append((-1, -1))
                        continue
                    key = sanitize_name(name)
                    if key not in joint_name_to_idx:
                        raise ValueError(f"Joint equality '{common['name']}' references unknown joint '{name}'.")
                    endpoints.append((joint_name_to_idx[key], mjcf_joint_name_to_dof.get(key, -1)))
                if joint2_name and endpoints[0] == endpoints[1]:
                    raise ValueError(f"Joint equality '{common['name']}' uses joint '{joint1_name}' as both endpoints.")
                (joint1_idx, joint1_dof), (joint2_idx, joint2_dof) = endpoints
                custom_attrs["mujoco:equality_constraint_joint1_dof"] = joint1_dof
                custom_attrs["mujoco:equality_constraint_joint2_dof"] = joint2_dof
                polycoef_values = mjc_parse_polycoef(polycoef)
                # Slide coordinates are imported in scaled lengths: q1 = sum(c_k q2^k)
                # becomes s1 q1 = sum(c_k s1 / s2^k (s2 q2)^k).
                s1 = scale if sanitize_name(joint1_name) in mjcf_slide_joint_names else 1.0
                s2 = scale if joint2_name and sanitize_name(joint2_name) in mjcf_slide_joint_names else 1.0
                polycoef_values = [c * s1 / s2**k for k, c in enumerate(polycoef_values)]
                _add_equality_constraint(
                    builder,
                    constraint_type=EqType.JOINT,
                    joint1=joint1_idx,
                    joint2=joint2_idx,
                    polycoef=polycoef_values,
                    label=equality_label(common),
                    enabled=common["active"],
                    custom_attributes=custom_attrs,
                )

        # Tendon equalities are parsed after tendons by parse_tendon_equality_constraints().
        # TODO: add support for equality constraint type "flex" once Newton supports it

    def parse_tendon_equality_constraints(equality):
        for tendon in equality.findall("tendon"):
            attribs = resolve_element_attrib(tendon, "equality")
            common = parse_common_attributes(attribs)
            tendon_indices = []
            for key in ("tendon1", "tendon2"):
                tendon_name = attribs.get(key)
                tendon_indices.append(tendon_name_to_idx.get(sanitize_name(tendon_name)) if tendon_name else -1)
            if None in tendon_indices or tendon_indices[0] < 0:
                if verbose:
                    logger.warning("Tendon equality '%s' references unknown tendons, skipping", common["name"])
                continue
            _add_equality_constraint(
                builder,
                constraint_type=EqType.TENDON,
                tendon1=tendon_indices[0],
                tendon2=tendon_indices[1],
                polycoef=mjc_parse_polycoef(attribs.get("polycoef", "0 1 0 0 0")),
                label=equality_label(common),
                enabled=common["active"],
                custom_attributes=parse_custom_attributes(attribs, builder_custom_attr_eq, parsing_mode="mjcf"),
            )

    # -----------------
    # start articulation

    visual_shapes = []
    collider_shapes = []
    start_shape_count = len(builder.shape_type)
    joint_indices = []  # Collect joint indices as we create them
    root_body_boundaries = []  # (start_idx, body_name) for each root body under <worldbody>
    approximated_spring_rest = False
    # Mapping from individual MJCF joint name to (qd_start, dof_count) for actuator resolution
    # This allows actuators to target specific DOFs when multiple MJCF joints are combined into one Newton joint
    # Maps individual MJCF joint names to their specific DOF index.
    # Used to resolve actuators targeting specific joints within combined Newton joints.
    mjcf_joint_name_to_dof: dict[str, int] = {}
    raw_mjcf_joint_name_to_dof: dict[str, int] = {}
    # Keyed by DOF so inheritrange reads the same joint that actuator DOF resolution picked.
    disabled_joint_ranges: dict[int, tuple[float, float]] = {}
    mjcf_slide_joint_names: set[str] = set()
    # Exact MJCF names of slide and ball joints that are imported together as one free joint
    free_base_joint_names: set[str] = set()
    # Maps tendon names to their index in the tendon custom attributes.
    # Used to resolve actuators targeting tendons.
    tendon_name_to_idx: dict[str, int] = {}
    # Maps raw MJCF body/site names to their builder indices.
    # Used to resolve equality constraints and actuators that reference entities by their short name.
    body_name_to_idx: dict[str, int] = {}
    site_name_to_idx: dict[str, int] = {}
    # Spatial tendons and contact pairs need exact authored names within this import, without label aliases.
    raw_site_name_to_idx: dict[str, int] = {}
    raw_geom_name_to_idx: dict[str, int] = {}
    # Per name stem, the lowest index that may still be unused (every index below it is taken).
    next_geom_index: dict[tuple[str, str, bool], int] = {}
    joint_name_to_idx: dict[str, int] = {}
    raw_joint_name_to_idx: dict[str, int] = {}

    # Extract articulation label early for hierarchical label construction
    articulation_label = root.attrib.get("model")

    # Build the root label path: "{model_name}/worldbody" or just "worldbody"
    root_label_path = f"{articulation_label}/worldbody" if articulation_label else "worldbody"
    # Geom names taken per label prefix. Authored ones are added before any name is generated, since a
    # generated "{body}_geom_{i}" must not repeat one that comes later; parse_body adds each body's.
    used_geom_names = {root_label_path: authored_geom_names(root.findall("worldbody"))}

    # These elements add bodies and joints that this importer does not expand, so say so instead of
    # returning a model that is silently missing them.
    skipped = Counter(
        elem.tag
        for world in root.findall("worldbody")
        for elem in world.iter()
        if elem.tag in ("attach", "replicate", "flexcomp")
    )
    if skipped:
        logger.warning(
            "MJCF import skipped unsupported elements %s; the bodies and joints they add are not imported.",
            ", ".join(f"<{tag}> ({count})" for tag, count in skipped.items()),
        )

    # Process all worldbody elements (MuJoCo allows multiple, e.g. from includes)
    for world in root.findall("worldbody"):
        world_defaults = resolve_class_defaults(world.get("class"), class_defaults["__all__"])

        # -----------------
        # add bodies

        # Use parent_body if specified for hierarchical composition, otherwise connect to world (-1)
        root_parent = parent_body

        # When parent_body is specified, xform is interpreted as relative to the parent body.
        # Compose it with the parent body's world transform to get the actual world transform.
        if parent_body != -1:
            effective_xform = builder.body_q[parent_body] * xform
        else:
            effective_xform = xform

        for body in world.findall("body"):
            body_name = sanitize_name(body.attrib.get("name", f"body_{builder.body_count}"))
            root_body_boundaries.append((len(joint_indices), body_name))
            parse_body(
                body,
                root_parent,
                world_defaults,
                incoming_xform=effective_xform,
                parent_label_path=root_label_path,
            )

        # -----------------
        # add static geoms — partition by class so `parse_visuals=False` /
        # `parse_visuals_as_colliders=True` apply uniformly to worldbody
        # geoms too (not just geoms inside bodies).

        world_visual_shapes = _process_body_geoms(
            geoms=world.findall("geom"),
            defaults=world_defaults,
            body_name="world",
            link=-1,
            incoming_xform=xform,
            label_prefix=root_label_path,
        )
        visual_shapes.extend(world_visual_shapes)

        if parse_sites:
            _parse_sites_impl(
                defaults=world_defaults,
                body_name="world",
                link=-1,
                sites=world.findall("site"),
                incoming_xform=xform,
                label_prefix=root_label_path,
            )

        if parse_cameras:
            _parse_cameras_impl(
                world_defaults,
                "world",
                -1,
                world.findall("camera"),
                incoming_xform=xform,
                label_prefix=root_label_path,
            )

        # -----------------
        # process frame elements at worldbody level

        process_frames(
            world.findall("frame"),
            parent_body=root_parent,
            defaults=world_defaults,
            childclass=None,
            world_xform=effective_xform,
            body_relative_xform=None,  # Static geoms use world coords
            label_prefix=root_label_path,
            track_root_boundaries=True,
        )

    # -----------------
    # Report once outside the recursive body parser so the warning points to the caller.
    if tracking_camera_names:
        # Tracking cameras are common in MuJoCo assets, and the fixed-mount approximation is documented
        # under parse_cameras, so one debug record per import keeps loading such assets quiet.
        logger.debug(
            "MJCF cameras %s use tracking modes, which are not supported; they are imported as fixed mounts "
            "that match MuJoCo only at the initial pose.",
            tracking_camera_names,
        )
    if approximated_spring_rest:
        warnings.warn(
            "Converting three hinges to a ball joint uses an identity spring rest orientation; "
            "set convert_3d_hinge_to_ball_joints=False to preserve scalar spring rest coordinates.",
            NewtonWarning,
            stacklevel=3,
        )

    # add equality constraints

    if not skip_equality_constraints:
        for equality in root.findall("equality"):
            parse_equality_constraints(equality)

    # -----------------
    # parse contact pairs

    # Get custom attributes with custom frequency for pair parsing
    # Exclude pair_geom1/pair_geom2/pair_world as they're handled specially (geom name lookup, world assignment)
    builder_custom_attr_pair: list[ModelBuilder.CustomAttribute] = [
        attr
        for attr in builder.custom_attributes.values()
        if isinstance(attr.frequency, str)
        and attr.name.startswith("pair_")
        and attr.name not in ("pair_geom1", "pair_geom2", "pair_world")
    ]

    # Only parse contact pairs if custom attributes are registered
    has_pair_attrs = "mujoco:pair_geom1" in builder.custom_attributes

    # Authored geom names, also of geoms that are not imported (e.g. through ignore_classes).
    file_geom_names = {geom.attrib["name"] for geom in root.iter("geom") if "name" in geom.attrib}

    def _find_shape_idx(name: str) -> int | None:
        """Look up shape index by name, supporting hierarchical labels (e.g. "prefix/geom_name")."""
        # An authored name means only that geom, if imported: a site or generated label elsewhere can end the same way.
        if name in file_geom_names:
            return raw_geom_name_to_idx.get(name)
        for idx in range(start_shape_count, len(builder.shape_label)):
            label = builder.shape_label[idx]
            if label == name or label.endswith(f"/{name}"):
                return idx
        return None

    if has_pair_attrs:
        # Parse <pair> elements - explicit contact pairs with custom properties
        pairs = (pair for contact in contact_sections for pair in contact.findall("pair"))
        for pair in pairs:
            merged_attrib = resolve_element_attrib(pair, "pair")
            geom1_name = pair.get("geom1")
            geom2_name = pair.get("geom2")

            if not geom1_name or not geom2_name:
                if verbose:
                    logger.warning("<pair> element missing geom1 or geom2 attribute, skipping")
                continue

            geom1_idx = _find_shape_idx(geom1_name)
            if geom1_idx is None:
                if verbose:
                    logger.warning("<pair> references unknown geom '%s', skipping", geom1_name)
                continue

            geom2_idx = _find_shape_idx(geom2_name)
            if geom2_idx is None:
                if verbose:
                    logger.warning("<pair> references unknown geom '%s', skipping", geom2_name)
                continue

            # Parse attributes using the standard custom attribute parsing
            pair_attrs = parse_custom_attributes(merged_attrib, builder_custom_attr_pair, parsing_mode="mjcf")
            for distance_key in ("mujoco:pair_margin", "mujoco:pair_gap"):
                if distance_key in pair_attrs:
                    pair_attrs[distance_key] *= scale

            # Build values dict for all pair attributes
            pair_values: dict[str, Any] = {
                "mujoco:pair_world": builder.current_world,
                "mujoco:pair_geom1": geom1_idx,
                "mujoco:pair_geom2": geom2_idx,
            }
            # Add remaining attributes with parsed values or defaults
            for attr in builder_custom_attr_pair:
                pair_values[attr.key] = pair_attrs.get(attr.key, attr.default)

            builder.add_custom_values(**pair_values)

            if verbose:
                logger.info("Parsed contact pair: %s (%s) <-> %s (%s)", geom1_name, geom1_idx, geom2_name, geom2_idx)

    # Parse <exclude> elements - body pairs to exclude from collision detection
    for contact in contact_sections:
        for exclude in contact.findall("exclude"):
            body1_name = exclude.attrib.get("body1")
            body2_name = exclude.attrib.get("body2")

            if not body1_name or not body2_name:
                if verbose:
                    logger.warning("<exclude> element missing body1 or body2 attribute, skipping")
                continue

            # Normalize body names the same way parse_body() does (replace '-' with '_')
            body1_name = body1_name.replace("-", "_")
            body2_name = body2_name.replace("-", "_")

            # Look up body indices by raw MJCF name
            body1_idx = body_name_to_idx.get(body1_name)
            if body1_idx is None:
                if verbose:
                    logger.warning("<exclude> references unknown body '%s', skipping", body1_name)
                continue

            body2_idx = body_name_to_idx.get(body2_name)
            if body2_idx is None:
                if verbose:
                    logger.warning("<exclude> references unknown body '%s', skipping", body2_name)
                continue

            # The broad phase only ever tests colliding shapes, so sites and visual-only shapes need no filter pairs.
            body1_shapes, body2_shapes = (
                [shape for shape in builder.body_shapes[body] if builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES]
                for body in (body1_idx, body2_idx)
            )

            # Add all shape pairs from these bodies to collision filter
            for shape1_idx in body1_shapes:
                for shape2_idx in body2_shapes:
                    builder.add_shape_collision_filter_pair(shape1_idx, shape2_idx)

            if verbose:
                logger.info(
                    "Parsed collision exclude: %s (%s shapes) <-> %s (%s shapes), added %s filter pairs",
                    body1_name,
                    len(body1_shapes),
                    body2_name,
                    len(body2_shapes),
                    len(body1_shapes) * len(body2_shapes),
                )

    # -----------------
    # Parse fixed and spatial tendons.

    # Get variable-length custom attributes for tendon parsing (frequency="mujoco:tendon")
    # Exclude attributes that are handled specially during parsing
    _tendon_special_attrs = {
        "tendon_world",
        "tendon_type",
        "tendon_joint_adr",
        "tendon_joint_num",
        "tendon_joint",
        "tendon_joint_dof",
        "tendon_coef",
        "tendon_wrap_adr",
        "tendon_wrap_num",
        "tendon_wrap_type",
        "tendon_wrap_shape",
        "tendon_wrap_sidesite",
        "tendon_wrap_prm",
        "tendon_articulation",
        "tendon_joint_articulation",
        "tendon_wrap_articulation",
    }
    builder_custom_attr_tendon: list[ModelBuilder.CustomAttribute] = [
        attr
        for attr in builder.custom_attributes.values()
        if isinstance(attr.frequency, str)
        and attr.name.startswith("tendon_")
        and attr.name not in _tendon_special_attrs
    ]

    def parse_tendons(tendon_section):
        """Parse tendons from a tendon section.

        Args:
            tendon_section: XML element containing tendon definitions.
        """
        for fixed in tendon_section.findall("fixed"):
            merged_attrib = resolve_element_attrib(fixed, "tendon")
            tendon_name = merged_attrib.get("name", "")

            # Parse joint elements within this fixed tendon
            joint_entries = []
            merged_names = []
            for joint_elem in fixed.findall("joint"):
                joint_name = joint_elem.attrib.get("joint")
                coef_str = joint_elem.attrib.get("coef", "1.0")

                if not joint_name:
                    if verbose:
                        logger.warning("<joint> in tendon '%s' missing joint attribute, skipping", tendon_name)
                    continue

                if joint_name in free_base_joint_names:
                    merged_names.append(joint_name)
                    continue

                # Match only exact authored MJCF joint names so 'a-b' and 'a_b' never collide,
                # including when a root override (floating=True/False) removes the target joint.
                joint_idx = raw_joint_name_to_idx.get(joint_name)
                dof_idx = raw_mjcf_joint_name_to_dof.get(joint_name, -1) if joint_idx is not None else -1
                if joint_idx is None:
                    if verbose:
                        logger.warning(
                            "Tendon '%s' references unknown joint '%s', skipping joint", tendon_name, joint_name
                        )
                    continue

                coef = float(coef_str)
                joint_entries.append((joint_idx, dof_idx, coef))

            if merged_names:
                # The other joints alone would give the tendon a different length.
                logger.warning(
                    "Skipping fixed tendon '%s': its joints %s are imported as part of a free joint.",
                    tendon_name or "unnamed",
                    merged_names,
                )
                continue

            if not joint_entries:
                if verbose:
                    logger.warning("Fixed tendon '%s' has no valid joint elements, skipping", tendon_name)
                continue

            # Parse tendon-level attributes using the standard custom attribute parsing
            tendon_attrs = parse_custom_attributes(merged_attrib, builder_custom_attr_tendon, parsing_mode="mjcf")

            # Determine wrap array start index
            tendon_joint_attr = builder.custom_attributes.get("mujoco:tendon_joint")
            joint_start = len(tendon_joint_attr.values) if tendon_joint_attr and tendon_joint_attr.values else 0

            # Add joints to the joint arrays
            for joint_idx, dof_idx, coef in joint_entries:
                joint_row: dict[str, Any] = {
                    "mujoco:tendon_joint": joint_idx,
                    "mujoco:tendon_coef": coef,
                }
                if "mujoco:tendon_joint_dof" in builder.custom_attributes:
                    joint_row["mujoco:tendon_joint_dof"] = dof_idx
                builder.add_custom_values(**joint_row)

            # Build values dict for tendon-level attributes
            tendon_values: dict[str, Any] = {
                "mujoco:tendon_world": builder.current_world,
                "mujoco:tendon_type": 0,  # fixed tendon
                "mujoco:tendon_joint_adr": joint_start,
                "mujoco:tendon_joint_num": len(joint_entries),
                "mujoco:tendon_wrap_adr": 0,
                "mujoco:tendon_wrap_num": 0,
            }
            # Add remaining attributes with parsed values or defaults
            for attr in builder_custom_attr_tendon:
                tendon_values[attr.key] = tendon_attrs.get(attr.key, attr.default)

            indices = builder.add_custom_values(**tendon_values)

            # Track tendon name for actuator resolution (get index from add_custom_values return)
            if tendon_name:
                tendon_idx = indices.get("mujoco:tendon_world", 0)
                tendon_name_to_idx[sanitize_name(tendon_name)] = tendon_idx

            if verbose:
                joint_names_str = ", ".join(f"{builder.joint_label[j]}*{c}" for j, _dof, c in joint_entries)
                logger.info("Parsed fixed tendon: %s (%s)", tendon_name, joint_names_str)

        def find_shape_by_name(name: str, want_site: bool) -> int:
            """Find a shape index by its exact MJCF name, disambiguating sites from geoms.

            MuJoCo allows sites and geoms to share the same name (different namespaces).
            Newton stores both as shapes in shape_label, so we need to pick the right one
            based on whether we're looking for a site or a geom.

            Returns -1 if no shape with the matching name and type is found.
            """
            if want_site:
                return raw_site_name_to_idx.get(name, -1)
            return raw_geom_name_to_idx.get(name, -1)

        for spatial in tendon_section.findall("spatial"):
            # Apply default class inheritance for spatial tendon attributes.
            # MuJoCo defaults use <tendon> tag for both <fixed> and <spatial> tendons.
            merged_attrib = resolve_element_attrib(spatial, "tendon")

            tendon_name = merged_attrib.get("name", "")

            # Parse wrap path elements in order
            wrap_entries: list[tuple[int, int, int, float]] = []  # (type, shape_idx, sidesite_idx, prm)
            for child in spatial:
                if child.tag == "site":
                    site_name = child.attrib.get("site", "")
                    site_idx = find_shape_by_name(site_name, want_site=True) if site_name else -1
                    if site_idx < 0:
                        warnings.warn(
                            f"Spatial tendon '{tendon_name}' references unknown site '{site_name}', skipping element.",
                            NewtonWarning,
                            stacklevel=2,
                        )
                        continue
                    wrap_entries.append((0, site_idx, -1, 0.0))

                elif child.tag == "geom":
                    geom_name = child.attrib.get("geom", "")
                    geom_idx = find_shape_by_name(geom_name, want_site=False) if geom_name else -1
                    if geom_idx < 0:
                        warnings.warn(
                            f"Spatial tendon '{tendon_name}' references unknown geom '{geom_name}', skipping element.",
                            NewtonWarning,
                            stacklevel=2,
                        )
                        continue

                    sidesite_name = child.attrib.get("sidesite", "")
                    sidesite_idx = -1
                    if sidesite_name:
                        sidesite_idx = find_shape_by_name(sidesite_name, want_site=True)
                        if sidesite_idx < 0:
                            warnings.warn(
                                f"Spatial tendon '{tendon_name}' sidesite '{sidesite_name}' not found.",
                                NewtonWarning,
                                stacklevel=2,
                            )
                    wrap_entries.append((1, geom_idx, sidesite_idx, 0.0))

                elif child.tag == "pulley":
                    divisor = float(child.attrib.get("divisor", "0.0"))
                    wrap_entries.append((2, -1, -1, divisor))

            if not wrap_entries:
                warnings.warn(
                    f"Spatial tendon '{tendon_name}' has no valid wrap elements, skipping.",
                    NewtonWarning,
                    stacklevel=2,
                )
                continue

            # Parse tendon-level attributes using the standard custom attribute parsing
            tendon_attrs = parse_custom_attributes(merged_attrib, builder_custom_attr_tendon, parsing_mode="mjcf")

            # Determine wrap array start index
            tendon_wrap_type_attr = builder.custom_attributes.get("mujoco:tendon_wrap_type")
            wrap_start = (
                len(tendon_wrap_type_attr.values) if tendon_wrap_type_attr and tendon_wrap_type_attr.values else 0
            )

            # Add wrap entries to the wrap path arrays
            for wrap_type, shape_idx, sidesite_idx, prm in wrap_entries:
                builder.add_custom_values(
                    **{
                        "mujoco:tendon_wrap_type": wrap_type,
                        "mujoco:tendon_wrap_shape": shape_idx,
                        "mujoco:tendon_wrap_sidesite": sidesite_idx,
                        "mujoco:tendon_wrap_prm": prm,
                    }
                )

            # Build values dict for tendon-level attributes
            tendon_values: dict[str, Any] = {
                "mujoco:tendon_world": builder.current_world,
                "mujoco:tendon_type": 1,  # spatial tendon
                "mujoco:tendon_joint_adr": 0,
                "mujoco:tendon_joint_num": 0,
                "mujoco:tendon_wrap_adr": wrap_start,
                "mujoco:tendon_wrap_num": len(wrap_entries),
            }
            # Add remaining attributes with parsed values or defaults
            for attr in builder_custom_attr_tendon:
                tendon_values[attr.key] = tendon_attrs.get(attr.key, attr.default)

            indices = builder.add_custom_values(**tendon_values)

            # Track tendon name for actuator resolution
            if tendon_name:
                tendon_idx = indices.get("mujoco:tendon_world", 0)
                tendon_name_to_idx[sanitize_name(tendon_name)] = tendon_idx

            if verbose:
                logger.info("Parsed spatial tendon: %s (%s wrap elements)", tendon_name, len(wrap_entries))

    def inherit_actuator_range(attrib: dict[str, str], joint_name: str | None, dof: int, prefix: str) -> bool:
        inheritrange = parse_float(attrib, "inheritrange", 0.0)
        if not (inheritrange > 0 and joint_name and dof >= 0):
            return False

        # Newton limits are relative to ref; actuator ranges use absolute qpos.
        dof_ref = 0.0
        ref_attr = builder.custom_attributes.get("mujoco:dof_ref")
        if ref_attr is not None and isinstance(ref_attr.values, dict):
            dof_ref = float(ref_attr.values.get(dof, ref_attr.default))
        lower = builder.joint_limit_lower[dof] + dof_ref
        upper = builder.joint_limit_upper[dof] + dof_ref
        if dof in disabled_joint_ranges:
            lower, upper = disabled_joint_ranges[dof]
        if lower < upper:
            mean = (upper + lower) / 2.0
            radius = (upper - lower) / 2.0 * inheritrange
            attrib[f"{prefix}range"] = f"{mean - radius} {mean + radius}"
            attrib[f"{prefix}limited"] = "true"
            return True
        return False

    def parse_actuators(actuator_section):
        """Preserve XML actuator order so direct-control indices remain stable."""
        for actuator_elem in actuator_section:
            actuator_type = actuator_elem.tag  # position, velocity, motor, general

            defaults = resolve_class_defaults(actuator_elem.get("class"), class_defaults["__all__"])
            actuator_defaults = defaults.get("actuator", {}) | defaults.get(actuator_type, {})
            merged_attrib = merge_attrib(actuator_defaults, actuator_attrib(actuator_elem), tag=actuator_type)
            if actuator_type == "dcmotor":
                merged_attrib.update(dcmotor_parameters[actuator_elem])

            joint_name = merged_attrib.get("joint")
            joint_in_parent_name = merged_attrib.get("jointinparent")
            body_name = merged_attrib.get("body")
            tendon_name = merged_attrib.get("tendon")
            site_name = merged_attrib.get("site")
            crank_site_name = merged_attrib.get("cranksite")
            slider_site_name = merged_attrib.get("slidersite")
            refsite_name = merged_attrib.get("refsite")

            # Sanitize names to match how they were stored in the builder
            if joint_name:
                joint_name = sanitize_name(joint_name)
            if joint_in_parent_name:
                joint_in_parent_name = sanitize_name(joint_in_parent_name)
            if body_name:
                body_name = sanitize_name(body_name)
            if tendon_name:
                tendon_name = sanitize_name(tendon_name)
            if site_name:
                site_name = sanitize_name(site_name)
            if crank_site_name:
                crank_site_name = sanitize_name(crank_site_name)
            if slider_site_name:
                slider_site_name = sanitize_name(slider_site_name)
            if refsite_name:
                refsite_name = sanitize_name(refsite_name)

            # Determine transmission type and target
            trntype = 0  # Default: joint
            target_name_for_log = ""
            target_idx_alt = 0
            crank_length = None
            qd_start = -1
            total_dofs = 0
            target_joint_name = joint_name or joint_in_parent_name

            if crank_site_name or slider_site_name:
                if not crank_site_name or not slider_site_name:
                    if verbose:
                        logger.warning(
                            "%s slider-crank actuator requires both cranksite and slidersite, skipping", actuator_type
                        )
                    continue
                crank_site_idx = site_name_to_idx.get(crank_site_name)
                slider_site_idx = site_name_to_idx.get(slider_site_name)
                if crank_site_idx is None:
                    if verbose:
                        logger.warning(
                            "%s slider-crank actuator references unknown cranksite '%s', skipping",
                            actuator_type,
                            crank_site_name,
                        )
                    continue
                if slider_site_idx is None:
                    if verbose:
                        logger.warning(
                            "%s slider-crank actuator references unknown slidersite '%s', skipping",
                            actuator_type,
                            slider_site_name,
                        )
                    continue
                crank_length = parse_float(merged_attrib, "cranklength", 0.0) * scale
                if not np.isfinite(crank_length) or crank_length <= 0.0:
                    raise ValueError("MJCF slider-crank actuator cranklength must be positive.")
                target_idx = crank_site_idx
                target_idx_alt = slider_site_idx
                target_name_for_log = crank_site_name
                trntype = int(SolverMuJoCo.TrnType.SLIDERCRANK)
            elif target_joint_name:
                # Joint transmissions (trntype=0 or parent-frame trntype=1)
                authored_joint_name = merged_attrib.get("joint") or merged_attrib["jointinparent"]
                if authored_joint_name in free_base_joint_names:
                    logger.warning(
                        "Skipping %s actuator '%s': its joint '%s' is imported as part of a free joint. "
                        "Apply the wrench through Control.joint_f instead.",
                        actuator_type,
                        merged_attrib.get("name", "unnamed"),
                        authored_joint_name,
                    )
                    continue
                # First check per-MJCF-joint mapping (for targeting specific DOFs in combined joints)
                if target_joint_name in mjcf_joint_name_to_dof:
                    qd_start = mjcf_joint_name_to_dof[target_joint_name]
                    total_dofs = 1  # Individual MJCF joints always map to exactly 1 DOF
                    target_idx = qd_start  # DOF index for joint actuators
                    target_name_for_log = target_joint_name
                    trntype = 1 if joint_in_parent_name else 0
                elif target_joint_name in joint_name_to_idx:
                    # Fallback: combined Newton joint (applies to all DOFs)
                    joint_idx = joint_name_to_idx[target_joint_name]
                    qd_start = builder.joint_qd_start[joint_idx]
                    lin_dofs, ang_dofs = builder.joint_dof_dim[joint_idx]
                    total_dofs = lin_dofs + ang_dofs
                    target_idx = qd_start  # DOF index for joint actuators
                    target_name_for_log = target_joint_name
                    trntype = 1 if joint_in_parent_name else 0
                else:
                    if verbose:
                        logger.warning("%s actuator references unknown joint '%s'", actuator_type, target_joint_name)
                    continue
            elif body_name:
                # Body transmission (trntype=4)
                body_idx = body_name_to_idx.get(body_name)
                if body_idx is None:
                    if verbose:
                        logger.warning("%s actuator references unknown body '%s'", actuator_type, body_name)
                    continue
                target_idx = body_idx
                target_name_for_log = body_name
                trntype = 4  # TrnType.BODY
            elif tendon_name:
                # Tendon transmission (trntype=2 in MuJoCo)
                if tendon_name not in tendon_name_to_idx:
                    if verbose:
                        logger.warning("%s actuator references unknown tendon '%s'", actuator_type, tendon_name)
                    continue
                tendon_idx = tendon_name_to_idx[tendon_name]
                target_idx = tendon_idx
                target_name_for_log = tendon_name
                trntype = 2  # TrnType.TENDON
            elif site_name:
                # Site transmission (trntype=3)
                site_idx = site_name_to_idx.get(site_name)
                if site_idx is None:
                    if verbose:
                        logger.warning("%s actuator references unknown site '%s'", actuator_type, site_name)
                    continue
                target_idx = site_idx
                target_idx_alt = -1
                if refsite_name:
                    refsite_idx = site_name_to_idx.get(refsite_name)
                    if refsite_idx is None:
                        if verbose:
                            logger.warning("%s actuator references unknown refsite '%s'", actuator_type, refsite_name)
                        continue
                    target_idx_alt = refsite_idx
                target_name_for_log = site_name
                trntype = 3  # TrnType.SITE
            else:
                if verbose:
                    logger.warning(
                        "%s actuator has no joint, body, site, tendon, or slider-crank target, skipping", actuator_type
                    )
                continue

            act_name = merged_attrib.get("name", f"{actuator_type}_{target_name_for_log}")

            ctrl_source_val = SolverMuJoCo.CtrlSource.CTRL_DIRECT
            folded_gear = 1.0
            if actuator_type in {"position", "velocity"} and trntype == 0 and total_dofs != 0 and not ctrl_direct:
                # SolverMuJoCo rebuilds JOINT_TARGET actuators with unit gear. A scalar gear on a one-DOF joint is
                # folded into the joint-target drive below; other non-unit gears (vector gear, zero gear) cannot be
                # folded and keep the MuJoCo actuator (CTRL_DIRECT) so MuJoCo compiles the gear in.
                gear = np.zeros(6)
                authored_gear = np.array(merged_attrib.get("gear", "1").split(), dtype=float)
                gear[: len(authored_gear)] = authored_gear
                if np.allclose(gear, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)):
                    ctrl_source_val = SolverMuJoCo.CtrlSource.JOINT_TARGET
                elif total_dofs == 1 and gear[0] != 0.0 and not np.any(gear[1:]):
                    ctrl_source_val = SolverMuJoCo.CtrlSource.JOINT_TARGET
                    folded_gear = float(gear[0])
            # Folding gear g into the actuator scales stiffness/damping/armature by g**2.
            gear_sq = folded_gear**2
            ctrlrange_is_derived = False
            if actuator_type == "position":
                kp = parse_float(merged_attrib, "kp", 1.0) * gear_sq  # MuJoCo default kp=1
                kv = parse_float(merged_attrib, "kv", 0.0) * gear_sq  # Optional velocity damping
                dampratio = parse_float(merged_attrib, "dampratio", 0.0)  # dimensionless; solver resolves it from kp
                gainprm = vec10(kp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                biasprm = vec10(0.0, -kp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                if kv > 0.0:
                    if dampratio > 0.0 and verbose:
                        logger.warning(
                            "position actuator '%s' sets both kv=%s and dampratio=%s; using kv and ignoring dampratio.",
                            act_name,
                            kv,
                            dampratio,
                        )
                    biasprm = vec10(0.0, -kp, -kv, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                elif dampratio > 0.0:
                    # Store unresolved dampratio in biasprm[2] (USD convention).
                    biasprm = vec10(0.0, -kp, dampratio, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                ctrlrange_is_derived = inherit_actuator_range(merged_attrib, joint_name, qd_start, "ctrl")
                if ctrl_source_val == SolverMuJoCo.CtrlSource.JOINT_TARGET:
                    for i in range(total_dofs):
                        dof_idx = qd_start + i
                        builder.joint_target_ke[dof_idx] = kp
                        current_mode = builder.joint_target_mode[dof_idx]
                        if current_mode == int(JointTargetMode.VELOCITY):
                            # A velocity actuator was already parsed for this DOF - upgrade to POSITION_VELOCITY.
                            # We intentionally preserve the existing kd from the velocity actuator rather than
                            # overwriting it with this position actuator's kv, since the velocity actuator's
                            # kv takes precedence for velocity control.
                            builder.joint_target_mode[dof_idx] = int(JointTargetMode.POSITION_VELOCITY)
                        elif current_mode in (int(JointTargetMode.NONE), int(JointTargetMode.POSITION)):
                            builder.joint_target_mode[dof_idx] = int(JointTargetMode.POSITION)
                            builder.joint_target_kd[dof_idx] = kv

            elif actuator_type == "velocity":
                kv = parse_float(merged_attrib, "kv", 1.0) * gear_sq  # MuJoCo default kv=1
                gainprm = vec10(kv, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                biasprm = vec10(0.0, 0.0, -kv, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                if ctrl_source_val == SolverMuJoCo.CtrlSource.JOINT_TARGET:
                    for i in range(total_dofs):
                        dof_idx = qd_start + i
                        current_mode = builder.joint_target_mode[dof_idx]
                        if current_mode == int(JointTargetMode.POSITION):
                            builder.joint_target_mode[dof_idx] = int(JointTargetMode.POSITION_VELOCITY)
                        elif current_mode == int(JointTargetMode.NONE):
                            builder.joint_target_mode[dof_idx] = int(JointTargetMode.VELOCITY)
                        builder.joint_target_kd[dof_idx] = kv

            elif actuator_type == "intvelocity":
                kp = parse_float(merged_attrib, "kp", 1.0)
                kv = parse_float(merged_attrib, "kv", 0.0)
                dampratio = parse_float(merged_attrib, "dampratio", 0.0)
                gainprm = vec10(kp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                biasprm = vec10(0.0, -kp, -kv if kv > 0.0 else dampratio, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                actrange_is_derived = inherit_actuator_range(merged_attrib, joint_name, qd_start, "act")

            elif actuator_type == "motor":
                gainprm = vec10(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                biasprm = vec10(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            elif actuator_type == "muscle":
                timeconst = parse_vec(merged_attrib, "timeconst", [0.01, 0.04])
                muscle_range = parse_vec(merged_attrib, "range", [0.75, 1.05])
                tausmooth = parse_float(merged_attrib, "tausmooth", 0.0)
                if tausmooth < 0.0:
                    raise ValueError("MJCF muscle actuator tausmooth must be nonnegative.")
                muscle_params = [
                    float(muscle_range[0]),
                    float(muscle_range[1]),
                    parse_float(merged_attrib, "force", -1.0),
                    parse_float(merged_attrib, "scale", 200.0),
                    parse_float(merged_attrib, "lmin", 0.5),
                    parse_float(merged_attrib, "lmax", 1.6),
                    parse_float(merged_attrib, "vmax", 1.5),
                    parse_float(merged_attrib, "fpmax", 1.3),
                    parse_float(merged_attrib, "fvmax", 1.2),
                ]
                gainprm = vec10(*muscle_params, 0.0)
                biasprm = vec10(*muscle_params, 0.0)

            elif actuator_type == "damper":
                kv = parse_float(merged_attrib, "kv", 1.0)
                gainprm = vec10(0.0, 0.0, -kv, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                biasprm = vec10(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            elif actuator_type == "adhesion":
                # Body transmission with a fixed gain and no bias; ctrlrange is always enforced.
                # MuJoCo rejects a non-body target, a negative gain and a negative ctrlrange.
                if trntype != int(SolverMuJoCo.TrnType.BODY):
                    raise ValueError("MJCF adhesion actuator must target a body.")
                gain = parse_float(merged_attrib, "gain", 1.0)
                if gain < 0.0:
                    raise ValueError("MJCF adhesion actuator gain must be nonnegative.")
                if min(parse_vec(merged_attrib, "ctrlrange", [0.0, 0.0])) < 0.0:
                    raise ValueError("MJCF adhesion actuator ctrlrange must be nonnegative.")
                gainprm = vec10(gain, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                biasprm = vec10(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            elif actuator_type in {"general", "dcmotor"}:
                gainprm = _parse_actuator_parameters(merged_attrib.get("gainprm", "1"))
                biasprm = _parse_actuator_parameters(merged_attrib.get("biasprm", "0"))
            else:
                if verbose:
                    logger.warning("Unknown actuator type '%s', skipping", actuator_type)
                continue

            # Add actuator via custom attributes; the context lets transformers name it when they warn.
            parsed_attrs = parse_custom_attributes(
                merged_attrib,
                builder_custom_attr_actuator,
                parsing_mode="mjcf",
                context={"actuator_name": act_name},
            )
            if actuator_type == "muscle":
                parsed_attrs["mujoco:actuator_dynprm"] = vec10(
                    float(timeconst[0]), float(timeconst[1]), tausmooth, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                )
            is_dcmotor = actuator_type == "dcmotor" or (
                actuator_type == "general" and parsed_attrs.get("mujoco:actuator_gaintype") == _ActuatorGainType.DCMOTOR
            )
            if is_dcmotor:
                # MuJoCo writes compiled DC motors as <general input="...">.
                # Preserve their signature without allocating high-level parameters.
                parsed_attrs["mujoco:actuator_ctrlspec"] = dcmotor.parse_input(merged_attrib.get("input", "voltage"))
            ctrlrange_uses_joint_units = actuator_type in {"position", "velocity", "intvelocity"} or (
                is_dcmotor and parsed_attrs["mujoco:actuator_ctrlspec"] in (1, 2)
            )
            if (
                ctrlrange_uses_joint_units
                and target_joint_name in mjcf_slide_joint_names
                and not ctrlrange_is_derived
                and "mujoco:actuator_ctrlrange" in parsed_attrs
            ):
                parsed_attrs["mujoco:actuator_ctrlrange"] *= scale
            if (
                actuator_type == "intvelocity"
                and target_joint_name in mjcf_slide_joint_names
                and not actrange_is_derived
                and "mujoco:actuator_actrange" in parsed_attrs
            ):
                parsed_attrs["mujoco:actuator_actrange"] *= scale
            if folded_gear != 1.0:
                # Express the authored gear in joint units: the folded actuator has unit gear, ctrl is the joint
                # target, and MuJoCo's actuator-space limits and passive terms map through gear g.
                if "mujoco:actuator_ctrlrange" in parsed_attrs:
                    lo, hi = (float(v) / folded_gear for v in parsed_attrs["mujoco:actuator_ctrlrange"])
                    parsed_attrs["mujoco:actuator_ctrlrange"] = wp.vec2(min(lo, hi), max(lo, hi))
                if "mujoco:actuator_forcerange" in parsed_attrs:
                    lo, hi = (float(v) * folded_gear for v in parsed_attrs["mujoco:actuator_forcerange"])
                    parsed_attrs["mujoco:actuator_forcerange"] = wp.vec2(min(lo, hi), max(lo, hi))
                for key in ("mujoco:actuator_damping", "mujoco:actuator_armature"):
                    if key in parsed_attrs:
                        parsed_attrs[key] = float(parsed_attrs[key]) * gear_sq
                if "mujoco:actuator_dampingpoly" in parsed_attrs:
                    poly = parsed_attrs["mujoco:actuator_dampingpoly"]
                    parsed_attrs["mujoco:actuator_dampingpoly"] = wp.vec2(
                        float(poly[0]) * gear_sq, float(poly[1]) * gear_sq
                    )
                parsed_attrs["mujoco:actuator_gear"] = wp.types.vector(length=6, dtype=wp.float32)(
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0
                )
            if crank_length is not None:
                parsed_attrs["mujoco:actuator_cranklength"] = crank_length

            for key, value in _ACTUATOR_SHORTCUT_DEFAULTS.get(actuator_type, {}).items():
                parsed_attrs.setdefault(key, value)

            # Intrinsic actuator kind, known directly from the MJCF shortcut tag.
            if actuator_type == "position":
                ctrl_type_val = int(SolverMuJoCo.CtrlType.POSITION)
            elif actuator_type == "velocity":
                ctrl_type_val = int(SolverMuJoCo.CtrlType.VELOCITY)
            elif actuator_type == "dcmotor":
                ctrl_type_val = int(SolverMuJoCo.CtrlType.DCMOTOR)
            else:
                ctrl_type_val = int(SolverMuJoCo.CtrlType.GENERAL)

            # Build full values dict
            actuator_values: dict[str, Any] = {}
            for attr in builder_custom_attr_actuator:
                if attr.key in (
                    "mujoco:ctrl_source",
                    "mujoco:ctrl_type",
                    "mujoco:actuator_trntype",
                    "mujoco:actuator_gainprm",
                    "mujoco:actuator_biasprm",
                    "mujoco:ctrl",
                ):
                    continue
                actuator_values[attr.key] = parsed_attrs.get(attr.key, attr.default)

            actuator_values["mujoco:ctrl_source"] = ctrl_source_val
            actuator_values["mujoco:ctrl_type"] = ctrl_type_val
            actuator_values["mujoco:actuator_gainprm"] = gainprm
            actuator_values["mujoco:actuator_biasprm"] = biasprm
            actuator_values["mujoco:actuator_trnid"] = wp.vec2i(target_idx, target_idx_alt)
            actuator_values["mujoco:actuator_trntype"] = trntype
            actuator_values["mujoco:actuator_world"] = builder.current_world

            builder.add_custom_values(**actuator_values)

            if verbose:
                source_name = (
                    "CTRL_DIRECT" if ctrl_source_val == SolverMuJoCo.CtrlSource.CTRL_DIRECT else "JOINT_TARGET"
                )
                trn_name = {
                    0: "joint",
                    1: "jointinparent",
                    2: "tendon",
                    3: "site",
                    4: "body",
                    5: "slidercrank",
                }.get(trntype, "unknown")
                logger.info(
                    "%s actuator '%s' on %s '%s': trntype=%s, source=%s",
                    actuator_type.capitalize(),
                    act_name,
                    trn_name,
                    target_name_for_log,
                    trntype,
                    source_name,
                )

    # Only parse tendons if custom tendon attributes are registered
    has_tendon_attrs = "mujoco:tendon_world" in builder.custom_attributes
    if has_tendon_attrs:
        # Find all sections marked <tendon></tendon>
        tendon_sections = root.findall(".//tendon")
        for tendon_section in tendon_sections:
            parse_tendons(tendon_section)
        if not skip_equality_constraints:
            for equality in root.findall("equality"):
                parse_tendon_equality_constraints(equality)

    for actuator_section in root.findall("actuator"):
        parse_actuators(actuator_section)

    # -----------------

    if not visual_shapes:
        for shape_idx in collider_shapes:
            builder.shape_flags[shape_idx] |= ShapeFlags.VISIBLE

    # MuJoCo applies compiler inertia guards after all body mass properties have
    # been accumulated. Restrict them to this import so an existing builder is
    # not affected.
    for body_idx in range(start_body_count, len(builder.body_mass)):
        mass = builder.body_mass[body_idx]
        inertia = np.array(builder.body_inertia[body_idx], dtype=np.float64).reshape(3, 3)
        inertia = 0.5 * (inertia + inertia.T)
        principal_inertia, principal_axes = np.linalg.eigh(inertia)

        mass = max(mass, bound_mass)
        principal_inertia = np.maximum(principal_inertia, bound_inertia)
        if mass < 0.0 or np.any(principal_inertia < 0.0):
            raise ValueError("MJCF body mass and inertia must be nonnegative.")

        # Allow accumulated float32 storage and rotation error at the triangle
        # boundary without replacing a valid anisotropic inertia with its mean.
        triangle_tolerance = 8.0 * np.finfo(np.float32).eps * principal_inertia[2]
        if principal_inertia[0] + principal_inertia[1] < principal_inertia[2] - triangle_tolerance:
            if not balance_inertia:
                raise ValueError("MJCF body inertia must satisfy A + B >= C; use 'balanceinertia' to fix.")
            principal_inertia[:] = np.mean(principal_inertia)

        inertia = principal_axes @ np.diag(principal_inertia) @ principal_axes.T
        inertia = wp.mat33(inertia.astype(np.float32))
        builder.body_mass[body_idx] = mass
        builder.body_inv_mass[body_idx] = 1.0 / mass if mass > 0.0 else 0.0
        builder.body_inertia[body_idx] = inertia
        builder.body_inv_inertia[body_idx] = wp.inverse(inertia) if any(inertia) else inertia

    end_shape_count = len(builder.shape_type)

    if not enable_self_collisions:
        # The broad phase only ever tests colliding shapes, so visual-only shapes need no filter pairs.
        colliding_shapes = [
            i for i in range(start_shape_count, end_shape_count) if builder.shape_flags[i] & ShapeFlags.COLLIDE_SHAPES
        ]
        for a, i in enumerate(colliding_shapes):
            for j in colliding_shapes[a + 1 :]:
                builder.add_shape_collision_filter_pair(i, j)

    # Compile MuJoCo's asymmetric collision masks into Newton's signed groups
    # plus sparse exact exclusions. Restrict the optimizer to one positive
    # group so imported shapes retain the existing default-group interaction
    # with Newton-authored shapes; negative group IDs are made unique across
    # imports so separate assets do not accidentally suppress each other.
    contype_attr = builder.custom_attributes.get("mujoco:contype")
    conaffinity_attr = builder.custom_attributes.get("mujoco:conaffinity")
    if contype_attr is not None and conaffinity_attr is not None:
        colliding_shapes = np.asarray(
            [
                shape
                for shape in range(start_shape_count, end_shape_count)
                if builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES
            ],
            dtype=np.int32,
        )
        if colliding_shapes.shape[0]:
            to_local = {int(shape): local for local, shape in enumerate(colliding_shapes)}
            prefiltered_pairs = [
                (to_local[shape_a], to_local[shape_b])
                for shape_a, shape_b in builder._shape_collision_filter_pairs.explicit_pairs
                if shape_a in to_local and shape_b in to_local
            ]
            collision_type = [
                int(contype_attr.values.get(int(shape), contype_attr.default)) for shape in colliding_shapes
            ]
            collision_affinity = [
                int(conaffinity_attr.values.get(int(shape), conaffinity_attr.default)) for shape in colliding_shapes
            ]
            compiled = compile_collision_masks(
                collision_type,
                collision_affinity,
                prefiltered_pairs=prefiltered_pairs,
                force_nonzero=True,
                max_positive_groups=1,
            )

            default_positive_group = int(builder.default_shape_cfg.collision_group)
            if default_positive_group <= 0:
                default_positive_group = 1
            used_negative_ids = {
                -int(group) for group in builder.shape_collision_group[:start_shape_count] if int(group) < 0
            }
            negative_group_map = {}
            next_negative_id = 1
            for raw_group in np.unique(compiled.groups):
                group = int(raw_group)
                if group >= 0:
                    continue
                while next_negative_id in used_negative_ids:
                    next_negative_id += 1
                negative_group_map[group] = -next_negative_id
                used_negative_ids.add(next_negative_id)
                next_negative_id += 1

            # Builder merges renumber a negative group only while its shapes keep the compiled value.
            compiled_group_values = builder.custom_attributes["mujoco:compiled_collision_group"].values
            for local_shape, shape in enumerate(colliding_shapes):
                group = int(compiled.groups[local_shape])
                if group > 0:
                    group = default_positive_group
                elif group < 0:
                    group = negative_group_map[group]
                builder.shape_collision_group[int(shape)] = group
                compiled_group_values[int(shape)] = group

            for shape_a, shape_b in compiled.excluded_pairs:
                builder.add_shape_collision_filter_pair(
                    int(colliding_shapes[shape_a]),
                    int(colliding_shapes[shape_b]),
                )

    # Create articulations from collected joints
    if parent_body != -1 or len(root_body_boundaries) <= 1:
        # Hierarchical composition or single root body: one articulation
        builder._finalize_imported_articulation(
            joint_indices=joint_indices,
            parent_body=parent_body,
            articulation_label=articulation_label,
        )
    else:
        # Multiple root bodies: create one articulation per root body
        for i, (start_idx, body_name) in enumerate(root_body_boundaries):
            end_idx = root_body_boundaries[i + 1][0] if i + 1 < len(root_body_boundaries) else len(joint_indices)
            root_joints = joint_indices[start_idx:end_idx]
            if not root_joints:
                continue
            label = f"{articulation_label}/{body_name}" if articulation_label else body_name
            builder._finalize_imported_articulation(
                joint_indices=root_joints,
                parent_body=-1,
                articulation_label=label,
            )

    if collapse_fixed_joints:
        builder.collapse_fixed_joints()
    elif collapse_massless_fixed_root:
        collapse_massless_fixed_root_joints(builder, joint_indices)
