# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read-only geometry checks for composed USD deformables, independent of a ModelBuilder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..utils.import_usd_deformable_utils import _rest_topology_matches

if TYPE_CHECKING:
    from pxr import Usd


def _check_type(prim, type_name):
    if not prim or prim.GetTypeName() != type_name:
        raise ValueError(f"{prim.GetPath() if prim else '<invalid>'}: expected a {type_name} prim.")


def _point_sets(prim):
    from pxr import UsdGeom

    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    count = None
    for name in ("points", "physics:restShapePoints"):
        attr = prim.GetAttribute(name)
        value = attr.Get() if attr else None
        if name != "points" and (value is None or np.size(value) == 0):
            continue
        points = np.asarray(value, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError(f"{prim.GetPath()}: expected nonempty {name} triples.")
        if count is not None and len(points) != count:
            raise ValueError(f"{prim.GetPath()}: {name} must match points for shared topology.")
        count = len(points)
        transformed = points @ matrix[:3, :3] + matrix[3, :3]
        if not np.isfinite(transformed).all():
            raise ValueError(f"{prim.GetPath()}: non-finite {name}.")
        yield name, transformed


def _cells(prim, width):
    attr, rest_attr = (
        ("faceVertexIndices", "physics:restTriVertexIndices")
        if width == 3
        else ("tetVertexIndices", "physics:restTetVertexIndices")
    )
    raw = np.asarray(prim.GetAttribute(attr).Get())
    if not raw.size or raw.dtype.kind not in "iu" or raw.size % width:
        raise ValueError(f"{prim.GetPath()}: invalid {attr} for elements of size {width}.")
    cells = raw.reshape(-1, width)
    rest = prim.GetAttribute(rest_attr)
    other = rest.Get() if rest else None
    if other is not None and np.size(other) and not _rest_topology_matches(other, cells, width):
        raise ValueError(f"{prim.GetPath()}: {rest_attr} must contain integer indices matching {attr}.")
    return cells


def _connectivity(prim, cells, facets):
    # Opposite orientations are required for a shared edge (surface) or face (volume).
    elements = set()
    owners = {}
    for index, cell in enumerate(cells.tolist()):
        key = tuple(sorted(cell))
        if key in elements:
            raise ValueError(f"{prim.GetPath()}: duplicate element {index} at vertices {key}.")
        elements.add(key)
        for ids in facets:
            face = tuple(cell[i] for i in ids)
            key = tuple(sorted(face))
            parity = sum(a > b for i, a in enumerate(face) for b in face[i + 1 :]) % 2
            adjacent = owners.setdefault(key, [])
            adjacent.append((index, parity))
            if len(adjacent) > 2:
                raise ValueError(f"{prim.GetPath()}: non-manifold interface {key} at element {index}.")
    for key, pair in owners.items():
        if len(pair) == 2 and pair[0][1] == pair[1][1]:
            raise ValueError(f"{prim.GetPath()}: inconsistent winding at {key} in elements {pair[0][0]}, {pair[1][0]}.")


def _check_mesh(prim, cells, geometry, facets):
    for name, points in _point_sets(prim):
        if cells.min() < 0 or cells.max() >= len(points):
            raise ValueError(f"{prim.GetPath()}: element index outside {name} array of length {len(points)}.")
        try:
            geometry(points, cells)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ValueError(f"{prim.GetPath()}: {name}: {error}") from error
    _connectivity(prim, cells, facets)


def validate_cloth_mesh(prim: Usd.Prim) -> None:
    """Check a triangulated cloth mesh for distinct faces and consistently oriented shared edges.

    Check the composed points and optional ``physics:restShapePoints`` in world space.
    The check requires shared topology, so separate rest panels need a different check.
    Success returns ``None`` and leaves the stage unchanged.

    Args:
        prim: Composed Mesh with shared live and rest topology at default time.

    Raises:
        ValueError: If a triangle is invalid, duplicated, or has an inconsistent or non-manifold shared edge.
    """
    from ..utils.import_usd_deformable_cloth import _cloth_rest_geometry  # noqa: PLC0415 - lazy USD importer

    _check_type(prim, "Mesh")
    cells = _cells(prim, 3)
    counts = np.asarray(prim.GetAttribute("faceVertexCounts").Get())
    if counts.shape != (len(cells),) or np.any(counts != 3):
        raise ValueError(f"{prim.GetPath()}: expected one faceVertexCount of three per triangle.")
    _check_mesh(prim, cells, _cloth_rest_geometry, ((0, 1), (1, 2), (2, 0)))


def validate_tetmesh(prim: Usd.Prim) -> None:
    """Check oriented simulation tetrahedra and their shared faces at default time.

    Check positive volumes for the points and optional ``physics:restShapePoints`` after
    accounting for authored orientation and reflected transforms. The rest indices
    must match the live topology. Success returns ``None`` and leaves the stage unchanged.

    Args:
        prim: Composed TetMesh with shared live and rest topology.

    Raises:
        ValueError: If an element is invalid, duplicated, inverted, or shares a face inconsistently.
    """
    from pxr import UsdGeom

    from ..utils.import_usd_deformable_volume import _tet_rest_data  # noqa: PLC0415 - lazy USD importer

    _check_type(prim, "TetMesh")
    cells = _cells(prim, 4)
    reflected = UsdGeom.XformCache().GetLocalToWorldTransform(prim).GetDeterminant() < 0
    if (prim.GetAttribute("orientation").Get() == "leftHanded") != reflected:
        cells = cells[:, [0, 2, 1, 3]]
    _check_mesh(prim, cells, _tet_rest_data, ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)))


def validate_cable_curves(prim: Usd.Prim) -> None:
    """Check linear cable strands for valid segments and well-defined bend frames.

    Check the points and optional ``physics:restShapePoints`` independently per strand,
    including the closing segment for periodic curves. Open strands can have a single
    segment here. Import as a standalone rod requires at least two segments.
    Success returns ``None`` and leaves the stage unchanged.

    Args:
        prim: Composed BasisCurves with open or periodic linear strands at default time.

    Raises:
        ValueError: If a strand is malformed, a segment is at or below the importer's
            length threshold of 1e-8 in world coordinates, or tangents reverse at a bend.
    """
    from pxr import UsdGeom

    from ..utils.import_usd_deformable_cable import _read_validated_curve_topology  # noqa: PLC0415 - lazy USD importer

    _check_type(prim, "BasisCurves")
    curves = UsdGeom.BasisCurves(prim)
    wrap = curves.GetWrapAttr().Get()
    if curves.GetTypeAttr().Get() != "linear" or wrap not in ("nonperiodic", "periodic"):
        raise ValueError(f"{prim.GetPath()}: expected linear nonperiodic or periodic curves.")
    topology = _read_validated_curve_topology(curves, str(prim.GetPath()), warn=False)
    if topology is None:
        raise ValueError(f"{prim.GetPath()}: curveVertexCounts must partition points.")
    closed = wrap == "periodic"
    for name, points in _point_sets(prim):
        start = 0
        for curve, count in enumerate(topology[1]):
            label = f"{prim.GetPath()}: {name} strand {curve}"
            if count < (3 if closed else 2):
                raise ValueError(f"{label} has too few points.")
            strand = points[start : start + count]
            start += count
            if closed:
                strand = np.vstack((strand, strand[:2]))
            edges = np.diff(strand, axis=0)
            lengths = np.linalg.norm(edges, axis=1)
            # Match the cable importer's minimum length for both live and rest segments.
            bad = np.flatnonzero(~np.isfinite(lengths) | (lengths <= 1.0e-8))
            if bad.size:
                raise ValueError(f"{label} has a collapsed segment {bad[0]}.")
            tangents = edges / lengths[:, None]
            bad = np.flatnonzero(np.linalg.norm(tangents[:-1] + tangents[1:], axis=1) <= 1e-12)
            if bad.size:
                raise ValueError(f"{label} has a tangent reversal after segment {bad[0]}.")
