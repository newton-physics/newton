# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for flex contact geometry."""

import warp as wp
from mujoco_warp._src import collision_flex, collision_gjk, collision_primitive_core, math, support
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.types import MJ_MAXVAL, MJ_MINVAL, Data, GeomType, Model, OverflowType, mat43, vec12
from mujoco_warp._src.warp_util import cache_kernel

from . import collision_gjk_bwd, util_bwd
from .types_bwd import BackwardContext

wp.set_module_options({"enable_backward": True})


@wp.func
def element_indices(
    # Model:
    flex_dim: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_elem: wp.array[int],
    # In:
    flex: int,
    element: int,
    vertex: int,
) -> wp.vec4i:
    offset = flex_vertadr[flex]
    if vertex >= 0:
        return wp.vec4i(offset + vertex, -1, -1, -1)
    dim = flex_dim[flex]
    start = flex_elemdataadr[flex] + (dim + 1) * element
    ids = wp.vec4i(-1)
    for i in range(4):
        if i <= dim:
            ids[i] = offset + flex_elem[start + i]
    return ids


@wp.func
def element_points(positions: wp.array2d[wp.vec3], world: int, vertices: wp.vec4i) -> mat43:
    points = mat43()
    for i in range(4):
        if vertices[i] >= 0:
            points[i] = positions[world, vertices[i]]
    return points


@wp.func
def element_weights(points: mat43, point: wp.vec3, dim: int) -> wp.vec4:
    if dim == 0:
        return wp.vec4(1.0, 0.0, 0.0, 0.0)
    if dim == 3:
        weights = support._tet_weights(point, points[0], points[1], points[2], points[3])
    else:
        triangle = collision_primitive_core.tri_weights(point, points[0], points[1], points[2])
        weights = wp.vec4(triangle[0], triangle[1], triangle[2], 0.0)
    for i in range(4):
        if i <= dim and (not wp.isfinite(weights[i]) or wp.abs(weights[i]) > MJ_MAXVAL):
            uniform = 1.0 / float(dim + 1)
            return wp.vec4(uniform, uniform, uniform, uniform if dim == 3 else 0.0)
    return weights


@wp.func
def _has_geometry_adjoint(position: wp.vec3, frame: wp.mat33, distance: float) -> bool:
    # First-order VJP only: J.T @ 0 = 0. Exact comparisons retain small nonzero cotangents.
    return not (position == wp.vec3() and frame == wp.mat33() and distance == 0.0)


@wp.func
def _affine_element(points: mat43, ids: wp.vec3i, weights: wp.vec4) -> Geom:
    geom = Geom()
    geom.pos = weights[0] * points[0] + weights[1] * points[1] + weights[2] * points[2] + weights[3] * points[3]
    geom.polyvert = wp.matrix_from_rows(points[ids[0]], points[ids[1]], points[ids[2]], wp.vec3(), wp.vec3(), wp.vec3())
    return geom


@wp.func
def _self_geometry(
    # In:
    a: mat43,
    b: mat43,
    feature0: wp.vec3i,
    feature1: wp.vec3i,
    weight0: wp.vec4,
    weight1: wp.vec4,
    reference: wp.vec3,
    r0: float,
    r1: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Differentiable witnesses on the two fixed affine support features."""
    # Keep the direct affine solve: generic Geom replay has a larger measured VJP cost here.
    a0, a1, free_a0, free_a1 = collision_gjk_bwd._prism_axes(
        wp.matrix_from_rows(a[feature0[0]], a[feature0[1]], a[feature0[2]])
    )
    b0, b1, free_b0, free_b1 = collision_gjk_bwd._prism_axes(
        wp.matrix_from_rows(b[feature1[0]], b[feature1[1]], b[feature1[2]])
    )
    projection0 = float(free_a0) * wp.outer(a0, a0) + float(free_a1) * wp.outer(a1, a1)
    projection1 = float(free_b0) * wp.outer(b0, b0) + float(free_b1) * wp.outer(b1, b1)
    dim0, dim1 = int(free_a0) + int(free_a1), int(free_b0) + int(free_b1)
    axis0, axis1, dimension = collision_gjk_bwd._feature_axes(projection0, dim0, projection1, dim1, 0)
    anchor0 = weight0[0] * a[0] + weight0[1] * a[1] + weight0[2] * a[2] + weight0[3] * a[3]
    anchor1 = weight1[0] * b[0] + weight1[1] * b[1] + weight1[2] * b[2] + weight1[3] * b[3]
    delta = anchor1 - anchor0
    # The contact normal is orthogonal to the selected features' combined tangent space.
    normal = collision_gjk_bwd._normal_in_subspace(reference, axis0, axis1, dimension)
    normal = collision_gjk_bwd._normal_correction(delta, normal, wp.mat33(), axis0, dimension)
    p0, p1 = anchor0, anchor1
    if dimension == 2 and dim0 == 1 and dim1 == 1:
        # Edge-edge witnesses are the closest points on the two supporting lines.
        other, _ = collision_gjk_bwd._projection_axes(projection1, dim1)
        cross = wp.cross(axis0, other)
        denominator = wp.length_sq(cross)
        p0 = anchor0 + (wp.dot(wp.cross(delta, other), cross) / denominator) * axis0
        p1 = anchor1 + (wp.dot(wp.cross(delta, axis0), cross) / denominator) * other
    elif dimension > 0:
        span = wp.outer(axis0, axis0) + wp.outer(axis1, axis1)
        coordinate = wp.inverse(projection0 + projection1 + wp.identity(n=3, dtype=float) - span) * delta
        p0 = anchor0 + projection0 * coordinate
        p1 = anchor1 - projection1 * coordinate
    distance = wp.dot(delta, normal)
    return distance - r0 - r1, 0.5 * (p0 + p1 + (r0 - r1) * normal), normal


@wp.func
def _uses_ccd(kind: int, dim: int, element: mat43) -> bool:
    if kind == GeomType.PLANE:
        return False
    if dim == 2:
        return kind == GeomType.CYLINDER or kind == GeomType.ELLIPSOID or kind == GeomType.MESH
    if kind == GeomType.SPHERE or kind == GeomType.CAPSULE:
        a, b, c = element[1] - element[0], element[2] - element[0], element[3] - element[0]
        return wp.abs(wp.dot(wp.cross(a, b), c)) <= 1.0e-6 * wp.length(a) * wp.length(b) * wp.length(c)
    return True


@wp.func
def _feature_weights(points: mat43, anchor: wp.vec3, dim: int, feature: wp.vec3i) -> wp.vec4:
    """Barycentrics restricted to the selected support feature."""
    weights = element_weights(points, anchor, dim)
    for i in range(4):
        if i != feature[0] and i != feature[1] and i != feature[2]:
            weights[i] = 0.0
    return weights / wp.max(weights[0] + weights[1] + weights[2] + weights[3], 1e-15)


@wp.func
def _element_mesh(vertices: wp.array[wp.vec3], address: int, count: int, margin: float) -> Geom:
    """Wrap a flex element in the mesh support map used by forward self-collision."""
    geom = Geom()
    geom.rot = wp.identity(n=3, dtype=float)
    geom.margin = margin
    geom.vert = vertices
    geom.vertadr = address
    geom.vertnum = count
    geom.graphadr = -1
    geom.index = -1
    return geom


@wp.func
def _mesh_contact_normal(geom: Geom, witness: wp.vec3, normal: wp.vec3, rbound: float) -> tuple[wp.vec3, int]:
    """Snap witnesses strictly inside a front-facing mesh polygon, retaining its face id."""
    vertex = collision_gjk.support(geom, int(GeomType.MESH), normal).vertex_index
    if vertex < 0:
        return normal, 0
    local = wp.transpose(geom.rot) @ (witness - geom.pos)
    normal_local = wp.transpose(geom.rot) @ normal
    start = geom.mesh_polymapadr[geom.vertadr + vertex]
    count = geom.mesh_polymapnum[geom.vertadr + vertex]
    for k in range(count):
        face = geom.mesh_polyadr + geom.mesh_polymap[start + k]
        nvertex = geom.mesh_polyvertnum[face]
        face_normal = geom.mesh_polynormal[face]
        if nvertex < 3 or wp.dot(face_normal, normal_local) <= 0.0:
            continue
        pvadr = geom.mesh_polyvertadr[face]
        v0 = geom.vert[geom.vertadr + geom.mesh_polyvert[pvadr]]
        if wp.abs(wp.dot(local - v0, face_normal)) > 1.0e-3 * rbound:
            continue
        current = v0
        inside = bool(True)
        for j in range(nvertex):
            following = v0 if j + 1 == nvertex else geom.vert[geom.vertadr + geom.mesh_polyvert[pvadr + j + 1]]
            edge = following - current
            edge_len_sq = wp.length_sq(edge)
            if (
                edge_len_sq >= MJ_MINVAL * MJ_MINVAL
                and wp.dot(wp.cross(face_normal, edge), local - current) <= 1.0e-5 * edge_len_sq
            ):
                inside = False
                break
            current = following
        if inside:
            return wp.normalize(geom.rot @ face_normal), face + 1
    return normal, 0


@wp.func
def _support_vertex(point: wp.vec3, vertices: mat43, dim: int) -> int:
    """Recover the vertex index of a rounded flex support point."""
    # The margin displaces a vertex along its outward support direction.
    # Every other vertex is behind that support plane and hence farther away.
    result = int(0)
    distance = wp.length_sq(point - vertices[0])
    for i in range(1, dim + 1):
        candidate = wp.length_sq(point - vertices[i])
        if candidate < distance:
            result, distance = i, candidate
    return result


@cache_kernel
def _prepare_features(rigid: bool):
    # Specialize support maps so self-contact GJK/EPA retains its constant mesh types.
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        opt_ccd_tolerance: wp.array[float],
        geom_type: wp.array[int],
        geom_dataid: wp.array2d[int],
        geom_size: wp.array2d[wp.vec3],
        geom_rbound: wp.array2d[float],
        flex_margin: wp.array[float],
        flex_gap: wp.array[float],
        flex_dim: wp.array[int],
        flex_vertadr: wp.array[int],
        flex_elemdataadr: wp.array[int],
        flex_elem: wp.array[int],
        flex_radius: wp.array[float],
        mesh_vertadr: wp.array[int],
        mesh_vertnum: wp.array[int],
        mesh_graphadr: wp.array[int],
        mesh_hullvertadr: wp.array[int],
        mesh_vert: wp.array[wp.vec3],
        mesh_graph: wp.array[int],
        mesh_hullblk: wp.array[wp.vec2i],
        mesh_hulledge_vert: wp.array[vec12],
        mesh_hulledge_id: wp.array[wp.vec4i],
        mesh_polyadr: wp.array[int],
        mesh_polynormal: wp.array[wp.vec3],
        mesh_polyvertadr: wp.array[int],
        mesh_polyvertnum: wp.array[int],
        mesh_polyvert: wp.array[int],
        mesh_polymapadr: wp.array[int],
        mesh_polymapnum: wp.array[int],
        mesh_polymap: wp.array[int],
        mesh_graphvert: wp.array[wp.vec3],
        # Data in:
        geom_xpos_in: wp.array2d[wp.vec3],
        geom_xquat_in: wp.array2d[wp.quat],
        flexvert_xpos_in: wp.array2d[wp.vec3],
        contact_dist_in: wp.array[float],
        contact_pos_in: wp.array[wp.vec3],
        contact_frame_in: wp.array[wp.mat33],
        contact_geom_in: wp.array[wp.vec2i],
        contact_flex_in: wp.array[wp.vec2i],
        contact_elem_in: wp.array[wp.vec2i],
        contact_vert_in: wp.array[wp.vec2i],
        contact_efc_address_in: wp.array2d[int],
        contact_worldid_in: wp.array[int],
        nacon_in: wp.array[int],
        # In:
        iterations: int,
        pos_bar: wp.array[wp.vec3],
        frame_bar: wp.array[wp.mat33],
        distance_bar: wp.array2d[float],
        # Data out:
        overflow_out: wp.array[int],
        # Out:
        vertices_out: wp.array[wp.vec3],
        normal_out: wp.array[wp.vec3],
        feature_out: wp.array[wp.vec4i],
        feature0_out: wp.array[wp.vec3i],
        feature1_out: wp.array[wp.vec3i],
        weight0_out: wp.array[wp.vec4],
        weight1_out: wp.array[wp.vec4],
        valid_out: wp.array[bool],
        epa_vert_out: wp.array2d[wp.vec3],
        epa_vert_index_out: wp.array2d[int],
        epa_face_out: wp.array2d[int],
        epa_pr_out: wp.array2d[wp.vec3],
        epa_norm2_out: wp.array2d[float],
        epa_horizon_out: wp.array2d[int],
    ):
        cid = wp.tid()
        if wp.static(not rigid):
            valid_out[cid] = False
        if cid >= nacon_in[0]:
            return
        geom = contact_geom_in[cid]
        row = contact_efc_address_in[cid, 0]
        if geom[1] >= 0 or row < 0 or (geom[0] >= 0) != wp.static(rigid):
            return
        world = contact_worldid_in[cid]
        if not _has_geometry_adjoint(pos_bar[cid], frame_bar[cid], distance_bar[world, row]):
            return
        flex, elem, vert = contact_flex_in[cid], contact_elem_in[cid], contact_vert_in[cid]
        dim1 = 0 if vert[1] >= 0 else flex_dim[flex[1]]
        b = element_points(
            flexvert_xpos_in,
            world,
            element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[1], elem[1], vert[1]),
        )
        center1 = (b[0] + b[1] + b[2] + b[3]) / float(dim1 + 1)
        radius1 = flex_radius[flex[1]]
        a, dim0, radius0 = mat43(), int(0), float(0.0)
        kind0, kind1 = int(GeomType.MESH), int(GeomType.MESH)
        cutoff = float(collision_gjk.FLOAT_MAX)

        # Reproduce forward's support maps and inflation before recovering the active simplex.
        if wp.static(rigid):
            kind0 = int(geom_type[geom[0]])
            if not _uses_ccd(kind0, dim1, b):
                return
            g0 = Geom()
            g0.pos = geom_xpos_in[world, geom[0]]
            g0.rot = math.quat_to_mat(geom_xquat_in[world, geom[0]])
            g0.size = geom_size[world % geom_size.shape[0], geom[0]]
            g0.index = -1
            if kind0 == GeomType.MESH:
                mesh = geom_dataid[world % geom_dataid.shape[0], geom[0]]
                g0.vertadr = mesh_vertadr[mesh]
                g0.vertnum = mesh_vertnum[mesh]
                g0.graphadr = mesh_graphadr[mesh]
                g0.hullvertadr = mesh_hullvertadr[mesh]
                g0.hullblk = mesh_hullblk
                g0.hulledge_vert = mesh_hulledge_vert
                g0.hulledge_id = mesh_hulledge_id
                g0.graphvert = mesh_graphvert
                g0.vert = mesh_vert
                g0.graph = mesh_graph
                g0.mesh_polyadr = mesh_polyadr[mesh]
                g0.mesh_polyvertnum = mesh_polyvertnum
                g0.mesh_polynormal = mesh_polynormal
                g0.mesh_polyvertadr = mesh_polyvertadr
                g0.mesh_polyvert = mesh_polyvert
                g0.mesh_polymapadr = mesh_polymapadr
                g0.mesh_polymapnum = mesh_polymapnum
                g0.mesh_polymap = mesh_polymap
            g1 = Geom()
            g1.rot = wp.matrix_from_rows(b[0], b[1], b[2])
            g1.polyvert = wp.matrix_from_rows(b[0], b[1], b[2], b[3], wp.vec3(), wp.vec3())
            g1.margin = 2.0 * radius1
            g1.index = -1
            kind1 = int(GeomType.FLEX) if dim1 == 3 else int(GeomType.TRIANGLE)
            center0 = g0.pos
        else:
            dim0 = 0 if vert[0] >= 0 else flex_dim[flex[0]]
            a = element_points(
                flexvert_xpos_in,
                world,
                element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[0], elem[0], vert[0]),
            )
            for i in range(4):
                vertices_out[8 * cid + i] = a[i]
                vertices_out[8 * cid + 4 + i] = b[i]
            center0 = (a[0] + a[1] + a[2] + a[3]) / float(dim0 + 1)
            radius0 = flex_radius[flex[0]]
            margin = float(0.0)
            if flex[0] != flex[1]:
                margin = flex_margin[flex[0]] + flex_margin[flex[1]] + flex_gap[flex[0]] + flex_gap[flex[1]]
            g0 = _element_mesh(vertices_out, 8 * cid, dim0 + 1, 2.0 * radius0 + margin)
            g1 = _element_mesh(vertices_out, 8 * cid + 4, dim1 + 1, 2.0 * radius1 + margin)
            cutoff = radius0 + radius1 + margin

        dist, count, p0, p1, tag, result, _closest, witness = collision_gjk_bwd.ccd_probe(
            opt_ccd_tolerance[world % opt_ccd_tolerance.shape[0]],
            cutoff,
            iterations,
            iterations,
            g0,
            g1,
            kind0,
            kind1,
            center0,
            center1,
            epa_vert_out[cid],
            epa_vert_index_out[cid],
            epa_face_out[cid],
            epa_pr_out[cid],
            epa_norm2_out[cid],
            epa_horizon_out[cid],
            world,
            overflow_out,
        )
        if count <= 0 or result.dim <= 0 or (tag == collision_gjk_bwd.TAG_EPA and witness < 0):
            wp.atomic_or(overflow_out, world, int(OverflowType.CCD))
            return
        simplex0 = mat43(result.simplex1)
        indices0, indices1 = wp.vec4i(result.simplex_index1), wp.vec4i(result.simplex_index2)
        size = int(result.dim)
        if tag == collision_gjk_bwd.TAG_EPA:
            vertices = collision_gjk._get_face_verts(epa_face_out[cid, witness])
            simplex0, size = mat43(), 3
            for i in range(3):
                if wp.static(rigid):
                    simplex0[i] = epa_vert_out[cid, 2 * vertices[i]]
                indices0[i] = epa_vert_index_out[cid, 2 * vertices[i]]
                indices1[i] = epa_vert_index_out[cid, 2 * vertices[i] + 1]
        if wp.static(rigid):
            # Triangle and tetrahedron supports return points without vertex IDs.
            for i in range(size):
                point = result.simplex2[i]
                if tag == collision_gjk_bwd.TAG_EPA:
                    face_vertices = collision_gjk._get_face_verts(epa_face_out[cid, witness])
                    point = epa_vert_out[cid, 2 * face_vertices[i] + 1]
                indices1[i] = _support_vertex(point, b, dim1)
        feature0 = wp.vec3i(indices0[0], indices0[wp.min(1, size - 1)], indices0[wp.min(2, size - 1)])
        feature1 = wp.vec3i(indices1[0], indices1[wp.min(1, size - 1)], indices1[wp.min(2, size - 1)])

        if wp.static(not rigid):
            # Retain the recorded self-contact witnesses, including forward's margin correction.
            point, normal = contact_pos_in[cid], contact_frame_in[cid][0]
            distance = contact_dist_in[cid]
            weight0_out[cid] = _feature_weights(a, point - (0.5 * distance + radius0) * normal, dim0, feature0)
            weight1_out[cid] = _feature_weights(b, point + (0.5 * distance + radius1) * normal, dim1, feature1)
            feature0_out[cid] = feature0
        else:
            normal = wp.normalize(p0 - p1 if dist < 0.0 else p1 - p0)
            threshold = MJ_MINVAL * MJ_MINVAL if kind0 == GeomType.MESH else 1e-12
            if wp.length_sq(p0 - p1) < threshold:
                fallback = center1 - g0.pos
                normal = wp.normalize(fallback) if wp.length(fallback) >= MJ_MINVAL else wp.vec3(1.0, 0.0, 0.0)
            anchor = p1 + radius1 * normal
            weights = _feature_weights(b, anchor, dim1, feature1)
            affine = _affine_element(b, feature1, weights)
            feature = wp.vec4i(collision_gjk_bwd._simplex_feature(g0, kind0, simplex0, indices0, size), 0, 0, 0)
            if kind0 == GeomType.MESH:
                mesh_points = mat43()
                for i in range(3):
                    mesh_points[i] = g0.pos + g0.rot * mesh_vert[g0.vertadr + feature0[i]]
                w0 = collision_primitive_core.tri_weights(p0, mesh_points[0], mesh_points[1], mesh_points[2])
                weights0 = wp.vec4(w0[0], w0[1], w0[2], 0.0)
                affine0 = _affine_element(mesh_points, wp.vec3i(0, 1, 2), weights0)
                _snapped, face = _mesh_contact_normal(
                    g0, p0, normal, geom_rbound[world % geom_rbound.shape[0], geom[0]]
                )
                feature[3] = face
                normal_out[cid] = collision_gjk_bwd._refine_normal(
                    affine0, affine, int(GeomType.HFIELD), int(GeomType.HFIELD), feature, normal, iterations
                )
                feature0_out[cid] = feature0
                weight0_out[cid] = weights0
            else:
                feature = collision_gjk_bwd._cap_features(
                    g0,
                    affine,
                    kind0,
                    int(GeomType.HFIELD),
                    feature,
                    normal,
                    dist + radius1,
                    0.5 * (p0 + anchor),
                    collision_gjk.MIN_EPATOL,
                )
                normal_out[cid] = collision_gjk_bwd._refine_normal(
                    g0, affine, kind0, int(GeomType.HFIELD), feature, normal, iterations
                )
            feature_out[cid] = feature
            weight1_out[cid] = weights
        feature1_out[cid] = feature1
        valid_out[cid] = True

    return kernel


def prepare_features(m: Model, d: Data, bc: BackwardContext):
    """Recover active support features once for each contributing flex contact."""
    ctx = bc.collision_ctx
    for rigid in (False, True):
        wp.launch(
            _prepare_features(rigid),
            dim=d.naconmax,
            inputs=[
                m.opt.ccd_tolerance,
                m.geom_type,
                m.geom_dataid,
                m.geom_size,
                m.geom_rbound,
                m.flex_margin,
                m.flex_gap,
                m.flex_dim,
                m.flex_vertadr,
                m.flex_elemdataadr,
                m.flex_elem,
                m.flex_radius,
                m.mesh_vertadr,
                m.mesh_vertnum,
                m.mesh_graphadr,
                m.mesh_hullvertadr,
                m.mesh_vert,
                m.mesh_graph,
                m.mesh_hullblk,
                m.mesh_hulledge_vert,
                m.mesh_hulledge_id,
                m.mesh_polyadr,
                m.mesh_polynormal,
                m.mesh_polyvertadr,
                m.mesh_polyvertnum,
                m.mesh_polyvert,
                m.mesh_polymapadr,
                m.mesh_polymapnum,
                m.mesh_polymap,
                m.mesh_graphvert,
                d.geom_xpos,
                d.geom_xquat,
                d.flexvert_xpos,
                d.contact.dist,
                d.contact.pos,
                d.contact.frame,
                d.contact.geom,
                d.contact.flex,
                d.contact.elem,
                d.contact.vert,
                d.contact.efc_address,
                d.contact.worldid,
                d.nacon,
                m.opt.ccd_iterations,
                bc.adj_contact_pos,
                bc.adj_contact_frame,
                bc.adj_efc_pos,
            ],
            outputs=[
                ctx.overflow,
                ctx.flex_vertices,
                ctx.normal,
                ctx.contact_feature,
                ctx.flex_feature0,
                ctx.flex_feature1,
                ctx.flex_weight0,
                ctx.flex_weight1,
                ctx.flex_valid,
                ctx.epa_vert,
                ctx.epa_vert_index,
                ctx.epa_face,
                ctx.epa_pr,
                ctx.epa_norm2,
                ctx.epa_horizon,
            ],
        )


@wp.func
def _box_edge(size: wp.vec3, axis: int, side: wp.vec3) -> tuple[wp.vec3, wp.vec3]:
    """Endpoints of the box edge parallel to axis on the given side."""
    start, end = wp.vec3(), wp.vec3()
    for i in range(3):
        corner = wp.sign(side[i]) * size[i]
        start[i] = -size[i] if i == axis else corner
        end[i] = size[i] if i == axis else corner
    return start, end


@wp.func
def _box_triangle_overlap(
    # In:
    vertices: wp.mat33,
    size: wp.vec3,
    radius: float,
    reference: wp.vec3,
    normal_ref: wp.vec3,
    distance_ref: float,
    sat_axis: wp.vec3,
    kind: int,
    index: int,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Replay the selected box and triangle features in box coordinates."""
    # Face clipping can replace the separating axis. The recorded normal
    # identifies which of the two was used to emit this contact.
    face = int(0)
    for i in range(1, 3):
        if wp.abs(normal_ref[i]) > wp.abs(normal_ref[face]):
            face = i
    normal = wp.vec3()
    normal[face] = wp.sign(normal_ref[face])
    retained = wp.length_sq(sat_axis - normal_ref) < wp.length_sq(normal - normal_ref)
    if retained and kind == 2:
        # Cross-axis contact between two supporting edges. Keep the discrete
        # edge pair and differentiate its normal, signed distance and closest points.
        axis = index // 3
        a, b = vertices[(index + 1) % 3], vertices[(index + 2) % 3]
        direction = wp.vec3()
        direction[axis] = 1.0
        cross = wp.normalize(wp.cross(direction, b - a))
        normal = cross * wp.sign(wp.dot(cross, normal_ref))
        start, end = _box_edge(size, axis, normal)
        count, s0, s1 = collision_primitive_core._segment_weights(start, end, a, b)
        fraction = 0.5 * (s0[1] + s1[1]) if count == 2 else s0[1]
        distance = wp.dot(normal, a - start) - radius
        point = a + fraction * (b - a) - (radius + 0.5 * distance) * normal
        return distance, point, normal

    # A vertex of the clipped polygon is a triangle vertex, a box corner,
    # or the intersection of two edges projected along the contact normal.
    plane = wp.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    if retained and kind == 1:
        normal = wp.normalize(plane) * wp.sign(wp.dot(plane, normal_ref))
    box_point = reference - 0.5 * distance_ref * normal_ref
    corner, delta = wp.vec3(), wp.vec3()
    for i in range(3):
        corner[i] = wp.sign(box_point[i]) * size[i]
        delta[i] = wp.abs(corner[i] - box_point[i])
    edge_axis = int(0)
    for i in range(3):
        if delta[i] > delta[edge_axis]:
            edge_axis = i
        if delta[i] < delta[face] and wp.abs(normal[i]) > MJ_MINVAL:
            face = i
    distance, point, best = float(0.0), wp.vec3(), float(wp.inf)
    # Triangle vertex projected onto the supporting box face.
    for i in range(3):
        v = vertices[i]
        d = (v[face] - corner[face]) / normal[face] - radius
        p = v - (radius + 0.5 * d) * normal
        error = wp.length_sq(p - reference)
        if error < best:
            distance, point, best = d, p, error
    # Box corner projected onto the triangle.
    denom = wp.dot(plane, normal)
    if wp.abs(denom) > MJ_MINVAL:
        d = wp.dot(plane, vertices[0] - corner) / denom - radius
        p = corner + 0.5 * d * normal
        error = wp.length_sq(p - reference)
        if error < best:
            distance, point, best = d, p, error
    # Intersect each triangle edge with the plane swept by the box edge.
    axis_vector = wp.vec3()
    axis_vector[edge_axis] = 1.0
    side = wp.cross(normal, axis_vector)
    for i in range(3):
        a = vertices[i]
        edge_vector = vertices[(i + 1) % 3] - a
        det = wp.dot(side, edge_vector)
        if wp.abs(det) > MJ_MINVAL:
            v = a + edge_vector * (wp.dot(side, corner - a) / det)
            d = wp.dot(wp.cross(axis_vector, edge_vector), a - corner) / det - radius
            p = v - (radius + 0.5 * d) * normal
            error = wp.length_sq(p - reference)
            if error < best:
                distance, point, best = d, p, error
    return distance, point, normal


@wp.func
def _box_triangle_geometry(
    # In:
    pos: wp.vec3,
    rotation: wp.mat33,
    size: wp.vec3,
    element: mat43,
    radius: float,
    margin: float,
    reference: wp.vec3,
    reference_normal: wp.vec3,
    reference_dist: float,
    nbr_mask: int,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Differentiate the retained contact with the selected separating axis and clipping features."""
    a, b, c = element[0], element[1], element[2]
    rotation_t = wp.transpose(rotation)
    v0, v1, v2 = rotation_t @ (a - pos), rotation_t @ (b - pos), rotation_t @ (c - pos)
    separated, regime2, _valid, _straddles, _touch, _gap, axis, kind, index = collision_primitive_core.box_triangle_sat(
        v0, v1, v2, size, radius, margin, nbr_mask
    )
    distance, point, normal, best = float(0.0), wp.vec3(), wp.vec3(), float(wp.inf)
    if separated:
        return distance, point, normal
    local = wp.matrix_from_rows(v0, v1, v2)
    if regime2:
        distance, point, normal = _box_triangle_overlap(
            local,
            size,
            radius,
            rotation_t @ (reference - pos),
            rotation_t @ reference_normal,
            reference_dist,
            axis,
            kind,
            index,
        )
        return distance, pos + rotation @ point, rotation @ normal

    rbound = radius + margin
    for i in range(3):
        d, p, n = collision_primitive_core.box_triangle_vertex(local[i], element[i], rotation, size, radius, rbound)
        error = wp.length_sq(p - reference)
        if d <= margin and error < best:
            distance, point, normal, best = d, p, n, error
    for i in range(8):
        d, p, n = collision_primitive_core.box_triangle_corner(i, pos, rotation, size, v0, v1, v2, radius, rbound)
        error = wp.length_sq(p - reference)
        if d <= margin and error < best:
            distance, point, normal, best = d, p, n, error
    # The forward edge search applies a normal-cone test and neighbour culling.
    # Its surviving box edge can be recovered directly from the recorded contact.
    box_point = rotation_t @ (reference - pos - reference_normal * (0.5 * reference_dist))
    edge_axis = int(0)
    for i in range(1, 3):
        if size[i] - wp.abs(box_point[i]) > size[edge_axis] - wp.abs(box_point[edge_axis]):
            edge_axis = i
    start, end = _box_edge(size, edge_axis, box_point)
    for i in range(3):
        v = local[i]
        u = local[(i + 1) % 3]
        count, weights, _ = collision_primitive_core._segment_weights(start, end, v, u)
        if count == 1 and 0.0 < weights[0] and weights[0] < 1.0 and 0.0 < weights[1] and weights[1] < 1.0:
            x = start + weights[0] * (end - start)
            y = v + weights[1] * (u - v)
            direction, length = math.normalize_with_norm(y - x)
            if length > MJ_MINVAL:
                d = length - radius
                p = pos + rotation @ (y - direction * (radius + 0.5 * d))
                error = wp.length_sq(p - reference)
                if error < best:
                    distance, point, normal, best = d, p, rotation @ direction, error
    return distance, point, normal


@wp.func
def _primitive_geometry(
    # In:
    kind: int,
    pos: wp.vec3,
    quat: wp.quat,
    size: wp.vec3,
    element: mat43,
    dim: int,
    radius: float,
    margin: float,
    reference: wp.vec3,
    reference_normal: wp.vec3,
    reference_dist: float,
    nbr_mask: int,
    neighbors: wp.mat33,
) -> tuple[float, wp.vec3, wp.vec3]:
    rotation = math.quat_to_mat(quat)
    a, b, c = element[0], element[1], element[2]
    if kind == GeomType.PLANE:
        normal = rotation[:, 2]
        distance, point = collision_primitive_core.plane_sphere(normal, pos, a, radius)
        return distance, point, normal
    if dim == 3:
        half = size[1] if kind == GeomType.CAPSULE else 0.0
        axis = rotation[:, 2]
        valid, distance, point, normal = collision_primitive_core.capsule_tetrahedron(
            pos - half * axis, pos + half * axis, size[0], a, b, c, element[3], radius
        )
        if not valid:
            return wp.nan, a * wp.nan, wp.vec3(wp.nan)
        return distance, point, normal
    if kind == GeomType.SPHERE:
        return collision_primitive_core.sphere_triangle(pos, size[0], a, b, c, radius, margin)
    if kind == GeomType.CAPSULE:
        count, distances, points, normals = collision_primitive_core.capsule_triangle(
            pos,
            rotation[:, 2],
            size[0],
            size[1],
            a,
            b,
            c,
            radius,
            margin,
            nbr_mask,
            neighbors[0],
            neighbors[1],
            neighbors[2],
        )
        chosen = int(0)
        best = float(1.0e30)
        for i in range(8):
            if i < count and distances[i] <= margin:
                error = wp.length_sq(points[i] - reference)
                if error < best:
                    chosen, best = i, error
        return distances[chosen], points[chosen], normals[chosen]
    if kind == GeomType.BOX:
        return _box_triangle_geometry(
            pos, rotation, size, element, radius, margin, reference, reference_normal, reference_dist, nbr_mask
        )
    return wp.nan, wp.vec3(wp.nan), wp.vec3(wp.nan)


@wp.kernel
def _geometry_contract(
    # Model:
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    flex_dim: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_edgeadr: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_elemedgeadr: wp.array[int],
    flex_edgeflap: wp.array[wp.vec2i],
    flex_elem: wp.array[int],
    flex_elemedge: wp.array[int],
    flex_radius: wp.array[float],
    mesh_vertadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_polynormal: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    flexvert_xpos_in: wp.array2d[wp.vec3],
    contact_dist_in: wp.array[float],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_includemargin_in: wp.array[float],
    contact_geom_in: wp.array[wp.vec2i],
    contact_flex_in: wp.array[wp.vec2i],
    contact_elem_in: wp.array[wp.vec2i],
    contact_vert_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    convex_normal: wp.array[wp.vec3],
    convex_feature: wp.array[wp.vec4i],
    self_feature0: wp.array[wp.vec3i],
    self_feature1: wp.array[wp.vec3i],
    self_weight0: wp.array[wp.vec4],
    self_weight1: wp.array[wp.vec4],
    self_valid: wp.array[bool],
    pos_bar: wp.array[wp.vec3],
    frame_bar: wp.array[wp.mat33],
    distance_bar: wp.array2d[float],
    # Out:
    phi_out: wp.array[float],
):
    cid = wp.tid()
    if cid >= nacon_in[0]:
        return
    geom, flex = contact_geom_in[cid], contact_flex_in[cid]
    if geom[0] >= 0 and geom[1] >= 0:
        return
    row = contact_efc_address_in[cid, 0]
    if row < 0:
        return
    world = contact_worldid_in[cid]
    position_seed, frame_seed, distance_seed = pos_bar[cid], frame_bar[cid], distance_bar[world, row]
    if not _has_geometry_adjoint(position_seed, frame_seed, distance_seed):
        return
    elem, vert = contact_elem_in[cid], contact_vert_in[cid]
    b = element_points(
        flexvert_xpos_in,
        world,
        element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[1], elem[1], vert[1]),
    )
    radius1 = flex_radius[flex[1]]
    if geom[0] >= 0:
        kind, dim = geom_type[geom[0]], flex_dim[flex[1]]
        if _uses_ccd(kind, dim, b):
            if not self_valid or not self_valid[cid]:
                phi_out[cid] = wp.dot(b[0], wp.vec3(wp.nan))
                return
            rotation = math.quat_to_mat(geom_xquat_in[world, geom[0]])
            replay_kind = kind
            if kind == GeomType.MESH:
                mesh = geom_dataid[world % geom_dataid.shape[0], geom[0]]
                a = mat43()
                for i in range(3):
                    a[i] = (
                        geom_xpos_in[world, geom[0]] + rotation * mesh_vert[mesh_vertadr[mesh] + self_feature0[cid][i]]
                    )
                g0 = _affine_element(a, wp.vec3i(0, 1, 2), self_weight0[cid])
                replay_kind = int(GeomType.HFIELD)
            else:
                g0 = Geom()
                g0.pos = geom_xpos_in[world, geom[0]]
                g0.rot = rotation
                g0.size = geom_size[world % geom_size.shape[0], geom[0]]
            g1 = _affine_element(b, self_feature1[cid], self_weight1[cid])
            core_distance, p0, p1, normal = collision_gjk_bwd._contact_geometry(
                g0, g1, replay_kind, int(GeomType.HFIELD), convex_feature[cid], convex_normal[cid]
            )
            distance = core_distance - radius1
            point = 0.5 * (p0 + p1 - radius1 * normal)
            if dim == 2:
                if kind == GeomType.CYLINDER:
                    normal = collision_flex._fix_cylinder_normal(g0.pos, rotation, g0.size, point, normal)
                elif kind == GeomType.ELLIPSOID:
                    normal = collision_flex._fix_ellipsoid_normal(g0.pos, rotation, g0.size, point, normal)
            if kind == GeomType.MESH and convex_feature[cid][3] != 0:
                face = convex_feature[cid][3]
                normal = wp.sign(float(face)) * wp.normalize(rotation * mesh_polynormal[wp.abs(face) - 1])
        else:
            nbr_mask, neighbors = int(0), wp.mat33()
            if dim == 2 and (kind == GeomType.CAPSULE or kind == GeomType.BOX):
                flexid = flex[1]
                ee_adr = flex_elemedgeadr[flexid]
                if ee_adr >= 0 and flex_elemedge.shape[0] > 0 and flex_edgeflap.shape[0] > 0:
                    vertadr = flex_vertadr[flexid]
                    indices = element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flexid, elem[1], -1)
                    for k in range(3):
                        flap = flex_edgeflap[flex_edgeadr[flexid] + flex_elemedge[ee_adr + elem[1] * 3 + k]]
                        if flap[0] >= 0 and flap[1] >= 0:
                            vertex = indices[k] - vertadr
                            opposite = flap[1] if flap[0] == vertex else flap[0]
                            neighbors[k] = flexvert_xpos_in[world, vertadr + opposite]
                            nbr_mask = nbr_mask | (1 << k)
            distance, point, normal = _primitive_geometry(
                kind,
                geom_xpos_in[world, geom[0]],
                geom_xquat_in[world, geom[0]],
                geom_size[world % geom_size.shape[0], geom[0]],
                b,
                dim,
                radius1,
                contact_includemargin_in[cid],
                contact_pos_in[cid],
                contact_frame_in[cid][0],
                contact_dist_in[cid],
                nbr_mask,
                neighbors,
            )
    else:
        a = element_points(
            flexvert_xpos_in,
            world,
            element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[0], elem[0], vert[0]),
        )
        if not self_valid or not self_valid[cid]:
            phi_out[cid] = wp.dot(a[0] + b[0], wp.vec3(wp.nan, wp.nan, wp.nan))
            return
        distance, point, normal = _self_geometry(
            a,
            b,
            self_feature0[cid],
            self_feature1[cid],
            self_weight0[cid],
            self_weight1[cid],
            contact_frame_in[cid][0],
            flex_radius[flex[0]],
            radius1,
        )
    phi_out[cid] = distance * distance_seed + wp.dot(point, position_seed) + wp.ddot(make_frame(normal), frame_seed)


def geometry(m: Model, d: Data, bc: BackwardContext):
    """Propagates selected flex contact geometry and participant-weight cotangents."""
    ctx = bc.collision_ctx
    if ctx is not None and ctx.flex_valid.size:
        prepare_features(m, d, bc)
    radius_bar = wp.zeros_like(m.flex_radius) if m.flex_radius.requires_grad else None
    pairs = [
        (value, radius_bar if value is m.flex_radius else None)
        for value in (
            m.geom_type,
            m.geom_dataid,
            m.geom_size,
            m.flex_dim,
            m.flex_vertadr,
            m.flex_edgeadr,
            m.flex_elemdataadr,
            m.flex_elemedgeadr,
            m.flex_edgeflap,
            m.flex_elem,
            m.flex_elemedge,
            m.flex_radius,
            m.mesh_vertadr,
            m.mesh_vert,
            m.mesh_polynormal,
        )
    ]
    pairs += [
        (d.geom_xpos, bc.res_geom_xpos),
        (d.geom_xquat, bc.res_geom_xquat),
        (d.flexvert_xpos, bc.res_flexvert_xpos),
        (d.contact.dist, None),
        (d.contact.pos, None),
        (d.contact.frame, None),
        (d.contact.includemargin, None),
        (d.contact.geom, None),
        (d.contact.flex, None),
        (d.contact.elem, None),
        (d.contact.vert, None),
        (d.contact.efc_address, None),
        (d.contact.worldid, None),
        (d.nacon, None),
        (ctx.normal if ctx else None, None),
        (ctx.contact_feature if ctx else None, None),
        (ctx.flex_feature0 if ctx else None, None),
        (ctx.flex_feature1 if ctx else None, None),
        (ctx.flex_weight0 if ctx else None, None),
        (ctx.flex_weight1 if ctx else None, None),
        (ctx.flex_valid if ctx else None, None),
        (bc.adj_contact_pos, None),
        (bc.adj_contact_frame, None),
        (bc.adj_efc_pos, None),
    ]
    phi = wp.empty(d.naconmax, dtype=float)
    util_bwd.launch_vjp(_geometry_contract, d.naconmax, pairs, [phi], [wp.ones_like(phi)])
    if radius_bar is not None:
        target, residual = m.flex_radius.grad.reshape((1, -1)), radius_bar.reshape((1, -1))
        wp.launch(util_bwd.sub_cols, dim=target.shape, inputs=[target, residual], outputs=[target])
