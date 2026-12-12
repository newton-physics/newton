# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import os
import warnings
from collections import defaultdict
from typing import Any, Literal

import numpy as np
import warp as wp

from ..core.types import Vec3
from ..exceptions import NewtonWarning
from ..utils.deprecation import external_stacklevel, warn_deprecation
from .inertia import compute_inertia_mesh
from .types import (
    GeoType,
    Heightfield,
    Mesh,
)


# Warp kernel for inertia-based OBB computation
@wp.kernel(enable_backward=False)
def compute_obb_candidates(
    vertices: wp.array[wp.vec3],
    base_quat: wp.quat,
    volumes: wp.array2d[float],
    transforms: wp.array2d[wp.transform],
    extents: wp.array2d[wp.vec3],
):
    """Compute OBB candidates for different rotations around principal axes."""
    angle_idx, axis_idx = wp.tid()
    num_angles_per_axis = volumes.shape[0]

    # Compute rotation angle around one of the principal axes (X=0, Y=1, Z=2)
    angle = float(angle_idx) * (2.0 * wp.pi) / float(num_angles_per_axis)

    # Select the standard basis vector for the current axis
    local_axis = wp.vec3(0.0, 0.0, 0.0)
    local_axis[axis_idx] = 1.0

    # Create incremental rotation around principal axis
    incremental_quat = wp.quat_from_axis_angle(local_axis, angle)

    # Compose rotations: first rotate into the principal frame, then apply the
    # incremental rotation about a principal axis in that frame
    quat = incremental_quat * base_quat

    # Initialize bounds
    min_bounds = wp.vec3(1e10, 1e10, 1e10)
    max_bounds = wp.vec3(-1e10, -1e10, -1e10)

    # Compute bounds for all vertices
    num_verts = vertices.shape[0]
    for i in range(num_verts):
        rotated = wp.quat_rotate(quat, vertices[i])
        min_bounds = wp.min(min_bounds, rotated)
        max_bounds = wp.max(max_bounds, rotated)

    # Compute extents and volume
    box_extents = (max_bounds - min_bounds) * 0.5
    volume = box_extents[0] * box_extents[1] * box_extents[2]

    # Compute center in rotated space and transform back
    center = (max_bounds + min_bounds) * 0.5
    world_center = wp.quat_rotate_inv(quat, center)

    # Store results
    volumes[angle_idx, axis_idx] = volume
    extents[angle_idx, axis_idx] = box_extents
    transforms[angle_idx, axis_idx] = wp.transform(world_center, wp.quat_inverse(quat))


def compute_shape_radius(geo_type: int, scale: Vec3, src: Mesh | Heightfield | None) -> float:
    """
    Calculates the radius of a sphere that encloses the shape, used for broadphase collision detection.
    """
    if geo_type == GeoType.SPHERE:
        return abs(scale[0])
    elif geo_type == GeoType.BOX:
        return float(np.linalg.norm(np.abs(np.asarray(scale))))
    elif geo_type == GeoType.CAPSULE or geo_type == GeoType.CYLINDER or geo_type == GeoType.CONE:
        return abs(scale[0]) + abs(scale[1])
    elif geo_type == GeoType.ELLIPSOID:
        # Bounding sphere radius is the largest semi-axis
        return max(abs(scale[0]), abs(scale[1]), abs(scale[2]))
    elif geo_type == GeoType.MESH or geo_type == GeoType.CONVEX_MESH:
        # Bounding sphere of the local AABB.  We deliberately do NOT use
        # ``max(|vertex|)`` here: that assumes the shape is centered at
        # the local origin, which is not guaranteed for imported convex
        # hulls (e.g. assets that place collision hulls far from the
        # body frame).  Using the AABB diagonal gives a tighter and
        # always-correct enclosing radius regardless of where the
        # authoring origin sits relative to the geometry.
        # Scaling a box only scales its extents, so shapes sharing a mesh reuse its cached bounds.
        get_local_bounds = getattr(src, "_get_local_bounds", None)
        if get_local_bounds is not None:
            aabb_lo, aabb_hi = get_local_bounds()
        else:
            vertices = np.asarray(src.vertices, dtype=np.float64)
            aabb_lo, aabb_hi = vertices.min(axis=0), vertices.max(axis=0)
        extent = (aabb_hi - aabb_lo) * np.abs(np.asarray(scale, dtype=np.float64))
        return float(0.5 * np.linalg.norm(extent))
    elif geo_type == GeoType.PLANE:
        # Use magnitudes for the finite-vs-infinite check so that legacy callers that
        # pass negative components still classify correctly. The infinite-plane sentinel
        # is exact zero, which is preserved by abs().
        if abs(scale[0]) > 0.0 and abs(scale[1]) > 0.0:
            return float(np.linalg.norm(np.abs(np.asarray(scale)))) * 0.5
        else:
            return 1.0e6
    elif geo_type == GeoType.HFIELD:
        # Heightfield bounding sphere centered at the shape origin.
        # X/Y are symmetric ([-hx, +hx], [-hy, +hy]), but Z spans [min_z, max_z]
        # which may not be symmetric around 0.
        if src is not None:
            half_x = src.hx * abs(scale[0])
            half_y = src.hy * abs(scale[1])
            max_abs_z = max(abs(src.min_z), abs(src.max_z)) * abs(scale[2])
            return np.sqrt(half_x**2 + half_y**2 + max_abs_z**2)
        else:
            return float(np.linalg.norm(np.abs(np.asarray(scale))))
    elif geo_type == GeoType.GAUSSIAN:
        if src is not None:
            lower, upper = src.compute_aabb()
            scale_arr = np.abs(np.asarray(scale, dtype=np.float32))
            vmax = np.maximum(np.abs(lower), np.abs(upper)) * scale_arr
            if hasattr(src, "scales") and len(src.scales) > 0:
                vmax = vmax + np.max(np.abs(src.scales), axis=0) * scale_arr
            return float(np.linalg.norm(vmax))
        return 10.0
    else:
        return 10.0


def compute_aabb(vertices: np.ndarray) -> tuple[Vec3, Vec3]:
    """Compute the axis-aligned bounding box of a set of vertices."""
    min_coords = np.min(vertices, axis=0)
    max_coords = np.max(vertices, axis=0)
    return min_coords, max_coords


def compute_inertia_box_mesh(
    vertices: np.ndarray,
    indices: np.ndarray,
    is_solid: bool = True,
) -> tuple[wp.vec3, wp.vec3, wp.quat]:
    """Compute the equivalent inertia box of a triangular mesh.

    The equivalent inertia box is the box whose inertia tensor matches that of
    the mesh.  Unlike a bounding box it does **not** necessarily enclose the
    geometry — it characterises the mass distribution.

    The half-sizes are derived from the principal inertia eigenvalues
    (*I₀*, *I₁*, *I₂*) and volume *V* of the mesh:

    .. math::

        h_i = \\tfrac{1}{2}\\sqrt{\\frac{6\\,(I_j + I_k - I_i)}{V}}

    where *(i, j, k)* is a cyclic permutation of *(0, 1, 2)*.

    Args:
        vertices: Vertex positions, shape ``(N, 3)``.
        indices: Triangle indices (flattened or ``(M, 3)``).
        is_solid: If ``True`` treat the mesh as solid; otherwise as a thin
            shell (see :func:`compute_inertia_mesh`).

    Returns:
        Tuple of ``(center, half_extents, rotation)`` where *center* is the
        center of mass, *half_extents* are the box half-sizes along the
        principal axes (not necessarily sorted), and *rotation* is the
        quaternion rotating from the principal-axis frame to the mesh frame.
    """
    _mass, com, inertia_tensor, volume = compute_inertia_mesh(
        density=1.0,
        vertices=vertices.tolist() if isinstance(vertices, np.ndarray) else vertices,
        indices=np.asarray(indices).flatten().tolist(),
        is_solid=is_solid,
    )
    return compute_inertia_box(volume, com, inertia_tensor)


def compute_inertia_box(
    volume: float, com: np.ndarray | wp.vec3, inertia: np.ndarray | wp.mat33
) -> tuple[wp.vec3, wp.vec3, wp.quat]:
    """Compute the equivalent inertia box of a body from its unit-density mass properties.

    See :func:`compute_inertia_box_mesh` for the half-size formula.

    Args:
        volume: Volume [m^3], or the surface area [m^2] of a shell: the mass at unit density.
        com: Center of mass [m].
        inertia: Inertia tensor about the center of mass at unit density, shape ``(3, 3)``.

    Returns:
        Tuple of ``(center, half_extents, rotation)`` as returned by :func:`compute_inertia_box_mesh`.
    """
    if volume < 1e-12:
        return wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()

    inertia = np.array(inertia).reshape(3, 3)
    eigvals, eigvecs = np.linalg.eigh(inertia)

    # Sort eigenvalues (and eigenvectors) in ascending order.
    order = np.argsort(eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Ensure right-handed frame.
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 0] = -eigvecs[:, 0]

    # Derive equivalent box half-sizes from principal inertia eigenvalues.
    half_extents = np.zeros(3)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        arg = 6.0 * (eigvals[j] + eigvals[k] - eigvals[i]) / volume
        half_extents[i] = 0.5 * np.sqrt(max(arg, 0.0))

    # The eigenvector matrix (columns = principal axes in mesh frame) rotates the
    # principal-axis frame to the mesh frame; wp.mat33 takes its values row by row.
    rotation = wp.quat_from_matrix(wp.mat33(*eigvecs.flatten().tolist()))

    return wp.vec3(*np.array(com)), wp.vec3(*half_extents), rotation


def compute_inertia_obb(
    vertices: np.ndarray,
    num_angle_steps: int = 360,
) -> tuple[wp.transform, wp.vec3]:
    """
    Compute oriented bounding box using inertia-based principal axes.

    This method provides more stable results than PCA for symmetric objects:
    1. Computes convex hull of the input vertices
    2. Computes inertia tensor of the hull and extracts principal axes
    3. Uses Warp kernels to test rotations around each principal axis
    4. Returns the OBB with minimum volume

    Args:
        vertices: Array of shape (N, 3) containing the vertex positions
        num_angle_steps: Number of angle steps to test per axis (default: 360)

    Returns:
        Tuple of (transform, extents)
    """
    if len(vertices) == 0:
        return wp.transform_identity(), wp.vec3(0.0, 0.0, 0.0)

    if len(vertices) == 1:
        return wp.transform(wp.vec3(vertices[0]), wp.quat_identity()), wp.vec3(0.0, 0.0, 0.0)

    # Step 1: Compute convex hull
    hull_vertices, hull_faces = remesh_convex_hull(vertices, maxhullvert=0)  # 0 = no limit
    hull_indices = hull_faces.flatten()

    # Step 2: Compute mesh inertia
    _mass, com, inertia_tensor, _volume = compute_inertia_mesh(
        density=1.0,  # Unit density
        vertices=hull_vertices.tolist(),
        indices=hull_indices.tolist(),
        is_solid=True,
    )

    # Adjust vertices to be centered at COM
    center = np.array(com)
    centered_vertices = hull_vertices - center

    # Convert inertia tensor to numpy array for diagonalization
    inertia = np.array(inertia_tensor).reshape(3, 3)

    # Get principal axes by diagonalizing inertia tensor
    eigenvalues, eigenvectors = np.linalg.eigh(inertia)

    # Sort by eigenvalues in ascending order (largest inertia = smallest dimension)
    # This helps with consistent ordering
    sorted_indices = np.argsort(eigenvalues)
    eigenvectors = eigenvectors[:, sorted_indices]

    # Ensure no reflection in the transformation
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1

    principal_axes = eigenvectors

    # Convert principal axes rotation matrix to quaternion
    # The principal_axes matrix transforms from world to principal frame
    base_quat = wp.quat_from_matrix(wp.mat33(principal_axes.T.flatten()))

    # Step 3: Warp kernel search
    # Allocate 2D arrays: (num_angle_steps, 3 axes)
    vertices_wp = wp.array(centered_vertices, dtype=wp.vec3)
    volumes = wp.zeros((num_angle_steps, 3), dtype=float)
    transforms = wp.zeros((num_angle_steps, 3), dtype=wp.transform)
    extents = wp.zeros((num_angle_steps, 3), dtype=wp.vec3)

    # Launch kernel with 2D dimensions
    wp.launch(
        compute_obb_candidates,
        dim=(num_angle_steps, 3),
        inputs=[vertices_wp, base_quat, volumes, transforms, extents],
    )

    # Find minimum volume
    volumes_host = volumes.numpy()
    best_idx = np.unravel_index(np.argmin(volumes_host), volumes_host.shape)

    # Get results
    best_transform = transforms.numpy()[best_idx]
    best_extents = extents.numpy()[best_idx]

    # Adjust transform to account for original center
    best_transform[0:3] += center

    return wp.transform(*best_transform), wp.vec3(*best_extents)


def _read_meshio(filename: str):
    """Read a mesh file with meshio, which exits the process when no reader accepts the file."""
    import meshio

    try:
        return meshio.read(filename)
    except (Exception, SystemExit) as e:
        raise ValueError(f"meshio could not read mesh file '{filename}'.") from e


def _read_meshio_surface(filename: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the triangles of a mesh file with meshio, and only the vertices they use."""
    mesh = _read_meshio(filename)
    triangles = mesh.get_cells_type("triangle")
    if len(triangles) == 0:
        raise ValueError(f"Mesh file '{filename}' contains no triangles.")
    if triangles.min() < 0 or triangles.max() >= len(mesh.points):
        raise ValueError(f"Mesh file '{filename}' has triangles that reference missing vertices.")
    used, triangles = np.unique(triangles, return_inverse=True)
    return mesh.points[used], triangles.reshape(-1, 3)


# trimesh reads these meshio formats itself, and keeps their materials and UVs.
_TRIMESH_FORMATS = frozenset({".obj", ".off", ".ply", ".stl"})


def _reads_with_meshio(filename: str) -> bool:
    """Whether meshio, not trimesh, reads this format; trimesh 5 deprecates forwarding files to meshio."""
    extension = os.path.splitext(filename)[1].lower()
    if extension in _TRIMESH_FORMATS:
        return False
    try:
        import meshio
    except ImportError:
        return False
    return extension in meshio.extension_to_filetypes


def _load_trimesh(filename: str, **kwargs):
    """Call ``trimesh.load`` with the behavior trimesh 5 deprecated or turned off by default."""
    import trimesh

    if _reads_with_meshio(filename):
        vertices, triangles = _read_meshio_surface(filename)
        return trimesh.Trimesh(vertices=vertices, faces=triangles)
    try:
        # Let materials and textures sit outside the mesh directory.
        resolver = trimesh.resolvers.FilePathResolver(filename, allow_anywhere=True)
    except TypeError:  # trimesh 4 has no such restriction
        resolver = None
    return trimesh.load(filename, resolver=resolver, **kwargs)


def load_mesh(filename: str, method: str | None = None):
    """
    Loads a 3D triangular surface mesh from a file.

    Args:
        filename: The path to the 3D model file (obj, and other formats supported by the different methods) to load.
        method: The method to use for loading the mesh (default None). Can be either `"trimesh"`, `"meshio"`, `"pcu"`, or `"openmesh"`. If None, every method is tried and the first successful mesh import where the number of vertices is greater than 0 is returned.

    Returns:
        Tuple of (mesh_points, mesh_indices), where mesh_points is a Nx3 numpy array of vertex positions (float32),
        and mesh_indices is a Mx3 numpy array of vertex indices (int32) for the triangular faces.
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")

    def load_mesh_with_method(method):
        if method == "meshio":
            mesh_points, mesh_indices = _read_meshio_surface(filename)
            mesh_indices = mesh_indices.astype(np.int32)
        elif method == "openmesh":
            import openmesh

            m = openmesh.read_trimesh(filename)
            mesh_points = np.array(m.points())
            mesh_indices = np.array(m.face_vertex_indices(), dtype=np.int32)
        elif method == "pcu":
            import point_cloud_utils as pcu

            mesh_points, mesh_indices = pcu.load_mesh_vf(filename)
            mesh_indices = mesh_indices.flatten()
        else:
            m = _load_trimesh(filename)
            if hasattr(m, "geometry"):
                # Combine scene parts with their node transforms applied;
                # raw vertices are in node-local space.
                combined = m.to_mesh()
                mesh_points = np.array(combined.vertices, dtype=np.float32)
                mesh_indices = np.array(combined.faces.flatten(), dtype=np.int32)
            else:
                # a single mesh
                mesh_points = np.array(m.vertices, dtype=np.float32)
                mesh_indices = np.array(m.faces.flatten(), dtype=np.int32)
        return mesh_points, mesh_indices

    if method is None:
        methods = ["trimesh", "meshio", "pcu", "openmesh"]
        for method in methods:
            try:
                mesh = load_mesh_with_method(method)
                if mesh is not None and len(mesh[0]) > 0:
                    return mesh
            except Exception:
                pass
        raise ValueError(f"Failed to load mesh using any of the methods: {methods}")
    else:
        mesh = load_mesh_with_method(method)
        if mesh is None or len(mesh[0]) == 0:
            raise ValueError(f"Failed to load mesh using method {method}")
        return mesh


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4", "float": "f4"}
_PLY_TYPES |= {"int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4"}
_PLY_TYPES |= {"int64": "i8", "uint64": "u8", "float32": "f4", "double": "f8", "float64": "f8"}
_PLY_BYTE_ORDERS = {"ascii": "", "binary_little_endian": "<", "binary_big_endian": ">"}


def _read_ply_vertices(filename: str) -> dict[str, np.ndarray]:
    """Read the per-vertex properties of a PLY file, which must store its vertices first."""
    with open(filename, "rb") as file:
        order, count, fields, in_vertices = None, None, [], False
        try:
            if file.readline().split() != [b"ply"]:
                raise KeyError("ply")
            for line in iter(file.readline, b""):
                tokens = line.decode("ascii").split()
                if tokens[:1] == ["end_header"]:
                    break
                if tokens[:1] == ["format"]:
                    order = _PLY_BYTE_ORDERS[tokens[1]]
                elif tokens[:1] == ["element"]:
                    in_vertices = count is None
                    if in_vertices and tokens[1] != "vertex":
                        raise KeyError(tokens[1])
                    count = int(tokens[2]) if in_vertices else count
                elif tokens[:1] == ["property"] and in_vertices:
                    fields.append((tokens[2], order + _PLY_TYPES[tokens[1]]))
            else:
                raise IndexError("end_header")
            if order == "":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # NumPy warns about missing data; the shape check reports it
                    table = np.loadtxt(file, dtype=np.float32, max_rows=count, ndmin=2)
                if table.shape != (count, len(fields)):
                    raise IndexError("data")
                return {name: table[:, i] for i, (name, _) in enumerate(fields)}
            table = np.fromfile(file, dtype=fields, count=count)
            if len(table) != count:
                raise IndexError("data")
            return {name: table[name] for name, _ in fields}
        except (IndexError, KeyError, TypeError, ValueError) as e:
            raise ValueError(f"'{filename}' is not a PLY file with a complete vertex table.") from e


def visualize_meshes(
    meshes: list[tuple[list, list]], num_cols=0, num_rows=0, titles=None, scale_axes=True, show_plot=True
):
    """Render meshes in a grid with matplotlib."""

    import matplotlib.pyplot as plt

    if titles is None:
        titles = []

    num_cols = min(num_cols, len(meshes))
    num_rows = min(num_rows, len(meshes))
    if num_cols and not num_rows:
        num_rows = int(np.ceil(len(meshes) / num_cols))
    elif num_rows and not num_cols:
        num_cols = int(np.ceil(len(meshes) / num_rows))
    else:
        num_cols = len(meshes)
        num_rows = 1

    vertices = [np.array(v).reshape((-1, 3)) for v, _ in meshes]
    faces = [np.array(f, dtype=np.int32).reshape((-1, 3)) for _, f in meshes]
    if scale_axes:
        ranges = np.array([v.max(axis=0) - v.min(axis=0) for v in vertices])
        max_range = ranges.max()
        mid_points = np.array([v.max(axis=0) + v.min(axis=0) for v in vertices]) * 0.5

    fig = plt.figure(figsize=(12, 6))
    for i, (vertices, faces) in enumerate(meshes):
        ax = fig.add_subplot(num_rows, num_cols, i + 1, projection="3d")
        if i < len(titles):
            ax.set_title(titles[i])
        ax.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2], triangles=faces, edgecolor="k")
        if scale_axes:
            mid = mid_points[i]
            ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
            ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
            ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    if show_plot:
        plt.show()
    return fig


@contextlib.contextmanager
def silence_stdio():
    """
    Redirect *both* Python-level and C-level stdout/stderr to os.devnull
    for the duration of the with-block.
    """
    devnull = open(os.devnull, "w")
    # Duplicate the real fds so we can restore them later
    old_stdout_fd = os.dup(1)
    old_stderr_fd = os.dup(2)

    try:
        # Point fds 1 and 2 at /dev/null
        os.dup2(devnull.fileno(), 1)
        os.dup2(devnull.fileno(), 2)

        # Also patch the Python objects that wrap those fds
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield
    finally:
        # Restore original fds
        os.dup2(old_stdout_fd, 1)
        os.dup2(old_stderr_fd, 2)
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)
        devnull.close()


def remesh_ftetwild(
    vertices: np.ndarray,
    faces: np.ndarray,
    optimize: bool = False,
    edge_length_fac: float = 0.05,
    verbose: bool = False,
):
    """Remesh a 3D triangular surface mesh using "Fast Tetrahedral Meshing in the Wild" (fTetWild).

    This is useful for improving the quality of the mesh, and for ensuring that the mesh is
    watertight. This function first tetrahedralizes the mesh, then extracts the surface mesh.
    The resulting mesh is guaranteed to be watertight and may have a different topology than the
    input mesh.

    Uses pytetwild, a Python wrapper for fTetWild, to perform the remeshing.
    See https://github.com/pyvista/pytetwild.

    Args:
        vertices: A numpy array of shape (N, 3) containing the vertex positions.
        faces: A numpy array of shape (M, 3) containing the vertex indices of the faces.
        optimize: Whether to optimize the mesh quality during remeshing.
        edge_length_fac: The target edge length of the tetrahedral element as a fraction of the bounding box diagonal.

    Returns:
        A tuple (vertices, faces) containing the remeshed mesh. Returns the original vertices and faces
        if the remeshing fails.
    """

    from pytetwild import tetrahedralize

    def tet_fn(v, f):
        return tetrahedralize(v, f, optimize=optimize, edge_length_fac=edge_length_fac)

    if verbose:
        tet_vertices, tet_indices = tet_fn(vertices, faces)
    else:
        # Suppress stdout and stderr during tetrahedralize
        with silence_stdio():
            tet_vertices, tet_indices = tet_fn(vertices, faces)

    def face_indices(tet):
        face1 = (tet[0], tet[2], tet[1])
        face2 = (tet[1], tet[2], tet[3])
        face3 = (tet[0], tet[1], tet[3])
        face4 = (tet[0], tet[3], tet[2])
        return (
            (face1, tuple(sorted(face1))),
            (face2, tuple(sorted(face2))),
            (face3, tuple(sorted(face3))),
            (face4, tuple(sorted(face4))),
        )

    # determine surface faces
    elements_per_face = defaultdict(set)
    unique_faces = {}
    for e, tet in enumerate(tet_indices):
        for face, key in face_indices(tet):
            elements_per_face[key].add(e)
            unique_faces[key] = face
    surface_faces = [face for key, face in unique_faces.items() if len(elements_per_face[key]) == 1]

    new_vertices = np.array(tet_vertices)
    new_faces = np.array(surface_faces, dtype=np.int32)

    if len(new_vertices) == 0 or len(new_faces) == 0:
        warnings.warn(
            "Remeshing failed, the optimized mesh has no vertices or faces; return previous mesh.",
            NewtonWarning,
            stacklevel=2,
        )
        return vertices, faces

    return new_vertices, new_faces


def remesh_alphashape(vertices: np.ndarray, alpha: float = 3.0):
    """Remesh a 3D triangular surface mesh using the alpha shape algorithm.

    Args:
        vertices: A numpy array of shape (N, 3) containing the vertex positions.
        faces: A numpy array of shape (M, 3) containing the vertex indices of the faces (not needed).
        alpha: The alpha shape parameter.

    Returns:
        A tuple (vertices, faces) containing the remeshed mesh.
    """
    import alphashape

    with silence_stdio():
        alpha_shape = alphashape.alphashape(vertices, alpha)
    return np.array(alpha_shape.vertices), np.array(alpha_shape.faces, dtype=np.int32)


def remesh_quadratic(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_reduction: float = 0.5,
    target_count: int | None = None,
    **kwargs: Any,
):
    """Remesh a 3D triangular surface mesh using fast quadratic mesh simplification.

    https://github.com/pyvista/fast-simplification

    Args:
        vertices: A numpy array of shape (N, 3) containing the vertex positions.
        faces: A numpy array of shape (M, 3) containing the vertex indices of the faces.
        target_reduction: The target reduction factor for the number of faces (0.0 to 1.0).
        **kwargs: Additional keyword arguments for the remeshing algorithm.

    Returns:
        A tuple (vertices, faces) containing the remeshed mesh.
    """
    from fast_simplification import simplify

    return simplify(vertices, faces, target_reduction=target_reduction, target_count=target_count, **kwargs)


def _degenerate_hull_point(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a degenerate hull for a 0-dimensional point cloud (all vertices coincident).

    Emits three coincident vertices and two opposite-winding triangles so that
    downstream code that expects a closed triangle mesh still works.
    """
    verts = np.tile(p.astype(np.float32), (3, 1))
    faces = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int32)
    return verts, faces


def _degenerate_hull_line(
    vertices: np.ndarray, direction: np.ndarray, centre: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build a degenerate hull for a 1-dimensional (collinear) point cloud.

    Emits the two extreme points along ``direction`` plus their midpoint as a
    third vertex, with two opposite-winding triangles forming a zero-area sliver.
    """
    t = (vertices - centre) @ direction
    i_min = int(np.argmin(t))
    i_max = int(np.argmax(t))
    a = vertices[i_min].astype(np.float32)
    b = vertices[i_max].astype(np.float32)
    mid = (0.5 * (a + b)).astype(np.float32)
    verts = np.stack([a, b, mid], axis=0)
    faces = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int32)
    return verts, faces


def _convex_hull_2d_indices(points2d: np.ndarray) -> np.ndarray:
    """Return indices of the 2D convex hull of ``points2d`` in CCW order.

    Uses ``scipy.spatial.ConvexHull`` in 2D, which handles collinear / near-flat
    inputs gracefully. Falls back to a monotone-chain implementation if SciPy's
    Qhull still rejects the input.
    """
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = ConvexHull(points2d, qhull_options="Qt")
        # ConvexHull.vertices in 2D are already ordered CCW.
        return hull.vertices.astype(np.int32)
    except QhullError:
        pass

    # Monotone chain fallback (Andrew's algorithm).
    n = points2d.shape[0]
    order = np.lexsort((points2d[:, 1], points2d[:, 0]))
    sorted_pts = points2d[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[int] = []
    for i in range(n):
        while len(lower) >= 2 and cross(sorted_pts[lower[-2]], sorted_pts[lower[-1]], sorted_pts[i]) <= 0:
            lower.pop()
        lower.append(i)
    upper: list[int] = []
    for i in range(n - 1, -1, -1):
        while len(upper) >= 2 and cross(sorted_pts[upper[-2]], sorted_pts[upper[-1]], sorted_pts[i]) <= 0:
            upper.pop()
        upper.append(i)
    chain = lower[:-1] + upper[:-1]
    return order[np.array(chain, dtype=np.int32)]


def remesh_convex_hull(vertices: np.ndarray, maxhullvert: int = 0, eps: float = 1e-6):
    """Compute the convex hull of a set of 3D points and return the vertices and faces of the convex hull mesh.

    Uses ``scipy.spatial.ConvexHull`` to compute the convex hull. Degenerate point
    clouds (coincident, collinear, or coplanar) are detected up front via an SVD
    of the centered points and handled without invoking Qhull's full 3D simplex
    construction, which would otherwise raise
    ``QH6154 Qhull precision error: Initial simplex is flat``.

    Args:
        vertices: A numpy array of shape (N, 3) containing the vertex positions.
        maxhullvert: The maximum number of vertices for the convex hull. If 0, no limit is applied.
        eps: Relative threshold used to classify a point cloud as coincident,
            collinear, or coplanar. A singular value is considered zero if it is
            smaller than ``eps`` times the largest singular value (or ``eps``
            itself in absolute terms for the zero-extent case).

    Returns:
        A tuple (verts, faces) where:

        - verts: A numpy array of shape (M, 3) containing the vertex positions of the convex hull.
        - faces: A numpy array of shape (K, 3) containing the vertex indices of the triangular faces of the convex hull.

    Raises:
        ValueError: If ``vertices`` is empty. Empty input has no geometric
            interpretation; the caller must decide whether to skip the hull
            computation or supply a fallback rather than having this function
            fabricate a point at the origin.

    Guarantees:
        - Never raises on non-empty degenerate input; always returns a
          well-formed ``(verts, faces)`` pair with ``M >= 3`` and ``K >= 2``.
        - ``verts`` is always a subset of the true convex hull's vertex set.
        - For full-rank (rank-3) inputs, the output is a closed 3D convex hull
          with outward-facing triangle windings, including hulls capped by
          ``maxhullvert``.

    Degenerate outputs (rank < 3):
        - **Coplanar (rank 2):** a flat, zero-volume triangle soup covering the
          planar convex hull. The 2D hull is fan-triangulated and each triangle
          is emitted twice with opposite windings so the mesh is double-sided.
          Callers that expect each face to appear exactly once will see twice
          the triangle count compared to a hypothetical single-sided flat hull.
        - **Collinear (rank 1):** the two extrema along the principal direction
          plus their midpoint, as two zero-area triangles with opposite windings.
        - **Coincident (rank 0):** three copies of the single point with two
          opposite-winding triangles.
        - In all degenerate cases the resulting mesh has zero 3D volume, so
          ``compute_inertia_mesh`` (and anything else that integrates over the
          interior) will return zero mass / volume / inertia. Callers that
          require a nonzero-volume collider must guard for this themselves.
        - The rank thresholds are relative (``s[i] <= eps * s[0]``), so highly
          anisotropic but technically 3D inputs (e.g. a slab 1e-7 wide next to
          1 m) are treated as flat. This matches Qhull's behavior (it would
          fail on such input anyway) and is almost always the desired behavior
          for a collision collider, but it does mean near-flat 3D hulls are
          silently flattened.
        - ``maxhullvert`` in the planar branch is implemented by uniformly
          decimating the 2D boundary loop; the specific retained vertices may
          differ from what a 3D ``TAn`` pass would have selected (which is
          unavoidable, since Qhull cannot answer the 3D question for flat input).
        - As a last-resort safety net, the full-3D branch retries with Qhull's
          ``QJ`` (joggle) option if the initial call raises. Qhull computes
          the hull of the perturbed input, but the returned ``verts`` are
          indexed back into the original ``vertices`` so the output remains
          a strict subset of the caller's input (any connectivity error of
          order ~1e-11 from the joggle is absorbed into the face topology).

    Warnings:
        Rank-0/1/2 degenerate branches emit a ``UserWarning`` describing the
        detected degeneracy so that callers (e.g. :meth:`Mesh.convex_hull`,
        :meth:`PointCloud.as_mesh`, :func:`remesh`) don't silently end up
        with a zero-volume, zero-mass collider. Filter with
        ``warnings.filterwarnings("ignore", message="remesh_convex_hull: ...")``
        if the caller has already validated the input.
    """

    from scipy.spatial import ConvexHull, QhullError

    vertices = np.asarray(vertices, dtype=np.float64)

    # Empty input has no geometric interpretation: fabricating a point at the
    # origin would silently inject phantom geometry into the simulation. Let
    # the caller decide whether to skip or supply a fallback.
    if vertices.shape[0] == 0:
        raise ValueError("remesh_convex_hull requires at least one input vertex; got an empty array.")

    def _warn_degenerate(rank: str) -> None:
        # Warn so callers (Mesh.convex_hull, PointCloud.as_mesh, remesh, ...)
        # don't silently end up with a zero-volume, zero-mass collider.
        warnings.warn(
            f"remesh_convex_hull: input point cloud is {rank}; returning a "
            "zero-volume fallback mesh. Downstream inertia computations will "
            "produce zero mass / COM / inertia.",
            NewtonWarning,
            stacklevel=2,
        )

    if vertices.shape[0] == 1:
        _warn_degenerate("a single point (rank 0)")
        return _degenerate_hull_point(vertices[0])

    # Classify dimensionality via SVD of the centred point cloud.
    centre = vertices.mean(axis=0)
    centred = vertices - centre
    # ``full_matrices=False`` gives vh of shape (3, 3); singular values sorted descending.
    _, s, vh = np.linalg.svd(centred, full_matrices=False)
    s0 = float(s[0]) if s.size > 0 else 0.0
    s1 = float(s[1]) if s.size > 1 else 0.0
    s2 = float(s[2]) if s.size > 2 else 0.0
    scale = max(s0, eps)

    # Rank 0: all points coincident.
    if s0 <= eps:
        _warn_degenerate("coincident (rank 0)")
        return _degenerate_hull_point(centre)

    # Rank 1: collinear.
    if s1 <= eps * scale:
        _warn_degenerate("collinear (rank 1)")
        direction = vh[0]
        return _degenerate_hull_line(vertices, direction, centre)

    # Rank 2: coplanar. Project onto the two largest principal axes, run a 2D
    # convex hull, fan-triangulate, and emit each triangle twice with opposite
    # winding so the flat hull is double-sided.
    if s2 <= eps * scale:
        _warn_degenerate("coplanar (rank 2)")
        axis_u = vh[0]
        axis_v = vh[1]
        points2d = np.stack([centred @ axis_u, centred @ axis_v], axis=1)

        hull_idx = _convex_hull_2d_indices(points2d)
        if hull_idx.size < 3:
            # Should not happen once rank >= 2, but guard anyway.
            if hull_idx.size == 2:
                direction = vh[0]
                return _degenerate_hull_line(vertices, direction, centre)
            return _degenerate_hull_point(centre)

        if maxhullvert > 0 and hull_idx.size > maxhullvert:
            # Uniformly decimate the boundary loop to respect the vertex budget.
            sel = np.linspace(0, hull_idx.size, num=maxhullvert, endpoint=False).astype(np.int32)
            hull_idx = hull_idx[sel]

        verts = vertices[hull_idx].astype(np.float32)
        m = verts.shape[0]
        # Fan triangulation from vertex 0; each triangle emitted twice (CW + CCW).
        faces_ccw = np.stack(
            [
                np.zeros(m - 2, dtype=np.int32),
                np.arange(1, m - 1, dtype=np.int32),
                np.arange(2, m, dtype=np.int32),
            ],
            axis=1,
        )
        faces_cw = faces_ccw[:, [0, 2, 1]]
        faces = np.concatenate([faces_ccw, faces_cw], axis=0)
        return verts, faces

    # General (full 3D) case.
    qhull_options = "Qt"
    if maxhullvert > 0:
        # qhull "TA" actually means "number of vertices added after the initial simplex"
        # from mujoco's user_mesh.cc
        qhull_options += f" TA{maxhullvert - 4}"
    try:
        hull = ConvexHull(vertices, qhull_options=qhull_options)
    except QhullError:
        # Retry with joggled input as a last resort before giving up on 3D.
        # QJ perturbs coordinates in-place (~1e-11); it does not reorder or
        # drop points, so hull.simplices indices still refer to the same rows
        # of the original input array. We intentionally pull coordinates from
        # `vertices` rather than `hull.points` below so the returned verts
        # remain a strict subset of the caller's input (preserving the
        # docstring invariant).
        hull = ConvexHull(vertices, qhull_options=qhull_options + " QJ")
    # Index into the original (un-joggled) input so that verts is always a
    # subset of the caller's vertices, even through the QJ retry path.
    verts = vertices.astype(np.float32)
    faces = hull.simplices.astype(np.int32)

    # Qhull leaves simplex winding arbitrary; flip faces whose normal opposes their facet's outward normal.
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]

    # trim vertices to only those that are used in the faces
    unique_verts, faces_flat = np.unique(faces, return_inverse=True)
    verts = verts[unique_verts]
    faces = faces_flat.reshape(faces.shape).astype(np.int32)

    return verts, faces


RemeshingMethod = Literal["ftetwild", "alphashape", "quadratic", "convex_hull", "poisson", "simplify"]


def remesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    method: RemeshingMethod = "quadratic",
    visualize: bool = False,
    **remeshing_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remeshes a 3D triangular surface mesh using the specified method.

    Args:
        vertices: A numpy array of shape (N, 3) containing the vertex positions.
        faces: A numpy array of shape (M, 3) containing the vertex indices of the faces.
        method: The remeshing method to use. One of "ftetwild", "quadratic", "convex_hull",
            "alphashape", "poisson", or "simplify". "simplify" needs no optional dependencies and
            takes ``max_distance`` and ``bound``; see :func:`newton.utils.remesh_mesh`.
        visualize: Whether to render the input and output meshes using matplotlib.
        **remeshing_kwargs: Additional keyword arguments passed to the remeshing function.

    Returns:
        A tuple (vertices, faces) containing the remeshed mesh.
    """
    if method == "ftetwild":
        new_vertices, new_faces = remesh_ftetwild(vertices, faces, **remeshing_kwargs)
    elif method == "alphashape":
        new_vertices, new_faces = remesh_alphashape(vertices, **remeshing_kwargs)
    elif method == "quadratic":
        new_vertices, new_faces = remesh_quadratic(vertices, faces, **remeshing_kwargs)
    elif method == "convex_hull":
        new_vertices, new_faces = remesh_convex_hull(vertices, **remeshing_kwargs)
    elif method == "poisson":
        from newton._src.geometry.remesh import remesh_poisson  # noqa: PLC0415

        new_vertices, new_faces = remesh_poisson(vertices, faces, **remeshing_kwargs)
    elif method == "simplify":
        from .mesh_simplify import remesh_simplify  # noqa: PLC0415

        new_vertices, new_faces = remesh_simplify(vertices, faces, **remeshing_kwargs)
    else:
        raise ValueError(f"Unknown remeshing method: {method}")

    if visualize:
        # side-by-side visualization of the input and output meshes
        visualize_meshes(
            [(vertices, faces), (new_vertices, new_faces)],
            titles=[
                f"Original ({len(vertices)} verts, {len(faces)} faces)",
                f"Remeshed ({len(new_vertices)} verts, {len(new_faces)} faces)",
            ],
        )
    return new_vertices, new_faces


def remesh_mesh(
    mesh: Mesh,
    method: RemeshingMethod = "quadratic",
    recompute_inertia: bool = False,
    inplace: bool = False,
    **remeshing_kwargs: Any,
) -> Mesh:
    """
    Remeshes a Mesh object using the specified remeshing method.

    Args:
        mesh: The mesh to be remeshed.
        method: The remeshing method to use.
            One of "ftetwild", "quadratic", "convex_hull", "alphashape", "poisson", or "simplify".
            Defaults to "quadratic".

            "simplify" reduces detailed meshes, such as robot visual meshes used for collision,
            with a guaranteed error instead of a target triangle count, and needs no optional
            dependencies. Its only required argument is ``max_distance``: edges are collapsed until
            no further collapse keeps the surface within that distance of the input. The
            two-sided (Hausdorff) distance is proved, not sampled: collapses that cannot be proved
            within it are rejected. Watertight, self-intersection-free input stays watertight, of
            the same genus, and free of self-intersections; boundary and non-manifold vertices are
            kept. Pass ``bound="outer"`` (or ``"inner"``) for a result whose enclosed volume
            contains (or is contained in) the input's, for example for conservative collision
            geometry. Both require closed input with outward-facing triangles; zero-thickness parts
            such as fins are only kept within ``max_distance``. Based on Gaschler et al., "The
            Bounding Mesh Algorithm" (2015). Runtime is seconds for meshes of 100k triangles, so
            apply it once when preparing assets.
        recompute_inertia: If True, recompute the mass, center of mass,
            and inertia tensor of the mesh after remeshing. Defaults to False.
        inplace: If True, modify the mesh in place. If False,
            return a new mesh instance with the remeshed geometry. Defaults to False.
        **remeshing_kwargs: Additional keyword arguments passed to the remeshing function.

    Returns:
        Mesh: The remeshed mesh. If `inplace` is True, returns the modified input mesh.

    Example:
        Preprocess a collision mesh once and store it, here in mesh units of meters:

        .. code-block:: python

            mesh = newton.Mesh.create_from_file("link.stl")
            collider = newton.utils.remesh_mesh(mesh, method="simplify", max_distance=1.0e-3, bound="outer")
            trimesh.Trimesh(collider.vertices, collider.indices.reshape(-1, 3)).export("link_collision.ply")

        Within a :class:`~newton.ModelBuilder`, use :meth:`~newton.ModelBuilder.approximate_meshes`
        with ``method="simplify"`` instead, which applies ``max_distance`` in world units.
    """
    if method == "convex_hull":
        remeshing_kwargs["maxhullvert"] = mesh.maxhullvert
    vertices, indices = remesh(mesh.vertices, mesh.indices.reshape(-1, 3), method=method, **remeshing_kwargs)
    if not inplace:
        mesh = mesh.copy(vertices=vertices, indices=indices, recompute_inertia=recompute_inertia)
    else:
        # the setters validate against each other: shrink the indices first, grow the vertices first
        if len(vertices) < len(mesh.vertices):
            mesh.indices = indices.flatten()
            mesh.vertices = vertices
        else:
            mesh.vertices = vertices
            mesh.indices = indices.flatten()
        if recompute_inertia:
            mesh.mass, mesh.com, mesh.inertia, _ = compute_inertia_mesh(1.0, vertices, indices, is_solid=mesh.is_solid)
    # per-vertex attributes of the input do not map to the new vertices
    mesh._normals = None
    mesh._uvs = None
    return mesh


def transform_points(points: np.ndarray, transform: wp.transform, scale: Vec3 | None = None) -> np.ndarray:
    if scale is not None:
        points = points * np.array(scale, dtype=np.float32)
    return points @ np.array(wp.quat_to_matrix(transform.q)).reshape(3, 3) + transform.p


@wp.kernel(enable_backward=False)
def get_total_kernel(
    counts: wp.array[int],
    prefix_sums: wp.array[int],
    num_elements: wp.array[int],
    max_elements: int,
    total: wp.array[int],
):
    """
    Get the total of an array of counts and prefix sums.
    """
    if num_elements[0] <= 0 or max_elements <= 0:
        total[0] = 0
        return

    # Clip to array bounds to avoid out-of-bounds access
    n = wp.min(num_elements[0], max_elements)
    final_idx = n - 1
    total[0] = prefix_sums[final_idx] + counts[final_idx]


# On CUDA each tile of ``block_dim * SCAN_ITEMS_PER_THREAD`` consecutive counts takes its offset
# from the tiles before it, so the scan is a single launch.
SCAN_ITEMS_PER_THREAD = 4
SCAN_BLOCK_DIM = 256
# A capacity that fits one tile of this block size scans without any look-back.
SCAN_SINGLE_TILE_BLOCK_DIM = 512
SCAN_BLOCKS_PER_SM = 8
# Above this capacity look-back reads fewer earlier tiles per pass, which contend less on their status words.
SCAN_WIDE_LOOKBACK_MAX_CAPACITY = 1 << 19
SCAN_NARROW_LOOKBACK = 64

# Tile status words in the scratch: the flag sits above a 32-bit tile value.
_SCAN_TILE_SUM = wp.constant(wp.int64(1 << 32))
_SCAN_TILE_PREFIX = wp.constant(wp.int64(2 << 32))


def _scan_block_dim(capacity: int) -> int:
    """Return the CUDA scan's block size for ``capacity`` counts."""
    if capacity <= SCAN_SINGLE_TILE_BLOCK_DIM * SCAN_ITEMS_PER_THREAD:
        return SCAN_SINGLE_TILE_BLOCK_DIM
    return SCAN_BLOCK_DIM


def _scan_tile_count(capacity: int) -> int:
    tile_size = _scan_block_dim(capacity) * SCAN_ITEMS_PER_THREAD
    return max((capacity + tile_size - 1) // tile_size, 1)


def _scan_scratch_size(capacity: int, device) -> int:
    """Return the ``int64`` scratch length :func:`scan_with_total` needs for ``capacity`` counts on ``device``."""
    if wp.get_device(device).is_cpu:
        return 1
    return _scan_tile_count(capacity) + 2


@wp.func
def _scan_active_count(num_elements: wp.array[int], max_elements: int) -> int:
    return wp.max(wp.min(num_elements[0], max_elements), 0)


@wp.func
def _scan_tile_value(status: wp.int64) -> int:
    return int(wp.int32(status & wp.int64(0xFFFFFFFF)))


@wp.func
def _scan_tile_status(flag: wp.int64, value: int) -> wp.int64:
    return flag | (wp.int64(value) & wp.int64(0xFFFFFFFF))


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__threadfence();
#endif
""")
def _scan_thread_fence(): ...


# Its own module, outside Warp's deterministic lowering: the integer scan is exact, and its atomics only hand out
# tiles and publish tile statuses.
@wp.kernel(
    enable_backward=False,
    module="unique",
    module_options={"deterministic": wp.DeterministicMode.NOT_GUARANTEED},
)
def _scan_tiles_kernel(
    counts: wp.array[int],
    num_elements: wp.array[int],
    max_elements: int,
    block_count: int,
    lookback: int,
    scratch: wp.array[wp.int64],
    prefix_sums: wp.array[int],
    total: wp.array[int],
):
    """Exclusively scan the active counts with decoupled look-back over the tiles.

    ``scratch`` holds a tile ticket, a finished-block count and one status word per tile; the
    last block to finish zeroes them for the next scan.
    """
    _block, t = wp.tid()
    block_dim = wp.block_dim()
    tile_size = block_dim * SCAN_ITEMS_PER_THREAD
    n = _scan_active_count(num_elements, max_elements)
    active_tiles = wp.max((n + tile_size - 1) // tile_size, 1)
    working = bool(True)
    while working:
        # Tiles are taken in the order blocks reach them, so a block only waits on running blocks.
        ticket = wp.int64(0)
        if t == 0:
            ticket = wp.atomic_add(scratch, 0, wp.int64(1))
        tile = int(wp.tile_extract(wp.tile(ticket), 0))
        working = tile < active_tiles
        if working:
            base = tile * tile_size + t * SCAN_ITEMS_PER_THREAD
            thread_sum = int(0)
            for i in range(SCAN_ITEMS_PER_THREAD):
                idx = base + i
                if idx < n:
                    thread_sum += counts[idx]
            thread_sums = wp.tile(thread_sum)
            running = wp.untile(wp.tile_scan_exclusive(thread_sums))
            tile_sum = wp.tile_extract(wp.tile_sum(thread_sums), 0)
            prefix = int(0)
            if tile == 0:
                if t == 0:
                    wp.atomic_exch(scratch, 2, _scan_tile_status(_SCAN_TILE_PREFIX, tile_sum))
            else:
                if t == 0:
                    wp.atomic_exch(scratch, 2 + tile, _scan_tile_status(_SCAN_TILE_SUM, tile_sum))
                # The first ``lookback`` threads each read one earlier tile's status; sum back to the nearest prefix.
                window_end = tile - 1
                searching = bool(True)
                while searching:
                    status = _SCAN_TILE_PREFIX
                    j = window_end - t
                    if t >= lookback:
                        status = _SCAN_TILE_SUM
                    elif j >= 0:
                        status = wp.atomic_add(scratch, 2 + j, wp.int64(0))
                        while status == wp.int64(0):
                            status = wp.atomic_add(scratch, 2 + j, wp.int64(0))
                    lane = block_dim
                    if status >= _SCAN_TILE_PREFIX:
                        lane = t
                    nearest = wp.tile_extract(wp.tile_min(wp.tile(lane)), 0)
                    value = int(0)
                    if t <= nearest:
                        value = _scan_tile_value(status)
                    prefix += wp.tile_extract(wp.tile_sum(wp.tile(value)), 0)
                    searching = nearest >= lookback
                    window_end -= lookback
                if t == 0:
                    wp.atomic_exch(scratch, 2 + tile, _scan_tile_status(_SCAN_TILE_PREFIX, prefix + tile_sum))
            running += prefix
            for i in range(SCAN_ITEMS_PER_THREAD):
                idx = base + i
                if idx < n:
                    prefix_sums[idx] = running
                    running += counts[idx]
            if t == 0 and tile == active_tiles - 1:
                total[0] = prefix + tile_sum
            # The blocks' first tickets cover every tile when there are no more tiles than blocks.
            working = active_tiles > block_count
    finished = wp.int64(0)
    if t == 0:
        # Fenced so this block's tickets and statuses land before the last block zeroes them.
        _scan_thread_fence()
        finished = wp.atomic_add(scratch, 1, wp.int64(1))
        _scan_thread_fence()
    if int(wp.tile_extract(wp.tile(finished), 0)) == block_count - 1:
        for k in range(t, active_tiles + 2, block_dim):
            scratch[k] = wp.int64(0)


@wp.kernel(enable_backward=False)
def _scan_serial_kernel(
    counts: wp.array[int],
    num_elements: wp.array[int],
    max_elements: int,
    prefix_sums: wp.array[int],
    total: wp.array[int],
):
    """Exclusively scan the active counts in order on one thread."""
    n = _scan_active_count(num_elements, max_elements)
    running = int(0)
    for i in range(n):
        prefix_sums[i] = running
        running += counts[i]
    total[0] = running


def scan_with_total(
    counts: wp.array[int],
    prefix_sums: wp.array[int],
    num_elements: wp.array[int],
    total: wp.array[int],
    scratch: wp.array[wp.int64] | None = None,
):
    """
    Computes an exclusive prefix sum and total of a counts array.

    Pass ``scratch`` (a zeroed ``int64`` array of at least ``_scan_scratch_size(counts.shape[0], device)``
    entries, allocated once by the caller) to read and write only the first ``num_elements[0]`` entries in
    one launch with no allocation, which any CUDA graph capture can record. Scans sharing a scratch must
    run one at a time; each leaves it zeroed. Without it the whole buffer is scanned with
    :func:`warp.utils.array_scan`.

    Args:
        counts: Input array of per-element counts.
        prefix_sums: Output array for exclusive prefix sums (same size as counts).
        num_elements: Single-element array containing the number of valid elements in counts.
        total: Single-element output array that will contain the sum of all counts.
        scratch: Optional scratch for the single-launch scan.
    """
    device = counts.device
    capacity = counts.shape[0]
    if scratch is None:
        wp.utils.array_scan(counts, prefix_sums, inclusive=False)
        wp.launch(
            get_total_kernel,
            dim=[1],
            inputs=[counts, prefix_sums, num_elements, capacity, total],
            device=device,
            record_tape=False,
        )
        return

    scratch_size = _scan_scratch_size(capacity, device)
    if scratch.shape[0] < scratch_size:
        raise ValueError(f"scan_with_total scratch needs at least {scratch_size} entries, got {scratch.shape[0]}")
    if device.is_cpu:
        wp.launch(
            _scan_serial_kernel,
            dim=1,
            inputs=[counts, num_elements, capacity],
            outputs=[prefix_sums, total],
            device=device,
            record_tape=False,
        )
        return
    # Blocks loop over tiles, so a sparse scan of a large capacity launches no more than this.
    block_count = min(_scan_tile_count(capacity), wp.get_device(device).sm_count * SCAN_BLOCKS_PER_SM)
    block_dim = _scan_block_dim(capacity)
    lookback = block_dim if capacity <= SCAN_WIDE_LOOKBACK_MAX_CAPACITY else SCAN_NARROW_LOOKBACK
    wp.launch_tiled(
        _scan_tiles_kernel,
        dim=(block_count,),
        inputs=[counts, num_elements, capacity, block_count, lookback, scratch],
        outputs=[prefix_sums, total],
        block_dim=block_dim,
        device=device,
        record_tape=False,
    )


__all__ = ["compute_shape_radius", "load_mesh", "visualize_meshes"]

# Module options for collision kernels: they select their own deterministic mechanism through the collision
# pipeline's ``deterministic`` argument, and Warp's deterministic lowering rejects some of them.
WARP_DETERMINISM_OFF = {"deterministic": wp.DeterministicMode.NOT_GUARANTEED}


def resolve_deterministic_mode(deterministic: wp.DeterministicMode | bool | None, owner: str) -> wp.DeterministicMode:
    """Resolve a collision ``deterministic`` argument to ``RUN_TO_RUN`` or ``NOT_GUARANTEED``.

    ``None`` inherits ``wp.config.deterministic``; a ``bool`` is deprecated. Collision
    detection supports at most ``RUN_TO_RUN``: an explicit ``GPU_TO_GPU`` raises and an
    inherited one warns and runs ``RUN_TO_RUN``.
    """
    # DeterministicMode is an IntEnum, so check bool first: RUN_TO_RUN == True.
    if isinstance(deterministic, bool):
        mode = wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED
        warn_deprecation(
            f"{owner}(deterministic={deterministic}) is deprecated in Newton 1.9; "
            f"pass deterministic=wp.DeterministicMode.{mode.name} instead."
        )
        return mode
    if deterministic is None:
        inherited = wp.config.deterministic
        if inherited == wp.DeterministicMode.GPU_TO_GPU:
            warnings.warn(
                f"wp.config.deterministic is GPU_TO_GPU; {owner} supports at most RUN_TO_RUN and runs that mode.",
                NewtonWarning,
                stacklevel=external_stacklevel(),
            )
            return wp.DeterministicMode.RUN_TO_RUN
        return inherited
    if not isinstance(deterministic, wp.DeterministicMode):
        raise TypeError(f"deterministic must be a warp.DeterministicMode or None, got {deterministic!r}")
    if deterministic == wp.DeterministicMode.GPU_TO_GPU:
        raise ValueError(f"{owner} supports deterministic=RUN_TO_RUN or NOT_GUARANTEED, not GPU_TO_GPU")
    return deterministic
