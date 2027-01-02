# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import base64
import os
import tempfile
import unittest
import warnings
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
import newton.examples
from newton._src.geometry.types import GeoType
from newton._src.utils.import_urdf import _resolve_urdf_uri
from newton._src.utils.import_urdf import parse_urdf as direct_parse_urdf
from newton._src.utils.mesh import load_meshes_from_file
from newton.tests.unittest_utils import assert_np_equal, requires

try:
    from resolve_robotics_uri_py import resolve_robotics_uri
except ImportError:
    resolve_robotics_uri = None

MESH_URDF = """
<robot name="mesh_test">
    <link name="base_link">
        <visual>
            <geometry>
                <mesh filename="{filename}" scale="1.0 1.0 1.0"/>
            </geometry>
            <origin xyz="1.0 2.0 3.0" rpy="0 0 0"/>
        </visual>
    </link>
</robot>
"""

MESH_OBJ = """
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 1.0 1.0 0.0
v 0.0 1.0 0.0
v 0.0 0.0 1.0
v 1.0 0.0 1.0
v 1.0 1.0 1.0
v 0.0 1.0 1.0

# Front face
f 1 2 3
f 1 3 4
# Back face
f 5 7 6
f 5 8 7
# Right face
f 2 6 7
f 2 7 3
# Left face
f 1 4 8
f 1 8 5
# Top face
f 4 3 7
f 4 7 8
# Bottom face
f 1 5 6
f 1 6 2
"""

TEXTURED_DAE = """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_effects>
    <effect id="mat-effect">
      <profile_COMMON>
        <newparam sid="tex-surface"><surface type="2D"><init_from>tex-image</init_from></surface></newparam>
        <newparam sid="tex-sampler"><sampler2D><source>tex-surface</source></sampler2D></newparam>
        <technique sid="common">
          <lambert><diffuse><texture texture="tex-sampler" texcoord="UVMap"/></diffuse></lambert>
        </technique>
      </profile_COMMON>
    </effect>
  </library_effects>
  <library_images>
    <image id="tex-image" name="tex-image"><init_from>texture.png</init_from></image>
  </library_images>
  <library_materials>
    <material id="mat" name="mat"><instance_effect url="#mat-effect"/></material>
  </library_materials>
  <library_geometries>
    <geometry id="tri-mesh" name="tri">
      <mesh>
        <source id="tri-positions">
          <float_array id="tri-positions-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common>
            <accessor source="#tri-positions-array" count="3" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="tri-normals">
          <float_array id="tri-normals-array" count="9">0 0 1 0 0 1 0 0 1</float_array>
          <technique_common>
            <accessor source="#tri-normals-array" count="3" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="tri-map">
          <float_array id="tri-map-array" count="6">0 0 1 0 0 1</float_array>
          <technique_common>
            <accessor source="#tri-map-array" count="3" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="tri-vertices"><input semantic="POSITION" source="#tri-positions"/></vertices>
        <triangles material="mat" count="1">
          <input semantic="VERTEX" source="#tri-vertices" offset="0"/>
          <input semantic="NORMAL" source="#tri-normals" offset="1"/>
          <input semantic="TEXCOORD" source="#tri-map" offset="2" set="0"/>
          <p>0 0 0 1 1 1 2 2 2</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene">
      <node id="tri">
        <instance_geometry url="#tri-mesh">
          <bind_material>
            <technique_common>
              <instance_material symbol="mat" target="#mat">
                <bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/>
              </instance_material>
            </technique_common>
          </bind_material>
        </instance_geometry>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""

TEXTURE_PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"

INERTIAL_URDF = """
<robot name="inertial_test">
    <link name="base_link">
        <inertial>
            <origin xyz="0 0 0" rpy="3 4 5"/>
            <mass value="1.0"/>
            <inertia ixx="1.0" ixy="0.0" ixz="0.0"
                     iyy="1.0" iyz="0.0"
                     izz="1.0"/>
        </inertial>
        <visual>
            <geometry>
                <capsule radius="0.5" length="1.0"/>
            </geometry>
            <origin xyz="1.0 2.0 3.0" rpy="1.5707963 0 0"/>
        </visual>
    </link>
</robot>
"""

SPHERE_URDF = """
<robot name="sphere_test">
    <link name="base_link">
        <visual>
            <geometry>
                <sphere radius="0.5"/>
            </geometry>
            <origin xyz="1.0 2.0 3.0" rpy="0 0 0"/>
        </visual>
    </link>
</robot>
"""

SELF_COLLISION_URDF = """
<robot name="self_collision_test">
    <link name="base_link">
        <collision>
            <geometry><sphere radius="0.5"/></geometry>
            <origin xyz="0 0 0" rpy="0 0 0"/>
        </collision>
    </link>
    <link name="far_link">
        <collision>
            <geometry><sphere radius="0.5"/></geometry>
            <origin xyz="1.0 0 0" rpy="0 0 0"/>
        </collision>
    </link>
</robot>
"""

JOINT_URDF = """
<robot name="joint_test">
<link name="base_link"/>
<link name="child_link"/>
<joint name="test_joint" type="revolute">
    <parent link="base_link"/>
    <child link="child_link"/>
    <origin xyz="0 1.0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.23" upper="3.45" effort="6.78"/>
</joint>
</robot>
"""

MASSLESS_FIXED_ROOT_URDF = """
<robot name="massless_fixed_root">
    <link name="base_link"/>
    <link name="chassis">
        <inertial>
            <mass value="2.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0"
                     iyy="0.1" iyz="0.0"
                     izz="0.1"/>
        </inertial>
        <collision>
            <geometry>
                <box size="1.0 1.0 1.0"/>
            </geometry>
        </collision>
    </link>
    <joint name="base_to_chassis" type="fixed">
        <parent link="base_link"/>
        <child link="chassis"/>
        <origin xyz="0 0 0" rpy="0 0 0"/>
    </joint>
</robot>
"""

MASSLESS_FIXED_ROOT_WITH_INTERNAL_FIXED_URDF = """
<robot name="massless_fixed_root_internal_fixed">
    <link name="base_link"/>
    <link name="chassis">
        <inertial>
            <mass value="2.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0"
                     iyy="0.1" iyz="0.0"
                     izz="0.1"/>
        </inertial>
        <collision>
            <geometry>
                <box size="1.0 1.0 1.0"/>
            </geometry>
        </collision>
    </link>
    <link name="sensor">
        <inertial>
            <mass value="0.1"/>
            <inertia ixx="0.01" ixy="0.0" ixz="0.0"
                     iyy="0.01" iyz="0.0"
                     izz="0.01"/>
        </inertial>
        <collision>
            <geometry>
                <sphere radius="0.1"/>
            </geometry>
        </collision>
    </link>
    <joint name="base_to_chassis" type="fixed">
        <parent link="base_link"/>
        <child link="chassis"/>
        <origin xyz="0 0 0" rpy="0 0 0"/>
    </joint>
    <joint name="chassis_to_sensor" type="fixed">
        <parent link="chassis"/>
        <child link="sensor"/>
        <origin xyz="0 0 0.6" rpy="0 0 0"/>
    </joint>
</robot>
"""

JOINT_TREE_URDF = """
<robot name="joint_tree_test">
<!-- Mixed ordering of links -->
<link name="grandchild_link_1b"/>
<link name="base_link"/>
<link name="child_link_1"/>
<link name="grandchild_link_2b"/>
<link name="grandchild_link_1a"/>
<link name="grandchild_link_2a"/>
<link name="child_link_2"/>

<!-- Level 1: Two joints from base_link -->
<joint name="joint_2" type="revolute">
<parent link="base_link"/>
<child link="child_link_2"/>
<origin xyz="1.0 0 0" rpy="0 0 0"/>
<axis xyz="0 0 1"/>
<limit lower="-1.23" upper="3.45"/>
</joint>

<joint name="joint_1" type="revolute">
<parent link="base_link"/>
<child link="child_link_1"/>
<origin xyz="0 1.0 0" rpy="0 0 0"/>
<axis xyz="0 0 1"/>
<limit lower="-1.23" upper="3.45"/>
</joint>

<!-- Level 2: Two joints from child_link_1 -->
<joint name="joint_1a" type="revolute">
<parent link="child_link_1"/>
<child link="grandchild_link_1a"/>
<origin xyz="0 0.5 0" rpy="0 0 0"/>
<axis xyz="0 0 1"/>
<limit lower="-1.23" upper="3.45"/>
</joint>

<joint name="joint_1b" type="revolute">
<parent link="child_link_1"/>
<child link="grandchild_link_1b"/>
<origin xyz="0.5 0 0" rpy="0 0 0"/>
<axis xyz="0 0 1"/>
<limit lower="-1.23" upper="3.45"/>
</joint>

<!-- Level 2: Two joints from child_link_2 -->
<joint name="joint_2b" type="revolute">
<parent link="child_link_2"/>
<child link="grandchild_link_2b"/>
<origin xyz="0.5 0 0" rpy="0 0 0"/>
<axis xyz="0 0 1"/>
<limit lower="-1.23" upper="3.45"/>
</joint>

<joint name="joint_2a" type="revolute">
<parent link="child_link_2"/>
<child link="grandchild_link_2a"/>
<origin xyz="0 0.5 0" rpy="0 0 0"/>
<axis xyz="0 0 1"/>
<limit lower="-1.23" upper="3.45"/>
</joint>
</robot>
"""


def parse_urdf(urdf: str, builder: newton.ModelBuilder, res_dir: dict[str, str] | None = None, **kwargs):
    """Parse the specified URDF file from a directory of files.
    urdf: URDF file to parse
    res_dir: dict[str, str]: (filename, content): extra resources files to include in the directory"""

    # Default to up_axis="Y" if not specified in kwargs
    if "up_axis" not in kwargs:
        kwargs["up_axis"] = "Y"

    if not res_dir:
        builder.add_urdf(urdf, **kwargs)
        return

    urdf_filename = "robot.urdf"
    # Create a temporary directory to store files
    res_dir = res_dir or {}
    with tempfile.TemporaryDirectory() as temp_dir:
        # Write all files to the temporary directory
        for filename, content in {urdf_filename: urdf, **res_dir}.items():
            file_path = Path(temp_dir) / filename
            with open(file_path, "w") as f:
                f.write(content)

        # Parse the URDF file
        urdf_path = Path(temp_dir) / urdf_filename
        builder.add_urdf(str(urdf_path), **kwargs)


class TestImportUrdfBasic(unittest.TestCase):
    def test_collision_visibility_is_scoped_to_entire_import(self):
        """URDF collider visibility must follow roles authored by the whole asset."""
        mixed_urdf = """
<robot name="mixed_visibility">
    <link name="visual_link">
        <visual><geometry><box size="1 1 1"/></geometry></visual>
    </link>
    <link name="collision_link">
        <collision><geometry><sphere radius="0.5"/></geometry></collision>
    </link>
    <joint name="fixed" type="fixed">
        <parent link="visual_link"/>
        <child link="collision_link"/>
    </joint>
</robot>
"""
        mixed_builder = newton.ModelBuilder()
        parse_urdf(mixed_urdf, mixed_builder)

        self.assertEqual(mixed_builder.shape_count, 2)
        visual_flags, collision_flags = mixed_builder.shape_flags
        self.assertTrue(visual_flags & newton.ShapeFlags.VISIBLE)
        self.assertFalse(visual_flags & newton.ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(collision_flags & newton.ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(collision_flags & newton.ShapeFlags.VISIBLE)

        collision_only_urdf = """
<robot name="collision_only">
    <link name="collision_link">
        <collision><geometry><sphere radius="0.5"/></geometry></collision>
    </link>
</robot>
"""
        collision_only_builder = newton.ModelBuilder()
        parse_urdf(collision_only_urdf, collision_only_builder)

        collision_only_flags = collision_only_builder.shape_flags[0]
        self.assertTrue(collision_only_flags & newton.ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(collision_only_flags & newton.ShapeFlags.VISIBLE)

    def test_sphere_urdf(self):
        # load a urdf containing a sphere with r=0.5 and pos=(1.0,2.0,3.0)
        builder = newton.ModelBuilder()
        parse_urdf(SPHERE_URDF, builder)

        assert builder.shape_count == 1
        assert builder.shape_type[0] == newton.GeoType.SPHERE
        assert builder.shape_scale[0][0] == 0.5
        assert_np_equal(builder.shape_transform[0][:], np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]))

    def test_visual_material_rgba_preserves_opacity(self):
        """Preserve the alpha channel from URDF visual materials."""
        urdf = """
        <robot name="rgba_test">
            <link name="base_link">
                <visual>
                    <geometry>
                        <sphere radius="0.5"/>
                    </geometry>
                    <material name="transparent_blue">
                        <color rgba="0.1 0.2 0.8 0.35"/>
                    </material>
                </visual>
            </link>
        </robot>
        """
        builder = newton.ModelBuilder()
        parse_urdf(urdf, builder)

        self.assertEqual(builder.shape_count, 1)
        np.testing.assert_allclose(builder.shape_color[0], [0.1, 0.2, 0.8], atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(builder.shape_opacity[0], 0.35, places=6)

    def test_visual_material_rgba_clamps_invalid_opacity(self):
        """Clamp invalid URDF visual alpha values with a warning."""
        urdf = """
        <robot name="rgba_test">
            <link name="base_link">
                <visual>
                    <geometry><sphere radius="0.5"/></geometry>
                    <material name="invalid_alpha"><color rgba="0.1 0.2 0.8 1.5"/></material>
                </visual>
            </link>
        </robot>
        """
        builder = newton.ModelBuilder()

        with self.assertWarnsRegex(UserWarning, "Clamping opacity"):
            parse_urdf(urdf, builder)

        self.assertEqual(builder.shape_count, 1)
        self.assertAlmostEqual(builder.shape_opacity[0], 1.0, places=6)

    @requires("trimesh")
    def test_mesh_urdf(self):
        # load a urdf containing a cube mesh with 8 verts and 12 faces
        for mesh_src in ("file", "http"):
            with self.subTest(mesh_src=mesh_src):
                builder = newton.ModelBuilder()
                if mesh_src == "file":
                    parse_urdf(MESH_URDF.format(filename="cube.obj"), builder, {"cube.obj": MESH_OBJ})
                else:

                    def mock_mesh_download(dst, _url: str):
                        dst.write(MESH_OBJ.encode("utf-8"))

                    with patch("newton._src.utils.import_urdf._download_file", side_effect=mock_mesh_download):
                        parse_urdf(MESH_URDF.format(filename="http://example.com/cube.obj"), builder)

                assert builder.shape_count == 1
                assert builder.shape_type[0] == newton.GeoType.MESH
                assert_np_equal(builder.shape_scale[0], np.array([1.0, 1.0, 1.0]))
                assert_np_equal(builder.shape_transform[0][:], np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]))
                assert builder.shape_source[0].vertices.shape[0] == 8
                assert builder.shape_source[0].indices.shape[0] == 3 * 12

    @requires("meshio", "trimesh")
    def test_gmsh_mesh_urdf(self):
        """Read meshio-only formats with meshio, not through trimesh's deprecated wrapper."""
        import meshio

        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        # A leading non-triangle block and a node that only it uses must not reach the surface mesh.
        mesh = meshio.Mesh(
            np.vstack([vertices, [[100.0, 0.0, 0.0]]]),
            [("tetra", np.array([[0, 1, 2, 4]])), ("triangle", faces[:2]), ("triangle", faces[2:])],
        )
        with tempfile.TemporaryDirectory() as directory:
            for file_format, binary in (("gmsh22", False), ("gmsh22", True), ("ansys", True), ("vtk", True)):
                path = Path(directory) / ("tetra.vtk" if file_format == "vtk" else "tetra.msh")
                with self.subTest(file_format=file_format, binary=binary):
                    meshio.write(path, mesh, file_format=file_format, binary=binary)
                    builder = newton.ModelBuilder()
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", DeprecationWarning)
                        parse_urdf(MESH_URDF.format(filename=path), builder)
                        loaded = [newton.Mesh.create_from_file(path, method=method) for method in (None, "meshio")]
                    for source in (builder.shape_source[0], *loaded):
                        np.testing.assert_array_equal(source.vertices, vertices)
                        np.testing.assert_array_equal(source.indices.reshape(-1, 3), faces)
            path.write_text("not a mesh")
            for load in (
                lambda: load_meshes_from_file(str(path), maxhullvert=64),
                lambda: newton.Mesh.create_from_file(path),
                lambda: newton.TetMesh.create_from_file(path),
            ):
                with self.assertRaises(ValueError):
                    load()

    @requires("trimesh")
    def test_obj_material_outside_mesh_directory(self):
        """Follow an MTL reference that leaves the mesh directory, which trimesh 5 ignores by default."""
        with tempfile.TemporaryDirectory() as directory:
            mesh_path = Path(directory) / "meshes" / "triangle.obj"
            mesh_path.parent.mkdir()
            mesh_path.write_text("mtllib ../paint.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl paint\nf 1 2 3\n")
            (Path(directory) / "paint.mtl").write_text("newmtl paint\nKd 0.2 0.4 0.6\n")
            (mesh,) = load_meshes_from_file(str(mesh_path), maxhullvert=64)
        np.testing.assert_allclose(mesh.color, (0.2, 0.4, 0.6), atol=1e-3)

    @requires("trimesh", "scipy")
    def test_mesh_scale_transforms_winding_and_normals(self):
        """Keep faces outward and normals exact under mirroring and nonuniform mesh scales."""
        import trimesh

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sphere.obj"
            trimesh.creation.icosphere(subdivisions=2).export(path)
            for scale in ((1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (-1.0, -1.0, 1.0), (1.0, 1.0, 3.0), (-2.0, 1.0, 0.5)):
                with self.subTest(scale=scale):
                    (mesh,) = load_meshes_from_file(str(path), scale=scale, maxhullvert=64)
                    points = np.asarray(mesh.vertices, dtype=np.float64)
                    triangles = points[mesh.indices.reshape(-1, 3)]
                    signed_volume = np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2]))
                    self.assertGreater(signed_volume.sum(), 0.0)
                    # the scaled unit sphere is an ellipsoid with outward normal p / scale**2
                    expected = points / np.square(scale)
                    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
                    cosines = np.einsum("ij,ij->i", np.asarray(mesh.normals, dtype=np.float64), expected)
                    self.assertGreater(cosines.min(), np.cos(np.radians(2.0)))

    @requires("trimesh", "scipy")
    def test_mesh_scale_extreme_magnitudes_keep_winding_and_normals(self):
        """Detect mirroring and normalize normals without float32 underflow or overflow at extreme scales."""
        import trimesh

        sphere = trimesh.creation.icosphere(subdivisions=1)
        for values in ((-1e-16, 1e-16, 1e-16), (1e-20, 1.0, 1.0), (-1e-20, 1.0, 1.0)):
            scale = np.array(values, dtype=np.float32)
            # stretch the source by 1 / |scale| so the scaled mesh is the unit sphere again; the authored
            # normals stay those of the unit sphere, so near-axis rows reach ~1e20 before normalization
            magnitude = np.abs(scale.astype(np.float64))
            authored = np.array(sphere.vertex_normals)
            loaded = trimesh.Trimesh(sphere.vertices / magnitude, sphere.faces, vertex_normals=authored, process=False)
            with self.subTest(scale=scale), patch("newton._src.utils.mesh._load_trimesh", return_value=loaded):
                (mesh,) = load_meshes_from_file("sphere.obj", scale=scale, maxhullvert=0)
                points = np.asarray(mesh.vertices, dtype=np.float64)
                triangles = points[mesh.indices.reshape(-1, 3)]
                signed_volume = np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2]))
                self.assertGreater(signed_volume.sum(), 0.0)
                expected = authored / scale.astype(np.float64)
                expected /= np.linalg.norm(expected, axis=1, keepdims=True)
                np.testing.assert_allclose(np.asarray(mesh.normals, dtype=np.float64), expected, atol=1e-5)

    @requires("trimesh", "scipy")
    def test_mesh_scale_recomputes_partially_invalid_normals(self):
        """Recompute normals when a loaded normal is non-finite instead of zeroing that row."""
        import trimesh

        sphere = trimesh.creation.icosphere(subdivisions=1)
        normals = np.array(sphere.vertex_normals)
        normals[0] = np.nan
        loaded = trimesh.Trimesh(sphere.vertices, sphere.faces, vertex_normals=normals, process=False)
        for scale in ((1.0, 1.0, 1.0), (2.0, 1.0, 1.0)):
            with self.subTest(scale=scale), patch("newton._src.utils.mesh._load_trimesh", return_value=loaded):
                (mesh,) = load_meshes_from_file("sphere.obj", scale=scale, maxhullvert=64)
                lengths = np.linalg.norm(np.asarray(mesh.normals, dtype=np.float64), axis=1)
                np.testing.assert_allclose(lengths, 1.0, atol=1e-5)

    @requires("trimesh", "collada")
    def test_empty_mesh_reports_filename(self):
        """Reject empty geometry before processing colors or material overrides."""
        files = {
            "empty.stl": bytes(84),
            "broken.dae": TEXTURED_DAE.replace(
                "<init_from>tex-image</init_from>", "<init_from>missing</init_from>"
            ).encode(),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, content in files.items():
                path = Path(tmpdir) / name
                path.write_bytes(content)
                for color in (None, (1.0, 0.0, 0.0)):
                    with self.subTest(file=name, color=color):
                        with self.assertRaisesRegex(ValueError, "contains no triangles") as error:
                            load_meshes_from_file(str(path), maxhullvert=0, override_color=color)
                        self.assertIn(str(path), str(error.exception))

    @requires("trimesh", "collada", "PIL")
    def test_dae_visual_texture_urdf(self):
        """Verify URDF visual meshes preserve Collada texture bindings."""
        urdf = """
<robot name="dae_texture_test">
    <link name="base_link">
        <visual>
            <geometry><mesh filename="triangle.dae"/></geometry>
        </visual>
    </link>
</robot>
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            (temp_path / "robot.urdf").write_text(urdf)
            (temp_path / "triangle.dae").write_text(TEXTURED_DAE)
            (temp_path / "texture.png").write_bytes(base64.b64decode(TEXTURE_PNG_BASE64))

            builder = newton.ModelBuilder()
            builder.add_urdf(str(temp_path / "robot.urdf"))

            self.assertEqual(builder.shape_count, 1)
            self.assertEqual(builder.shape_type[0], GeoType.MESH)
            mesh = builder.shape_source[0]
            self.assertIsNotNone(mesh.uvs)
            self.assertIsNotNone(mesh.texture)
            self.assertEqual(tuple(builder.shape_color[0]), (1.0, 1.0, 1.0))
            texture = newton.utils.load_texture(mesh.texture)
            self.assertIsNotNone(texture)
            np.testing.assert_array_equal(texture[0, 0, :3], np.array([255, 0, 0], dtype=np.uint8))

    @requires("trimesh", "collada")
    def test_dae_visual_texture_uri_preserved(self):
        """Verify URI-style Collada textures are not path-joined against the mesh directory."""
        urdf = """
<robot name="dae_texture_uri_test">
    <link name="base_link">
        <visual>
            <geometry><mesh filename="triangle_uri.dae"/></geometry>
        </visual>
    </link>
</robot>
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            texture_path = temp_path / "texture.png"
            texture_uri = texture_path.resolve().as_uri()
            dae_with_uri = TEXTURED_DAE.replace("texture.png", texture_uri)

            (temp_path / "robot.urdf").write_text(urdf)
            (temp_path / "triangle_uri.dae").write_text(dae_with_uri)
            texture_path.write_bytes(base64.b64decode(TEXTURE_PNG_BASE64))

            builder = newton.ModelBuilder()
            builder.add_urdf(str(temp_path / "robot.urdf"))

            self.assertEqual(builder.shape_count, 1)
            self.assertEqual(builder.shape_type[0], GeoType.MESH)
            mesh = builder.shape_source[0]
            self.assertIsNotNone(mesh.texture)
            self.assertEqual(mesh.texture, texture_uri)

    @requires("trimesh")
    def test_dae_pycollada_shape_deprecation_filtered(self):
        """Verify known pycollada NumPy deprecations do not fail strict warning runs."""

        def make_loader(message: str, module_name: str):
            def fake_load(filename, **kwargs):
                warnings.warn_explicit(
                    message=message,
                    category=DeprecationWarning,
                    filename=str(filename),
                    lineno=1,
                    module=module_name,
                )
                return SimpleNamespace(
                    vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
                    faces=np.array([[0, 1, 2]], dtype=np.int32),
                    vertex_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
                )

            return fake_load

        with tempfile.TemporaryDirectory() as temp_dir:
            dae_path = Path(temp_dir) / "triangle.dae"
            dae_path.write_text("<COLLADA/>")

            with warnings.catch_warnings():
                warnings.simplefilter("error", DeprecationWarning)
                with patch(
                    "trimesh.load",
                    side_effect=make_loader(
                        "Setting the shape on a NumPy array has been deprecated in NumPy 2.5.",
                        "collada.polylist",
                    ),
                ):
                    meshes = load_meshes_from_file(str(dae_path), maxhullvert=0)

            self.assertEqual(len(meshes), 1)

            with warnings.catch_warnings():
                warnings.simplefilter("error", DeprecationWarning)
                with patch(
                    "trimesh.load",
                    side_effect=make_loader("Different Collada deprecation", "collada.polylist"),
                ):
                    with self.assertRaises(DeprecationWarning):
                        load_meshes_from_file(str(dae_path), maxhullvert=0)

    def test_inertial_params_urdf(self):
        builder = newton.ModelBuilder()
        parse_urdf(INERTIAL_URDF, builder, ignore_inertial_definitions=False)

        assert builder.shape_type[0] == newton.GeoType.CAPSULE
        assert builder.shape_scale[0][0] == 0.5
        assert builder.shape_scale[0][1] == 0.5  # half height
        assert_np_equal(
            np.array(builder.shape_transform[0][:]), np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]), tol=1e-6
        )

        # Check inertial parameters
        assert_np_equal(builder.body_mass[0], np.array([1.0]))
        assert_np_equal(
            np.array(builder.body_inertia[0]), np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]), 1e-6
        )
        assert_np_equal(builder.body_com[0], np.array([0.0, 0.0, 0.0]))

    def test_cylinder_shapes_preserved(self):
        """Test that cylinder geometries are properly imported as cylinders, not capsules."""
        # Create URDF content with cylinder geometry
        urdf_content = """
<robot name="cylinder_test">
    <link name="base_link">
        <collision>
            <geometry>
                <cylinder radius="0.5" length="2.0"/>
            </geometry>
            <origin xyz="0 0 0" rpy="0 0 0"/>
        </collision>
        <visual>
            <geometry>
                <cylinder radius="0.5" length="2.0"/>
            </geometry>
            <origin xyz="0 0 0" rpy="0 0 0"/>
        </visual>
    </link>
    <link name="second_link">
        <collision>
            <geometry>
                <capsule radius="0.3" height="1.0"/>
            </geometry>
            <origin xyz="0 0 0" rpy="0 0 0"/>
        </collision>
    </link>
</robot>
"""

        builder = newton.ModelBuilder()
        builder.add_urdf(urdf_content)

        # Check shape types
        shape_types = list(builder.shape_type)

        # First shape should be cylinder (collision)
        self.assertEqual(shape_types[0], GeoType.CYLINDER)

        # Second shape should be cylinder (visual)
        self.assertEqual(shape_types[1], GeoType.CYLINDER)

        # Third shape should be capsule
        self.assertEqual(shape_types[2], GeoType.CAPSULE)

        # Check cylinder properties - radius and half_height
        # shape_scale stores (radius, half_height, 0) for cylinders
        shape_scale = builder.shape_scale[0]
        self.assertAlmostEqual(shape_scale[0], 0.5)  # radius
        self.assertAlmostEqual(shape_scale[1], 1.0)  # half_height (length/2)

    def test_capsule_length_attribute(self):
        """Capsules use URDF `length` (cylindrical section, excluding caps), falling back to `height`."""
        urdf_content = """
<robot name="capsule_length_test" version="1.1">
    <link name="length_only">
        <collision>
            <geometry>
                <capsule radius="0.05" length="0.25"/>
            </geometry>
        </collision>
    </link>
    <link name="height_only">
        <collision>
            <geometry>
                <capsule radius="0.05" height="2.0"/>
            </geometry>
        </collision>
    </link>
    <link name="length_precedence">
        <collision>
            <geometry>
                <capsule radius="0.05" length="0.25" height="2.0"/>
            </geometry>
        </collision>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        builder.add_urdf(urdf_content)

        self.assertEqual(builder.shape_type[0], GeoType.CAPSULE)
        self.assertAlmostEqual(builder.shape_scale[0][0], 0.05)
        self.assertAlmostEqual(builder.shape_scale[0][1], 0.125)
        # height fallback
        self.assertAlmostEqual(builder.shape_scale[1][1], 1.0)
        # length takes precedence over height
        self.assertAlmostEqual(builder.shape_scale[2][1], 0.125)

    def test_self_collision_filtering_parameterized(self):
        for self_collisions in [False, True]:
            with self.subTest(enable_self_collisions=self_collisions):
                builder = newton.ModelBuilder()
                parse_urdf(SELF_COLLISION_URDF, builder, enable_self_collisions=self_collisions)

                assert builder.shape_count == 2

                # Check if collision filtering is applied correctly based on self_collisions setting
                filter_pair = (0, 1)
                if self_collisions:
                    self.assertNotIn(filter_pair, builder.shape_collision_filter_pairs)
                else:
                    self.assertIn(filter_pair, builder.shape_collision_filter_pairs)

    def test_self_collision_filter_pairs_reference_only_colliding_shapes(self):
        urdf = """<?xml version="1.0"?>
        <robot name="visual_filter_test">
          <link name="link1">
            <collision><geometry><sphere radius="0.1"/></geometry></collision>
            <visual><geometry><sphere radius="0.1"/></geometry></visual>
          </link>
          <link name="link2">
            <collision><geometry><sphere radius="0.1"/></geometry></collision>
            <visual><geometry><sphere radius="0.1"/></geometry></visual>
          </link>
          <joint name="j1" type="revolute">
            <parent link="link1"/>
            <child link="link2"/>
            <axis xyz="0 0 1"/>
            <limit lower="-1" upper="1" effort="10" velocity="1"/>
          </joint>
        </robot>
        """
        builder = newton.ModelBuilder()
        builder.add_urdf(urdf, enable_self_collisions=False)

        colliding = {i for i in range(builder.shape_count) if builder.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES}
        self.assertEqual(len(colliding), 2)
        filter_pairs = set(builder.shape_collision_filter_pairs)
        self.assertIn(tuple(sorted(colliding)), filter_pairs)
        for pair in filter_pairs:
            self.assertLessEqual(set(pair), colliding)

    def test_revolute_joint_urdf(self):
        # Test a simple revolute joint with axis and limits
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_URDF, builder)

        # Check joint was created with correct properties
        assert builder.joint_count == 2  # base joint + revolute
        assert builder.joint_type[-1] == newton.JointType.REVOLUTE

        assert_np_equal(builder.joint_limit_lower[-1], np.array([-1.23]))
        assert_np_equal(builder.joint_limit_upper[-1], np.array([3.45]))
        assert_np_equal(builder.joint_axis[-1], np.array([0.0, 0.0, 1.0]))
        assert_np_equal(builder.joint_effort_limit[-1], np.array([6.78]))

        # A continuous joint ignores lower and upper but keeps the effort limit
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_URDF.replace('type="revolute"', 'type="continuous"'), builder)

        self.assertEqual(builder.joint_type[-1], newton.JointType.REVOLUTE)
        self.assertEqual(builder.joint_limit_lower[-1], builder.default_joint_cfg.limit_lower)
        self.assertEqual(builder.joint_limit_upper[-1], builder.default_joint_cfg.limit_upper)
        self.assertAlmostEqual(builder.joint_effort_limit[-1], 6.78)

    def test_floating_massless_fixed_root_default_preserves_topology(self):
        builder = newton.ModelBuilder()
        builder.add_urdf(MASSLESS_FIXED_ROOT_WITH_INTERNAL_FIXED_URDF, floating=True, up_axis="Z")

        self.assertEqual(builder.joint_count, 3)
        self.assertIn("massless_fixed_root_internal_fixed/floating_base", builder.joint_label)
        self.assertIn("massless_fixed_root_internal_fixed/base_to_chassis", builder.joint_label)
        self.assertIn("massless_fixed_root_internal_fixed/chassis_to_sensor", builder.joint_label)

        root_joint = builder.joint_label.index("massless_fixed_root_internal_fixed/floating_base")
        root_body = builder.joint_child[root_joint]
        self.assertEqual(builder.joint_type[root_joint], newton.JointType.FREE)
        self.assertEqual(builder.body_mass[root_body], 0.0)

    def test_floating_massless_fixed_root_urdf_opt_in_is_dynamic(self):
        dt = 1.0 / 60.0
        step_count = 5
        expected_drop = 0.5 * 9.81 * (step_count * dt) ** 2
        min_drop = 0.5 * expected_drop

        for urdf in [MASSLESS_FIXED_ROOT_URDF, MASSLESS_FIXED_ROOT_WITH_INTERNAL_FIXED_URDF]:
            with self.subTest(urdf=urdf.splitlines()[1].strip()):
                builder = newton.ModelBuilder()
                builder.add_urdf(urdf, floating=True, up_axis="Z", collapse_massless_fixed_root=True)

                self.assertEqual(builder.joint_type[0], newton.JointType.FREE)
                self.assertGreater(builder.body_mass[0], 0.0)

                model = builder.finalize()
                state_0 = model.state()
                state_1 = model.state()
                control = model.control()
                collision_pipeline = newton.CollisionPipeline(model)
                contacts = collision_pipeline.contacts()
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

                root_body = int(model.joint_child.numpy()[0])
                start_z = float(state_0.body_q.numpy()[root_body][2])

                solver = newton.solvers.SolverXPBD(model, iterations=2)
                for _ in range(step_count):
                    state_0.clear_forces()
                    solver.step(state_0, state_1, control, contacts, dt)
                    state_0, state_1 = state_1, state_0

                end_z = float(state_0.body_q.numpy()[root_body][2])
                self.assertGreaterEqual(start_z - end_z, min_drop)

    def test_floating_massless_fixed_root_opt_in_preserves_existing_fixed_joints(self):
        builder = newton.ModelBuilder()
        root = builder.add_link(mass=1.0, label="pre_root")
        child = builder.add_link(mass=1.0, label="pre_child")
        root_joint = builder.add_joint_fixed(parent=-1, child=root, label="pre_world_fixed")
        child_joint = builder.add_joint_fixed(parent=root, child=child, label="pre_child_fixed")
        builder.add_articulation([root_joint, child_joint], label="pre_articulation")

        builder.add_urdf(MASSLESS_FIXED_ROOT_URDF, floating=True, up_axis="Z", collapse_massless_fixed_root=True)

        self.assertEqual(builder.joint_count, 3)
        self.assertIn("pre_world_fixed", builder.joint_label)
        self.assertIn("pre_child_fixed", builder.joint_label)
        self.assertIn("massless_fixed_root/floating_base", builder.joint_label)
        self.assertNotIn("massless_fixed_root/base_to_chassis", builder.joint_label)

        self.assertEqual(builder.joint_type[builder.joint_label.index("pre_world_fixed")], newton.JointType.FIXED)
        self.assertEqual(builder.joint_type[builder.joint_label.index("pre_child_fixed")], newton.JointType.FIXED)
        self.assertEqual(
            builder.joint_type[builder.joint_label.index("massless_fixed_root/floating_base")],
            newton.JointType.FREE,
        )

    def test_floating_massless_fixed_root_opt_in_preserves_imported_internal_fixed_joints(self):
        builder = newton.ModelBuilder()
        builder.add_urdf(
            MASSLESS_FIXED_ROOT_WITH_INTERNAL_FIXED_URDF,
            floating=True,
            up_axis="Z",
            collapse_massless_fixed_root=True,
        )

        self.assertEqual(builder.joint_count, 2)
        self.assertIn("massless_fixed_root_internal_fixed/floating_base", builder.joint_label)
        self.assertNotIn("massless_fixed_root_internal_fixed/base_to_chassis", builder.joint_label)
        self.assertIn("massless_fixed_root_internal_fixed/chassis_to_sensor", builder.joint_label)

        self.assertGreater(builder.body_mass[0], 0.0)
        self.assertEqual(
            builder.joint_type[builder.joint_label.index("massless_fixed_root_internal_fixed/floating_base")],
            newton.JointType.FREE,
        )
        self.assertEqual(
            builder.joint_type[builder.joint_label.index("massless_fixed_root_internal_fixed/chassis_to_sensor")],
            newton.JointType.FIXED,
        )

    def test_cartpole_urdf(self):
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.ke = 123.0
        builder.default_shape_cfg.kd = 456.0
        builder.default_shape_cfg.mu = 789.0
        builder.default_joint_cfg.armature = 42.0
        urdf_filename = newton.examples.get_asset("cartpole.urdf")
        builder.add_urdf(
            urdf_filename,
            floating=False,
        )
        self.assertTrue(all(np.array(builder.shape_material_ke) == 123.0))
        self.assertTrue(all(np.array(builder.shape_material_kd) == 456.0))
        self.assertTrue(all(np.array(builder.shape_material_mu) == 789.0))
        self.assertTrue(all(np.array(builder.joint_armature) == 42.0))
        assert builder.body_count == 4

    def test_joint_ordering_original(self):
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_TREE_URDF, builder, bodies_follow_joint_ordering=False, joint_ordering=None)
        assert builder.body_count == 7
        assert builder.joint_count == 7
        assert builder.body_label == [
            "joint_tree_test/grandchild_link_1b",
            "joint_tree_test/base_link",
            "joint_tree_test/child_link_1",
            "joint_tree_test/grandchild_link_2b",
            "joint_tree_test/grandchild_link_1a",
            "joint_tree_test/grandchild_link_2a",
            "joint_tree_test/child_link_2",
        ]
        assert builder.joint_label == [
            "joint_tree_test/fixed_base",
            "joint_tree_test/joint_2",
            "joint_tree_test/joint_1",
            "joint_tree_test/joint_1a",
            "joint_tree_test/joint_1b",
            "joint_tree_test/joint_2b",
            "joint_tree_test/joint_2a",
        ]

    def test_joint_ordering_dfs(self):
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_TREE_URDF, builder, bodies_follow_joint_ordering=False, joint_ordering="dfs")
        assert builder.body_count == 7
        assert builder.joint_count == 7
        assert builder.body_label == [
            "joint_tree_test/grandchild_link_1b",
            "joint_tree_test/base_link",
            "joint_tree_test/child_link_1",
            "joint_tree_test/grandchild_link_2b",
            "joint_tree_test/grandchild_link_1a",
            "joint_tree_test/grandchild_link_2a",
            "joint_tree_test/child_link_2",
        ]
        assert builder.joint_label == [
            "joint_tree_test/fixed_base",
            "joint_tree_test/joint_2",
            "joint_tree_test/joint_2b",
            "joint_tree_test/joint_2a",
            "joint_tree_test/joint_1",
            "joint_tree_test/joint_1a",
            "joint_tree_test/joint_1b",
        ]

    def test_joint_ordering_bfs(self):
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_TREE_URDF, builder, bodies_follow_joint_ordering=False, joint_ordering="bfs")
        assert builder.body_count == 7
        assert builder.joint_count == 7
        assert builder.body_label == [
            "joint_tree_test/grandchild_link_1b",
            "joint_tree_test/base_link",
            "joint_tree_test/child_link_1",
            "joint_tree_test/grandchild_link_2b",
            "joint_tree_test/grandchild_link_1a",
            "joint_tree_test/grandchild_link_2a",
            "joint_tree_test/child_link_2",
        ]
        assert builder.joint_label == [
            "joint_tree_test/fixed_base",
            "joint_tree_test/joint_2",
            "joint_tree_test/joint_1",
            "joint_tree_test/joint_2b",
            "joint_tree_test/joint_2a",
            "joint_tree_test/joint_1a",
            "joint_tree_test/joint_1b",
        ]

    def test_joint_body_ordering_original(self):
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_TREE_URDF, builder, bodies_follow_joint_ordering=True, joint_ordering=None)
        assert builder.body_count == 7
        assert builder.joint_count == 7
        assert builder.body_label == [
            "joint_tree_test/base_link",
            "joint_tree_test/child_link_2",
            "joint_tree_test/child_link_1",
            "joint_tree_test/grandchild_link_1a",
            "joint_tree_test/grandchild_link_1b",
            "joint_tree_test/grandchild_link_2b",
            "joint_tree_test/grandchild_link_2a",
        ]
        assert builder.joint_label == [
            "joint_tree_test/fixed_base",
            "joint_tree_test/joint_2",
            "joint_tree_test/joint_1",
            "joint_tree_test/joint_1a",
            "joint_tree_test/joint_1b",
            "joint_tree_test/joint_2b",
            "joint_tree_test/joint_2a",
        ]

    def test_joint_body_ordering_dfs(self):
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_TREE_URDF, builder, bodies_follow_joint_ordering=True, joint_ordering="dfs")
        assert builder.body_count == 7
        assert builder.joint_count == 7
        assert builder.body_label == [
            "joint_tree_test/base_link",
            "joint_tree_test/child_link_2",
            "joint_tree_test/grandchild_link_2b",
            "joint_tree_test/grandchild_link_2a",
            "joint_tree_test/child_link_1",
            "joint_tree_test/grandchild_link_1a",
            "joint_tree_test/grandchild_link_1b",
        ]
        assert builder.joint_label == [
            "joint_tree_test/fixed_base",
            "joint_tree_test/joint_2",
            "joint_tree_test/joint_2b",
            "joint_tree_test/joint_2a",
            "joint_tree_test/joint_1",
            "joint_tree_test/joint_1a",
            "joint_tree_test/joint_1b",
        ]

    def test_joint_body_ordering_bfs(self):
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_TREE_URDF, builder, bodies_follow_joint_ordering=True, joint_ordering="bfs")
        assert builder.body_count == 7
        assert builder.joint_count == 7
        assert builder.body_label == [
            "joint_tree_test/base_link",
            "joint_tree_test/child_link_2",
            "joint_tree_test/child_link_1",
            "joint_tree_test/grandchild_link_2b",
            "joint_tree_test/grandchild_link_2a",
            "joint_tree_test/grandchild_link_1a",
            "joint_tree_test/grandchild_link_1b",
        ]
        assert builder.joint_label == [
            "joint_tree_test/fixed_base",
            "joint_tree_test/joint_2",
            "joint_tree_test/joint_1",
            "joint_tree_test/joint_2b",
            "joint_tree_test/joint_2a",
            "joint_tree_test/joint_1a",
            "joint_tree_test/joint_1b",
        ]

    def test_xform_with_floating_false(self):
        """Test that xform parameter is respected when floating=False"""

        # Create a simple URDF with a link (no position/orientation in URDF for root link)
        urdf_content = """<?xml version="1.0" encoding="utf-8"?>
<robot name="test_xform">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <geometry>
                <sphere radius="0.1"/>
            </geometry>
        </visual>
    </link>
</robot>
"""
        # Create a non-identity transform to apply
        xform_pos = wp.vec3(5.0, 10.0, 15.0)
        xform_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 4.0)  # 45 degree rotation around Z
        xform = wp.transform(xform_pos, xform_quat)

        # Parse with floating=False and the xform
        # Use up_axis="Z" to match builder default and avoid axis transformation
        builder = newton.ModelBuilder()
        parse_urdf(urdf_content, builder, floating=False, xform=xform, up_axis="Z")
        model = builder.finalize()

        # Verify the model has a fixed joint
        self.assertEqual(model.joint_count, 1)
        joint_type = model.joint_type.numpy()[0]
        self.assertEqual(joint_type, newton.JointType.FIXED)

        # Verify the fixed joint has the correct parent_xform
        # In URDF, the xform is applied directly to the root body (no local transform)
        joint_X_p = model.joint_X_p.numpy()[0]

        # Expected transform is just xform (URDF root links don't have position/orientation)
        expected_xform = xform

        # Check position
        np.testing.assert_allclose(
            joint_X_p[:3],
            [expected_xform.p[0], expected_xform.p[1], expected_xform.p[2]],
            rtol=1e-5,
            atol=1e-5,
            err_msg="Fixed joint parent_xform position does not match expected xform",
        )

        # Check quaternion (note: quaternions can be negated and still represent the same rotation)
        expected_quat = np.array([expected_xform.q[0], expected_xform.q[1], expected_xform.q[2], expected_xform.q[3]])
        actual_quat = joint_X_p[3:7]

        # Check if quaternions match (accounting for q and -q representing the same rotation)
        quat_match = np.allclose(actual_quat, expected_quat, rtol=1e-5, atol=1e-5) or np.allclose(
            actual_quat, -expected_quat, rtol=1e-5, atol=1e-5
        )
        self.assertTrue(
            quat_match,
            f"Fixed joint parent_xform quaternion does not match expected xform.\n"
            f"Expected: {expected_quat}\nActual: {actual_quat}",
        )

        # Verify body_q after eval_fk also matches the expected transform
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()[0]
        np.testing.assert_allclose(
            body_q[:3],
            [expected_xform.p[0], expected_xform.p[1], expected_xform.p[2]],
            rtol=1e-5,
            atol=1e-5,
            err_msg="Body position after eval_fk does not match expected xform",
        )

        # Check body quaternion
        body_quat = body_q[3:7]
        quat_match = np.allclose(body_quat, expected_quat, rtol=1e-5, atol=1e-5) or np.allclose(
            body_quat, -expected_quat, rtol=1e-5, atol=1e-5
        )
        self.assertTrue(
            quat_match,
            f"Body quaternion after eval_fk does not match expected xform.\n"
            f"Expected: {expected_quat}\nActual: {body_quat}",
        )


class TestImportUrdfBaseJoints(unittest.TestCase):
    def test_floating_true_creates_free_joint(self):
        """Test that floating=True creates a free joint for the root body."""
        urdf_content = """<?xml version="1.0" encoding="utf-8"?>
<robot name="test_floating">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <geometry><sphere radius="0.1"/></geometry>
        </visual>
    </link>
</robot>
"""
        xform = wp.transform(wp.vec3(1.0, -2.0, 3.0), wp.quat_rpy(0.2, -0.3, 0.4))
        builder = newton.ModelBuilder()
        parse_urdf(urdf_content, builder, floating=True, xform=xform, up_axis="Z")
        model = builder.finalize()

        # Verify the model has a free joint
        self.assertEqual(model.joint_count, 1)
        joint_type = model.joint_type.numpy()[0]
        self.assertEqual(joint_type, newton.JointType.FREE)
        self.assertEqual(builder.joint_label[0], "test_floating/floating_base")

        assert_np_equal(model.joint_q.numpy(), np.array(xform), tol=1.0e-6)
        assert_np_equal(model.control().joint_target_q.numpy(), np.array(xform), tol=1.0e-6)

    def test_floating_false_creates_fixed_joint(self):
        """Test that floating=False creates a fixed joint for the root body."""
        urdf_content = """<?xml version="1.0" encoding="utf-8"?>
<robot name="test_fixed">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <geometry><sphere radius="0.1"/></geometry>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(urdf_content, builder, floating=False, up_axis="Z")
        model = builder.finalize()

        # Verify the model has a fixed joint
        self.assertEqual(model.joint_count, 1)
        joint_type = model.joint_type.numpy()[0]
        self.assertEqual(joint_type, newton.JointType.FIXED)

    def test_base_joint_dict_creates_d6_joint(self):
        """Test that base_joint dict with linear and angular axes creates a D6 joint."""
        urdf_content = """<?xml version="1.0" encoding="utf-8"?>
<robot name="test_base_joint_dict">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <geometry><sphere radius="0.1"/></geometry>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(
            urdf_content,
            builder,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                ],
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])],
            },
            up_axis="Z",
        )
        model = builder.finalize()

        # Verify the model has a D6 joint
        self.assertEqual(model.joint_count, 1)
        joint_type = model.joint_type.numpy()[0]
        self.assertEqual(joint_type, newton.JointType.D6)
        self.assertEqual(builder.joint_label[0], "test_base_joint_dict/base_joint")

    def test_base_joint_dict_creates_custom_joint(self):
        """Test that base_joint dict with JointType.REVOLUTE creates a revolute joint with custom axis."""
        urdf_content = """<?xml version="1.0" encoding="utf-8"?>
<robot name="test_base_joint_dict">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <geometry><sphere radius="0.1"/></geometry>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(
            urdf_content,
            builder,
            base_joint={
                "joint_type": newton.JointType.REVOLUTE,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0, 0, 1])],
            },
            up_axis="Z",
        )
        model = builder.finalize()

        # Verify the model has a revolute joint
        self.assertEqual(model.joint_count, 1)
        joint_type = model.joint_type.numpy()[0]
        self.assertEqual(joint_type, newton.JointType.REVOLUTE)
        self.assertEqual(builder.joint_label[0], "test_base_joint_dict/base_joint")

    def test_floating_and_base_joint_mutually_exclusive(self):
        """Test that specifying both base_joint and floating raises an error."""
        urdf_content = """<?xml version="1.0" encoding="utf-8"?>
<robot name="test_base_joint_override">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <geometry><sphere radius="0.1"/></geometry>
        </visual>
    </link>
</robot>
"""
        # Specifying both parameters should raise ValueError
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError) as cm:
            parse_urdf(
                urdf_content,
                builder,
                floating=True,
                base_joint={
                    "joint_type": newton.JointType.D6,
                    "linear_axes": [
                        newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                        newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    ],
                },
                up_axis="Z",
            )
        self.assertIn("both 'floating' and 'base_joint'", str(cm.exception))

    def test_base_joint_dict_with_conflicting_parent(self):
        """Test that base_joint dict with 'parent' key raises an error."""
        urdf_content = """<?xml version="1.0" encoding="utf-8"?>
<robot name="test_base_joint_dict_parent">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <geometry><sphere radius="0.1"/></geometry>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        # Test with 'parent' key in base_joint dict
        with self.assertRaises(ValueError) as cm:
            parse_urdf(
                urdf_content,
                builder,
                base_joint={"joint_type": newton.JointType.REVOLUTE, "parent": 0},
                up_axis="Z",
            )
        self.assertIn("base_joint dict cannot specify", str(cm.exception))
        self.assertIn("parent", str(cm.exception))

        # Test with 'child' key
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError) as cm:
            parse_urdf(
                urdf_content,
                builder,
                base_joint={"joint_type": newton.JointType.REVOLUTE, "child": 0},
                up_axis="Z",
            )
        self.assertIn("base_joint dict cannot specify", str(cm.exception))
        self.assertIn("child", str(cm.exception))

        # Test with 'parent_xform' key
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError) as cm:
            parse_urdf(
                urdf_content,
                builder,
                base_joint={"joint_type": newton.JointType.REVOLUTE, "parent_xform": wp.transform_identity()},
                up_axis="Z",
            )
        self.assertIn("base_joint dict cannot specify", str(cm.exception))
        self.assertIn("parent_xform", str(cm.exception))

    def test_base_joint_respects_import_xform(self):
        """Test that base joints (parent == -1) correctly use the import xform.

            This is a regression test for a bug where root bodies with base_joint
            ignored the import xform parameter, using raw body pos/ori instead of
            the composed world_xform.

            Setup:
            - Root body at origin with no rotation
            - Import xform: translate by (10, 20, 30) and rotate 90° around Z
            - Using base_joint={
            "joint_type": newton.JointType.D6,
            "linear_axes": [
                newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])
            ],
        } (D6 joint with linear axes)

            Expected final body transform after FK:
            - world_xform = import_xform * body_local_xform
            - Position should reflect import position
            - Orientation should reflect import rotation
        """
        urdf_content = """<?xml version="1.0"?>
<robot name="test_base_joint_xform">
    <link name="floating_body">
        <inertial>
            <origin xyz="1 0 0"/>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <origin xyz="1 0 0"/>
            <geometry><box size="0.2 0.2 0.2"/></geometry>
        </visual>
    </link>
</robot>
"""
        # Create import xform: translate + 90° Z rotation
        import_pos = wp.vec3(10.0, 20.0, 30.0)
        import_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi / 2)  # 90° Z
        import_xform = wp.transform(import_pos, import_quat)

        # Use base_joint to create a D6 joint
        builder = newton.ModelBuilder()
        parse_urdf(
            urdf_content,
            builder,
            xform=import_xform,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0]),
                ],
            },
            up_axis="Z",
        )
        model = builder.finalize()

        # Verify body transform after forward kinematics
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_idx = model.body_label.index("test_base_joint_xform/floating_body")
        body_q = state.body_q.numpy()[body_idx]

        # Expected position: import_pos (URDF body is at origin, inertial offset doesn't affect body pos)
        # = (10, 20, 30)
        np.testing.assert_allclose(
            body_q[:3],
            [10.0, 20.0, 30.0],
            atol=1e-5,
            err_msg="Body position should include import xform",
        )

        # Expected orientation: 90° Z rotation
        # In xyzw format: [0, 0, sin(45°), cos(45°)] = [0, 0, 0.7071, 0.7071]
        expected_quat = np.array([0, 0, 0.7071068, 0.7071068])
        actual_quat = body_q[3:7]
        quat_match = np.allclose(actual_quat, expected_quat, atol=1e-5) or np.allclose(
            actual_quat, -expected_quat, atol=1e-5
        )
        self.assertTrue(quat_match, f"Body orientation should include import xform. Got {actual_quat}")


class TestImportUrdfComposition(unittest.TestCase):
    def test_parent_body_attaches_to_existing_body(self):
        """Test that parent_body attaches the URDF root to an existing body."""
        # First URDF: a simple robot arm
        robot_urdf = """<?xml version="1.0" encoding="utf-8"?>
<robot name="robot_arm">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual>
            <geometry><sphere radius="0.1"/></geometry>
        </visual>
    </link>
    <link name="end_effector">
        <inertial>
            <mass value="0.5"/>
            <inertia ixx="0.05" ixy="0.0" ixz="0.0" iyy="0.05" iyz="0.0" izz="0.05"/>
        </inertial>
        <visual>
            <geometry><sphere radius="0.05"/></geometry>
        </visual>
    </link>
    <joint name="arm_joint" type="revolute">
        <parent link="base_link"/>
        <child link="end_effector"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14"/>
    </joint>
</robot>
"""
        # Second URDF: a gripper
        gripper_urdf = """<?xml version="1.0" encoding="utf-8"?>
<robot name="gripper">
    <link name="gripper_base">
        <inertial>
            <mass value="0.2"/>
            <inertia ixx="0.02" ixy="0.0" ixz="0.0" iyy="0.02" iyz="0.0" izz="0.02"/>
        </inertial>
        <visual>
            <geometry><box size="0.05 0.05 0.02"/></geometry>
        </visual>
    </link>
</robot>
"""
        # First, load the robot
        builder = newton.ModelBuilder()
        parse_urdf(robot_urdf, builder, floating=False, up_axis="Z")

        # Get the end effector body index
        ee_body_idx = builder.body_label.index("robot_arm/end_effector")

        # Remember the body count before adding gripper
        robot_body_count = builder.body_count
        robot_joint_count = builder.joint_count

        # Now load the gripper attached to the end effector
        parse_urdf(gripper_urdf, builder, parent_body=ee_body_idx, up_axis="Z")

        model = builder.finalize()

        # Verify body counts
        self.assertEqual(model.body_count, robot_body_count + 1)  # Robot + gripper

        # Verify the gripper's base joint has the end effector as parent
        gripper_joint_idx = robot_joint_count  # First joint after robot
        self.assertEqual(model.joint_parent.numpy()[gripper_joint_idx], ee_body_idx)

        # Verify all joints belong to the same articulation
        joint_articulations = model.joint_articulation.numpy()
        robot_articulation = joint_articulations[0]
        gripper_articulation = joint_articulations[gripper_joint_idx]
        self.assertEqual(robot_articulation, gripper_articulation)

    def test_parent_body_with_base_joint_creates_d6(self):
        """Test that parent_body with base_joint creates a D6 joint to parent."""
        robot_urdf = """<?xml version="1.0" encoding="utf-8"?>
<robot name="robot">
    <link name="base">
        <inertial><mass value="1.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    </link>
</robot>
"""
        gripper_urdf = """<?xml version="1.0" encoding="utf-8"?>
<robot name="gripper">
    <link name="gripper_base">
        <inertial><mass value="0.2"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(robot_urdf, builder, floating=False, up_axis="Z")
        robot_body_idx = 0

        # Attach gripper with a D6 joint (rotation around Z)
        parse_urdf(
            gripper_urdf,
            builder,
            parent_body=robot_body_idx,
            base_joint={
                "joint_type": newton.JointType.D6,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])],
            },
            up_axis="Z",
        )

        model = builder.finalize()

        # The second joint should be a D6 connecting to the robot body
        self.assertEqual(model.joint_count, 2)  # Fixed base + D6
        self.assertEqual(model.joint_type.numpy()[1], newton.JointType.D6)
        self.assertEqual(model.joint_parent.numpy()[1], robot_body_idx)

    def test_parent_body_creates_joint_to_parent(self):
        """Test that parent_body creates a joint connecting to the parent body."""
        robot_urdf = """<?xml version="1.0"?>
<robot name="robot">
    <link name="base_link">
        <inertial><mass value="1.0"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
        <visual><geometry><sphere radius="0.1"/></geometry></visual>
    </link>
    <link name="end_effector">
        <inertial><mass value="0.5"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
        <visual><geometry><sphere radius="0.05"/></geometry></visual>
    </link>
    <joint name="joint1" type="revolute">
        <parent link="base_link"/><child link="end_effector"/>
        <origin xyz="0 1 0"/><axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
    </joint>
</robot>
"""
        gripper_urdf = """<?xml version="1.0"?>
<robot name="gripper">
    <link name="gripper_base">
        <inertial><mass value="0.2"/>
            <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>
        <visual><geometry><box size="0.04 0.04 0.04"/></geometry></visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(robot_urdf, builder, floating=False)

        ee_body_idx = builder.body_label.index("robot/end_effector")
        initial_joint_count = builder.joint_count

        parse_urdf(gripper_urdf, builder, parent_body=ee_body_idx)

        # Verify a new joint was created connecting to the parent
        self.assertEqual(builder.joint_count, initial_joint_count + 1)
        self.assertEqual(builder.joint_parent[initial_joint_count], ee_body_idx)

        # Both should be in the same articulation
        model = builder.finalize()
        joint_articulation = model.joint_articulation.numpy()
        self.assertEqual(joint_articulation[0], joint_articulation[initial_joint_count])

    def test_non_sequential_articulation_attachment(self):
        """Test that attaching to a non-sequential articulation raises an error."""
        robot_urdf = """<?xml version="1.0"?>
<robot name="robot">
    <link name="base_link">
        <inertial><mass value="1.0"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
        <visual><geometry><sphere radius="0.1"/></geometry></visual>
    </link>
    <link name="link1">
        <inertial><mass value="0.5"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
        <visual><geometry><sphere radius="0.05"/></geometry></visual>
    </link>
    <joint name="joint1" type="revolute">
        <parent link="base_link"/><child link="link1"/>
        <origin xyz="1 0 0"/><axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
    </joint>
</robot>
"""
        gripper_urdf = """<?xml version="1.0"?>
<robot name="gripper">
    <link name="gripper_base">
        <inertial><mass value="0.2"/>
            <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>
        <visual><geometry><box size="0.04 0.04 0.04"/></geometry></visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(robot_urdf, builder, floating=False)
        robot1_link_idx = builder.body_label.index("robot/link1")

        # Add more robots to make robot1_link_idx not part of the most recent articulation
        parse_urdf(robot_urdf, builder, floating=False)
        parse_urdf(robot_urdf, builder, floating=False)

        # Attempting to attach to a non-sequential articulation should raise ValueError
        with self.assertRaises(ValueError) as cm:
            parse_urdf(gripper_urdf, builder, parent_body=robot1_link_idx, floating=False)
        self.assertIn("most recent", str(cm.exception))

    def test_floating_false_with_parent_body_succeeds(self):
        """Test that floating=False with parent_body is explicitly allowed."""
        robot_urdf = """<?xml version="1.0"?>
<robot name="robot">
    <link name="base_link">
        <inertial><mass value="1.0"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
        <visual><geometry><sphere radius="0.1"/></geometry></visual>
    </link>
    <link name="link1">
        <inertial><mass value="0.5"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
        <visual><geometry><sphere radius="0.05"/></geometry></visual>
    </link>
    <joint name="joint1" type="revolute">
        <parent link="base_link"/><child link="link1"/>
        <origin xyz="1 0 0"/><axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="100" velocity="1"/>
    </joint>
</robot>
"""
        gripper_urdf = """<?xml version="1.0"?>
<robot name="gripper">
    <link name="gripper_base">
        <inertial><mass value="0.2"/>
            <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>
        <visual><geometry><box size="0.04 0.04 0.04"/></geometry></visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(robot_urdf, builder, floating=False)
        link_idx = builder.body_label.index("robot/link1")

        # Explicitly using floating=False with parent_body should succeed
        parse_urdf(gripper_urdf, builder, parent_body=link_idx, floating=False)
        model = builder.finalize()

        # Verify it worked - gripper should be attached
        self.assertIn("gripper/gripper_base", builder.body_label)
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 1)  # Single articulation

    def test_repeated_collapse_fixed_joints_preserves_articulation_order(self):
        """Test repeated URDF imports with fixed-joint collapse preserve articulation order."""
        joint_count = 12
        links = ['    <link name="base"/>', '    <link name="mount"/>']
        links.extend(f'    <link name="link_{i}"/>' for i in range(joint_count))

        joints = [
            """    <joint name="fixed_mount" type="fixed">
        <parent link="base"/>
        <child link="mount"/>
    </joint>"""
        ]
        parent = "mount"
        for i in range(joint_count):
            child = f"link_{i}"
            joints.append(
                f"""    <joint name="joint_{i}" type="revolute">
        <parent link="{parent}"/>
        <child link="{child}"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1" upper="1" effort="1" velocity="1"/>
    </joint>"""
            )
            parent = child

        robot_urdf = '<robot name="collapse_order">\n' + "\n".join(links + joints) + "\n</robot>\n"

        builder = newton.ModelBuilder()
        for i in range(3):
            parse_urdf(
                robot_urdf,
                builder,
                floating=True,
                collapse_fixed_joints=True,
                up_axis="Z",
                xform=wp.transform(wp.vec3(float(i), 0.0, 0.0), wp.quat_identity()),
            )

        self.assertEqual(builder.articulation_start, [0, 13, 26])
        self.assertEqual(builder.articulation_label, ["collapse_order", "collapse_order", "collapse_order"])
        self.assertEqual(builder.articulation_world, [-1, -1, -1])
        self.assertEqual(builder.joint_articulation, [0] * 13 + [1] * 13 + [2] * 13)
        model = builder.finalize()
        self.assertEqual(model.articulation_count, 3)
        self.assertEqual(model.joint_count, 39)
        assert_np_equal(model.articulation_start.numpy(), np.array([0, 13, 26, 39], dtype=np.int32))
        self.assertEqual(model.articulation_label, ["collapse_order", "collapse_order", "collapse_order"])
        assert_np_equal(model.articulation_world.numpy(), np.array([-1, -1, -1], dtype=np.int32))
        assert_np_equal(model.joint_articulation.numpy(), np.array([0] * 13 + [1] * 13 + [2] * 13, dtype=np.int32))

    def test_floating_true_with_parent_body_raises_error(self):
        """Test that floating=True with parent_body raises an error."""
        robot_urdf = """<?xml version="1.0"?>
<robot name="robot">
    <link name="base_link">
        <inertial><mass value="1.0"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
        <visual><geometry><sphere radius="0.1"/></geometry></visual>
    </link>
</robot>
"""
        gripper_urdf = """<?xml version="1.0"?>
<robot name="gripper">
    <link name="gripper_base">
        <inertial><mass value="0.2"/>
            <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>
        <visual><geometry><box size="0.04 0.04 0.04"/></geometry></visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(robot_urdf, builder, floating=False)
        base_idx = builder.body_label.index("robot/base_link")

        # floating=True with parent_body should raise ValueError
        with self.assertRaises(ValueError) as cm:
            parse_urdf(gripper_urdf, builder, parent_body=base_idx, floating=True)
        self.assertIn("FREE joint", str(cm.exception))
        self.assertIn("parent", str(cm.exception))

    def test_parent_body_not_in_articulation_raises_error(self):
        """Test that attaching to a body not in any articulation raises an error."""
        builder = newton.ModelBuilder()

        # Create a standalone body (not in any articulation)
        standalone_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(
            body=standalone_body,
            radius=0.1,
        )

        urdf_content = """<?xml version="1.0"?>
<robot name="test_robot">
    <link name="base_link">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
    </link>
</robot>
"""

        # Attempting to attach to standalone body should raise ValueError
        with self.assertRaises(ValueError) as cm:
            parse_urdf(urdf_content, builder, parent_body=standalone_body, floating=False)

        self.assertIn("not part of any articulation", str(cm.exception))

    def test_three_level_hierarchical_composition(self):
        """Test attaching multiple levels: arm → gripper → sensor."""
        arm_urdf = """<?xml version="1.0"?>
<robot name="arm">
    <link name="arm_base">
        <inertial><mass value="1.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    </link>
    <link name="arm_link">
        <inertial><mass value="0.5"/><inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial>
    </link>
    <link name="end_effector">
        <inertial><mass value="0.2"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    </link>
    <joint name="joint1" type="revolute">
        <parent link="arm_base"/><child link="arm_link"/>
        <origin xyz="1 0 0"/><axis xyz="0 0 1"/>
    </joint>
    <joint name="joint2" type="revolute">
        <parent link="arm_link"/><child link="end_effector"/>
        <origin xyz="0.5 0 0"/><axis xyz="0 0 1"/>
    </joint>
</robot>
"""
        gripper_urdf = """<?xml version="1.0"?>
<robot name="gripper">
    <link name="gripper_base">
        <inertial><mass value="0.1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    </link>
    <link name="gripper_finger">
        <inertial><mass value="0.05"/><inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    </link>
    <joint name="gripper_joint" type="revolute">
        <parent link="gripper_base"/><child link="gripper_finger"/>
        <origin xyz="0.05 0 0"/><axis xyz="0 1 0"/>
    </joint>
</robot>
"""
        sensor_urdf = """<?xml version="1.0"?>
<robot name="sensor">
    <link name="sensor_mount">
        <inertial><mass value="0.01"/><inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>
    </link>
</robot>
"""

        builder = newton.ModelBuilder()

        # Level 1: Add arm
        parse_urdf(arm_urdf, builder, floating=False)
        ee_idx = builder.body_label.index("arm/end_effector")

        # Level 2: Attach gripper to end effector
        parse_urdf(gripper_urdf, builder, parent_body=ee_idx, floating=False)
        finger_idx = builder.body_label.index("gripper/gripper_finger")

        # Level 3: Attach sensor to gripper finger
        parse_urdf(sensor_urdf, builder, parent_body=finger_idx, floating=False)

        model = builder.finalize()

        # All should be in ONE articulation
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 1)

        # Verify joint count: arm (3) + gripper (2) + sensor (1) = 6
        self.assertEqual(model.joint_count, 6)

    def test_xform_relative_to_parent_body(self):
        """Test that xform is interpreted relative to parent_body when attaching."""
        robot_urdf = """<?xml version="1.0"?>
<robot name="robot">
    <link name="base">
        <inertial><mass value="1.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
        <visual><geometry><sphere radius="0.1"/></geometry></visual>
    </link>
    <link name="end_effector">
        <inertial><mass value="0.5"/><inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial>
        <visual><geometry><sphere radius="0.05"/></geometry></visual>
    </link>
    <joint name="joint1" type="revolute">
        <parent link="base"/><child link="end_effector"/>
        <origin xyz="0 1 0"/><axis xyz="0 0 1"/>
    </joint>
</robot>
"""
        gripper_urdf = """<?xml version="1.0"?>
<robot name="gripper">
    <link name="gripper_base">
        <inertial><mass value="0.2"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
        <visual><geometry><box size="0.02 0.02 0.02"/></geometry></visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(
            robot_urdf, builder, xform=wp.transform((0.0, 2.0, 0.0), wp.quat_identity()), floating=False, up_axis="Z"
        )

        ee_body_idx = builder.body_label.index("robot/end_effector")

        # xform is in world coordinates, offset by +0.1 in Z (vertical up)
        parse_urdf(
            gripper_urdf,
            builder,
            parent_body=ee_body_idx,
            xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
            up_axis="Z",
        )

        gripper_body_idx = builder.body_label.index("gripper/gripper_base")

        # Finalize and compute forward kinematics to get world-space positions
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        ee_world_pos = body_q[ee_body_idx, :3]  # Extract x, y, z
        gripper_world_pos = body_q[gripper_body_idx, :3]  # Extract x, y, z

        # Verify gripper is offset by +0.1 in Z (world up direction)
        self.assertAlmostEqual(gripper_world_pos[0], ee_world_pos[0], places=5)
        self.assertAlmostEqual(gripper_world_pos[1], ee_world_pos[1], places=5)
        self.assertAlmostEqual(gripper_world_pos[2], ee_world_pos[2] + 0.1, places=5)

    def test_many_independent_articulations(self):
        """Test creating many (5) independent articulations and verifying indexing."""
        robot_urdf = """<?xml version="1.0"?>
<robot name="robot">
    <link name="base">
        <inertial><mass value="1.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    </link>
    <link name="link">
        <inertial><mass value="0.5"/><inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial>
    </link>
    <joint name="joint1" type="revolute">
        <parent link="base"/><child link="link"/>
        <origin xyz="0.5 0 0"/><axis xyz="0 0 1"/>
    </joint>
</robot>
"""

        builder = newton.ModelBuilder()

        # Add 5 independent robots
        for i in range(5):
            parse_urdf(
                robot_urdf,
                builder,
                xform=wp.transform(wp.vec3(float(i * 2), 0.0, 0.0), wp.quat_identity()),
                floating=False,
            )

        model = builder.finalize()

        # Should have 5 articulations
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 5)

        # Each articulation has 2 joints (FIXED base + revolute)
        self.assertEqual(model.joint_count, 10)

    def test_base_joint_dict_conflicting_keys_fails(self):
        """Test that base_joint dict with conflicting keys raises ValueError."""
        urdf_content = """<?xml version="1.0"?>
<robot name="test">
    <link name="body1">
        <inertial>
            <mass value="1.0"/>
            <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
        </inertial>
        <visual><geometry><box size="0.2 0.2 0.2"/></geometry></visual>
    </link>
</robot>"""
        builder = newton.ModelBuilder()

        # Test with 'parent' key
        with self.assertRaises(ValueError) as ctx:
            parse_urdf(
                urdf_content, builder, base_joint={"joint_type": newton.JointType.REVOLUTE, "parent": 5}, up_axis="Z"
            )
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("parent", str(ctx.exception))

        # Test with 'child' key
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError) as ctx:
            parse_urdf(
                urdf_content, builder, base_joint={"joint_type": newton.JointType.REVOLUTE, "child": 3}, up_axis="Z"
            )
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("child", str(ctx.exception))

        # Test with 'parent_xform' key
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError) as ctx:
            parse_urdf(
                urdf_content,
                builder,
                base_joint={"joint_type": newton.JointType.REVOLUTE, "parent_xform": wp.transform_identity()},
                up_axis="Z",
            )
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("parent_xform", str(ctx.exception))


class TestUrdfUriResolution(unittest.TestCase):
    """Tests for URDF URI resolution functionality."""

    SIMPLE_URDF = '<robot name="r"><link name="base"><visual><geometry>{geo}</geometry></visual></link></robot>'
    MESH_GEO = '<mesh filename="{filename}"/>'
    SPHERE_GEO = '<sphere radius="0.5"/>'
    MESH_WITH_UVS = """v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
f 1/1 2/2 3/3
"""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_package(self, name="my_robot", with_mesh=True):
        pkg = self.base_path / name
        (pkg / "urdf").mkdir(parents=True)
        if with_mesh:
            (pkg / "meshes").mkdir(parents=True)
            (pkg / "meshes" / "link.obj").write_text(MESH_OBJ)
        return pkg

    @unittest.skipUnless(resolve_robotics_uri, "resolve-robotics-uri-py not installed")
    def test_asset_uri_resolution(self):
        """Resolve file, package, and model URIs for sources, meshes, and textures."""
        pkg = self._create_package("robot with spaces")
        mesh_path = pkg / "meshes" / "link.obj"
        mesh_path.write_text(self.MESH_WITH_UVS)
        texture_path = pkg / "meshes" / "texture #1%.png"
        texture_path.write_bytes(base64.b64decode(TEXTURE_PNG_BASE64))
        source_path = self.base_path / "inputs" / "nested" / "urdf" / "robot.urdf"
        source_path.parent.mkdir(parents=True)
        package_dirs = [str(self.base_path)]

        def uri(path, scheme):
            return path.as_uri() if scheme == "file" else f"{scheme}://{path.relative_to(self.base_path).as_posix()}"

        for scheme in ("file", "package", "model"):
            urdf = self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename=uri(mesh_path, scheme))).replace(
                "</visual>", f'<material name="m"><texture filename="{uri(texture_path, scheme)}"/></material></visual>'
            )
            source_path.write_text(urdf)
            for source in (uri(source_path, scheme), str(source_path), urdf):
                with self.subTest(scheme=scheme, source=source):
                    builder = newton.ModelBuilder()
                    builder.add_urdf(source, package_dirs=package_dirs)
                    self.assertEqual(builder.shape_count, 1)
                    mesh = builder.shape_source[0]
                    self.assertTrue(Path(mesh.texture).samefile(texture_path))
                    np.testing.assert_array_equal(newton.utils.load_texture(mesh.texture)[0, 0, :3], [255, 0, 0])
        self.assertEqual(package_dirs, [str(self.base_path)])

    @unittest.skipUnless(resolve_robotics_uri, "resolve-robotics-uri-py not installed")
    def test_file_uri_preserves_symlink_asset_directory(self):
        """Load relative assets beside a symlinked URDF for both paths and URIs."""
        source_path = self.base_path / "robot.urdf"
        source_path.write_text(self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename="link.obj")))
        bundle = self.base_path / "bundle"
        bundle.mkdir()
        alias = bundle / "robot.urdf"
        try:
            alias.symlink_to(source_path)
        except OSError as exc:
            self.skipTest(f"Cannot create symlinks: {exc}")
        (bundle / "link.obj").write_text(MESH_OBJ)
        for source in (str(alias), alias.as_uri()):
            with self.subTest(source=source):
                builder = newton.ModelBuilder()
                builder.add_urdf(source)
                self.assertEqual(builder.shape_count, 1)
                self.assertEqual(builder.shape_type[0], GeoType.MESH)

    def test_file_uri_rejects_windows_relative_paths(self):
        """Validate converted Windows paths independently of the host platform."""
        with (
            patch("newton._src.utils.import_urdf.url2pathname", lambda path: path.replace("/", "\\")),
            patch("newton._src.utils.import_urdf.PurePath", PureWindowsPath),
            self.assertRaisesRegex(ValueError, "file URI"),
        ):
            _resolve_urdf_uri("file:///mesh.obj", [])

    def test_invalid_file_uris(self):
        """Reject remote or malformed file URIs instead of loading local paths."""
        source_path = self.base_path / "robot.urdf"
        source_path.write_text(self.SIMPLE_URDF.format(geo=self.SPHERE_GEO))
        local_uri = source_path.as_uri()
        for uri in (
            local_uri.replace("file://", "file://remote.example"),
            local_uri.replace("file://", "file://user@localhost"),
            local_uri.replace("file://", "file://localhost:123"),
            local_uri + "?query",
            local_uri + "#fragment",
            "file:relative.obj",
            "file:////server/share/mesh.obj",
            "file:///%5Cserver/share/mesh.obj",
        ):
            for source in (uri, self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename=uri))):
                with self.subTest(uri=uri, source=source):
                    with self.assertRaisesRegex(ValueError, "file URI"):
                        newton.ModelBuilder().add_urdf(source)

    @unittest.skipUnless(resolve_robotics_uri, "resolve-robotics-uri-py not installed")
    def test_missing_file_uri(self):
        """Report missing file URI sources and skip missing assets with a warning."""
        uri = (self.base_path / "missing.obj").as_uri()
        with self.assertRaises(FileNotFoundError):
            newton.ModelBuilder().add_urdf(uri)
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(newton.NewtonWarning, "Could not resolve URI"):
            builder.add_urdf(self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename=uri)))
        self.assertEqual(builder.shape_count, 0)

    @requires("trimesh")
    def test_package_uri_mesh_resolution(self):
        """Test package:// URI in mesh filename works with library and fallback."""
        pkg = self._create_package("my_robot")
        urdf = self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename="package://my_robot/meshes/link.obj"))
        (pkg / "urdf" / "robot.urdf").write_text(urdf)

        with patch.dict(os.environ, {"ROS_PACKAGE_PATH": str(self.base_path)}):
            builder = newton.ModelBuilder()
            builder.add_urdf(str(pkg / "urdf" / "robot.urdf"), up_axis="Z")
            self.assertEqual(builder.shape_count, 1)
            self.assertEqual(builder.shape_type[0], GeoType.MESH)

    @requires("trimesh")
    def test_package_uri_fallback_without_library(self):
        """Test package:// URI fallback when library is not available."""
        pkg = self._create_package("my_robot")
        urdf = self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename="package://my_robot/meshes/link.obj"))
        (pkg / "urdf" / "robot.urdf").write_text(urdf)

        with patch("newton._src.utils.import_urdf.resolve_robotics_uri", None):
            builder = newton.ModelBuilder()
            builder.add_urdf(str(pkg / "urdf" / "robot.urdf"), up_axis="Z")
            self.assertEqual(builder.shape_count, 1)
            self.assertEqual(builder.shape_type[0], GeoType.MESH)

    @unittest.skipUnless(resolve_robotics_uri, "resolve-robotics-uri-py not installed")
    def test_source_uri_resolution(self):
        """Resolve package and local file URIs in the source parameter."""
        pkg = self._create_package("my_robot", with_mesh=False)
        urdf = self.SIMPLE_URDF.format(geo=self.SPHERE_GEO)
        (pkg / "urdf" / "robot.urdf").write_text(urdf)

        with patch.dict(os.environ, {"ROS_PACKAGE_PATH": str(self.base_path)}):
            file_uri = (pkg / "urdf" / "robot.urdf").as_uri()
            for source in (
                "package://my_robot/urdf/robot.urdf",
                file_uri.replace("file://", "file://localhost"),
                file_uri.replace("file:", "FILE:"),
            ):
                with self.subTest(source=source):
                    builder = newton.ModelBuilder()
                    builder.add_urdf(source, up_axis="Z")
                    self.assertEqual(builder.body_count, 1)

    def test_uri_requires_library_or_warns(self):
        """Test that missing library raises/warns appropriately."""
        with patch("newton._src.utils.import_urdf.resolve_robotics_uri", None):
            builder = newton.ModelBuilder()

            for uri in ("package://pkg/robot.urdf", (self.base_path / "robot.urdf").as_uri()):
                with self.subTest(source=uri), self.assertRaisesRegex(ImportError, "resolve-robotics-uri-py"):
                    builder.add_urdf(uri, up_axis="Z")

            for uri in ("model://m/mesh.obj", (self.base_path / "mesh.obj").as_uri()):
                urdf = self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename=uri))
                with self.subTest(asset=uri), self.assertWarnsRegex(UserWarning, "resolve-robotics-uri-py"):
                    builder.add_urdf(urdf, up_axis="Z")

            with self.assertRaisesRegex(ImportError, "package_dirs"):
                builder.add_urdf(self.SIMPLE_URDF.format(geo=self.SPHERE_GEO), package_dirs=[str(self.base_path)])

    def test_unresolved_package_warning(self):
        """Test warning when package cannot be found."""
        urdf = self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename="package://nonexistent/mesh.obj"))
        (self.base_path / "robot.urdf").write_text(urdf)

        builder = newton.ModelBuilder()
        with self.assertWarns(UserWarning) as cm:
            builder.add_urdf(str(self.base_path / "robot.urdf"), up_axis="Z")
        self.assertIn("could not resolve", str(cm.warning).lower())
        self.assertEqual(builder.shape_count, 0)

    def test_package_uri_fallback_does_not_match_substrings(self):
        """Test fallback package resolution only matches full path components."""
        accidental = self.base_path / "not" / "pkg" / "meshes"
        accidental.mkdir(parents=True)
        (accidental / "link.obj").write_text(MESH_OBJ)

        misleading = self.base_path / "notpkg"
        (misleading / "urdf").mkdir(parents=True)
        urdf = self.SIMPLE_URDF.format(geo=self.MESH_GEO.format(filename="package://pkg/meshes/link.obj"))
        (misleading / "urdf" / "robot.urdf").write_text(urdf)

        with patch("newton._src.utils.import_urdf.resolve_robotics_uri", None):
            builder = newton.ModelBuilder()
            with self.assertWarns(UserWarning) as cm:
                builder.add_urdf(str(misleading / "urdf" / "robot.urdf"), up_axis="Z")
            self.assertIn('Could not resolve package "pkg"', str(cm.warning))
            self.assertEqual(builder.shape_count, 0)

    @unittest.skipUnless(resolve_robotics_uri, "resolve-robotics-uri-py not installed")
    def test_automatic_vs_manual_resolution(self):
        """Test automatic resolution matches manual workaround from original ticket."""
        pkg = self._create_package("pkg")
        mesh_path = str(pkg / "meshes" / "link.obj")

        urdf_with_pkg_uri = """<robot name="r"><link name="base">
            <visual><geometry><mesh filename="package://pkg/meshes/link.obj"/></geometry></visual>
            <collision><geometry><mesh filename="package://pkg/meshes/link.obj"/></geometry></collision>
        </link></robot>"""
        (pkg / "urdf" / "robot.urdf").write_text(urdf_with_pkg_uri)

        urdf_resolved = f"""<robot name="r"><link name="base">
            <visual><geometry><mesh filename="{mesh_path}"/></geometry></visual>
            <collision><geometry><mesh filename="{mesh_path}"/></geometry></collision>
        </link></robot>"""

        with patch.dict(os.environ, {"ROS_PACKAGE_PATH": str(self.base_path)}):
            builder_manual = newton.ModelBuilder()
            builder_manual.add_urdf(urdf_resolved, up_axis="Z")

            builder_auto = newton.ModelBuilder()
            builder_auto.add_urdf("package://pkg/urdf/robot.urdf", up_axis="Z")

            self.assertEqual(builder_manual.shape_count, builder_auto.shape_count)
            self.assertEqual(builder_auto.shape_count, 2)


MIMIC_URDF = """
<robot name="mimic_test">
    <link name="base_link"/>
    <link name="leader_link"/>
    <link name="follower_link"/>

    <joint name="leader_joint" type="revolute">
        <parent link="base_link"/>
        <child link="leader_link"/>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.57" upper="1.57"/>
    </joint>

    <joint name="follower_joint" type="revolute">
        <parent link="base_link"/>
        <child link="follower_link"/>
        <origin xyz="1 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14"/>
        <mimic joint="leader_joint" multiplier="2.0" offset="0.5"/>
    </joint>
</robot>
"""


class TestUrdfVelocityLimits(unittest.TestCase):
    """Tests for imported URDF joint velocity limits."""

    def test_velocity_limits_preserve_units_and_scale(self):
        """Import angular limits unchanged and scale linear limits."""
        urdf = """
        <robot name="velocity">
            <link name="base"/><link name="hinge_link"/>
            <link name="slider_link"/><link name="default_link"/>
            <joint name="hinge" type="revolute">
                <parent link="base"/><child link="hinge_link"/>
                <limit lower="-1" upper="1" velocity="2.5"/>
            </joint>
            <joint name="slider" type="prismatic">
                <parent link="hinge_link"/><child link="slider_link"/>
                <limit lower="-1" upper="1" velocity="0.4"/>
            </joint>
            <joint name="default" type="continuous">
                <parent link="slider_link"/><child link="default_link"/>
            </joint>
        </robot>
        """
        for scale in (1.0, 2.0):
            with self.subTest(scale=scale):
                builder = newton.ModelBuilder()
                builder.add_urdf(urdf, scale=scale)
                limits = {
                    label: builder.joint_velocity_limit[builder.joint_qd_start[i]]
                    for i, label in enumerate(builder.joint_label)
                    if builder.joint_qd_start[i] < len(builder.joint_velocity_limit)
                }
                self.assertAlmostEqual(limits["velocity/hinge"], 2.5)
                self.assertAlmostEqual(limits["velocity/slider"], 0.4 * scale)
                self.assertEqual(limits["velocity/default"], builder.default_joint_cfg.velocity_limit)


class TestMimicConstraints(unittest.TestCase):
    """Tests for URDF mimic joint parsing."""

    def test_mimic_chain_flattens_to_independent_reference(self):
        """Verify affine mimic chains resolve to an independent joint."""
        urdf = """
        <robot name="chain">
            <link name="base"/><link name="l1"/><link name="l2"/><link name="l3"/>
            <joint name="j1" type="revolute">
                <parent link="base"/><child link="l1"/>
                <limit lower="-2" upper="2"/>
            </joint>
            <joint name="j2" type="revolute">
                <parent link="l1"/><child link="l2"/>
                <limit lower="-2" upper="2"/>
                <mimic joint="j1" multiplier="2" offset="0.1"/>
            </joint>
            <joint name="j3" type="revolute">
                <parent link="l2"/><child link="l3"/>
                <limit lower="-2" upper="2"/>
                <mimic joint="j2" multiplier="3" offset="0.2"/>
            </joint>
        </robot>
        """
        builder = newton.ModelBuilder()
        builder.add_urdf(urdf)
        model = builder.finalize(device="cpu")
        j1 = model.joint_label.index("chain/j1")
        j3 = model.joint_label.index("chain/j3")
        self.assertEqual(model.joint_mimic_joint.numpy()[j3], j1)
        np.testing.assert_allclose(model.joint_mimic_coeffs.numpy()[j3], (0.5, 6.0))

    def test_scaled_mimic_chain_converts_joint_units(self):
        """Scale a flattened chain for its follower and reference coordinates."""
        cases = (
            ("prismatic", "prismatic", (1.0, 6.0)),
            ("continuous", "prismatic", (1.0, 12.0)),
            ("prismatic", "revolute", (0.5, 3.0)),
            ("planar", "planar", (1.0, 6.0)),
        )
        for reference_type, follower_type, expected in cases:
            with self.subTest(reference_type=reference_type, follower_type=follower_type):
                urdf = f"""
                <robot name="scaled_chain">
                    <link name="base"/><link name="l1"/><link name="l2"/><link name="l3"/>
                    <joint name="j1" type="{reference_type}">
                        <parent link="base"/><child link="l1"/>
                        <limit lower="-2" upper="2"/>
                    </joint>
                    <joint name="j2" type="{follower_type}">
                        <parent link="l1"/><child link="l2"/>
                        <limit lower="-2" upper="2"/>
                        <mimic joint="j1" multiplier="2" offset="0.1"/>
                    </joint>
                    <joint name="j3" type="{follower_type}">
                        <parent link="l2"/><child link="l3"/>
                        <limit lower="-2" upper="2"/>
                        <mimic joint="j2" multiplier="3" offset="0.2"/>
                    </joint>
                </robot>
                """
                builder = newton.ModelBuilder()
                builder.add_urdf(urdf, scale=2.0)
                model = builder.finalize(device="cpu")
                j1 = model.joint_label.index("scaled_chain/j1")
                j3 = model.joint_label.index("scaled_chain/j3")
                self.assertEqual(model.joint_mimic_joint.numpy()[j3], j1)
                np.testing.assert_allclose(model.joint_mimic_coeffs.numpy()[j3], expected)

    def test_zero_scale_prismatic_mimic_reference_reports_error(self):
        """Avoid dividing by a collapsed prismatic coordinate scale."""
        urdf = """
        <robot name="zero_scale">
            <link name="base"/><link name="l1"/><link name="l2"/>
            <joint name="j1" type="prismatic">
                <parent link="base"/><child link="l1"/>
                <limit lower="-1" upper="1"/>
            </joint>
            <joint name="j2" type="prismatic">
                <parent link="l1"/><child link="l2"/>
                <limit lower="-1" upper="1"/>
                <mimic joint="j1"/>
            </joint>
        </robot>
        """
        with self.assertRaisesRegex(ValueError, "scale must be nonzero"):
            newton.ModelBuilder().add_urdf(urdf, scale=0.0)

    def test_mimic_cycle_reports_joint_names(self):
        """Reject cyclic URDF mimic references with named joints."""
        urdf = """
        <robot name="cycle">
            <link name="base"/><link name="l1"/><link name="l2"/>
            <joint name="j1" type="revolute">
                <parent link="base"/><child link="l1"/>
                <mimic joint="j2"/>
            </joint>
            <joint name="j2" type="revolute">
                <parent link="l1"/><child link="l2"/>
                <mimic joint="j1"/>
            </joint>
        </robot>
        """
        builder = newton.ModelBuilder()
        with self.assertRaisesRegex(ValueError, "[Cc]yclic.*j1.*j2"):
            builder.add_urdf(urdf)

    def test_mimic_constraint_basic(self):
        """Verify URDF mimic tags create joint-owned mimic metadata."""
        builder = newton.ModelBuilder()
        builder.add_urdf(MIMIC_URDF)
        model = builder.finalize()

        # Find joint indices by name
        leader_idx = model.joint_label.index("mimic_test/leader_joint")
        follower_idx = model.joint_label.index("mimic_test/follower_joint")

        self.assertEqual(model.joint_mimic_joint.numpy()[follower_idx], leader_idx)
        np.testing.assert_allclose(model.joint_mimic_coeffs.numpy()[follower_idx], (0.5, 2.0))

    def test_mimic_constraint_default_values(self):
        """Test mimic constraints with default coef1 and coef0."""
        urdf = """
        <robot name="mimic_defaults">
            <link name="base"/>
            <link name="l1"/>
            <link name="l2"/>
            <joint name="j1" type="revolute">
                <parent link="base"/><child link="l1"/>
                <axis xyz="0 0 1"/><limit lower="-1" upper="1"/>
            </joint>
            <joint name="j2" type="revolute">
                <parent link="base"/><child link="l2"/>
                <axis xyz="0 0 1"/><limit lower="-1" upper="1"/>
                <mimic joint="j1"/>
            </joint>
        </robot>
        """
        builder = newton.ModelBuilder()
        builder.add_urdf(urdf)
        model = builder.finalize()

        leader_idx = model.joint_label.index("mimic_defaults/j1")
        follower_idx = model.joint_label.index("mimic_defaults/j2")
        coeffs = model.joint_mimic_coeffs.numpy()[follower_idx]

        # Default values from URDF spec
        self.assertEqual(model.joint_mimic_joint.numpy()[follower_idx], leader_idx)
        self.assertAlmostEqual(coeffs[0], 0.0, places=5)
        self.assertAlmostEqual(coeffs[1], 1.0, places=5)

    def test_mimic_joint_skipped_child_does_not_mismatch(self):
        """Regression test: skipped joints must not be included in name->index mapping."""

        class _SkippingLinkBuilder(newton.ModelBuilder):
            def add_link(self, *args, label=None, **kwargs):
                # Simulate a link filtered out by importer-side selection logic.
                if label is not None and label.endswith("/skipped_link"):
                    return -1
                return super().add_link(*args, label=label, **kwargs)

        urdf = """
        <robot name="mimic_skipped_child">
            <link name="base"/>
            <link name="leader_link"/>
            <link name="skipped_link"/>
            <link name="tail_link"/>
            <joint name="leader_joint" type="revolute">
                <parent link="base"/><child link="leader_link"/>
                <axis xyz="0 0 1"/><limit lower="-1" upper="1"/>
            </joint>
            <joint name="skipped_joint" type="revolute">
                <parent link="base"/><child link="skipped_link"/>
                <axis xyz="0 0 1"/><limit lower="-1" upper="1"/>
                <mimic joint="leader_joint"/>
            </joint>
            <joint name="tail_joint" type="revolute">
                <parent link="base"/><child link="tail_link"/>
                <axis xyz="0 0 1"/><limit lower="-1" upper="1"/>
            </joint>
        </robot>
        """

        builder = _SkippingLinkBuilder()
        with self.assertWarnsRegex(UserWarning, "was not created, skipping mimic constraint"):
            builder.add_urdf(urdf, joint_ordering=None)

        # No mimic relationship should be created because the follower joint was skipped.
        self.assertTrue(all(reference == -1 for reference in builder.joint_mimic_joint))


class TestOverrideRootXformURDF(unittest.TestCase):
    """Tests that override_root_xform parameter is accepted by the URDF importer."""

    SIMPLE_URDF = """
    <robot name="test">
        <link name="base">
            <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
        </link>
        <link name="child">
            <inertial><mass value="0.5"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
        </link>
        <joint name="j1" type="revolute">
            <parent link="base"/><child link="child"/>
            <origin xyz="0 0 1"/>
            <axis xyz="1 0 0"/>
            <limit lower="-3.14" upper="3.14"/>
        </joint>
    </robot>
    """

    def test_override_fixed_joint(self):
        """override_root_xform=True with fixed base places root at xform."""
        builder = newton.ModelBuilder()
        builder.add_urdf(
            self.SIMPLE_URDF,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            floating=False,
            override_root_xform=True,
        )
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("test/base")
        np.testing.assert_allclose(body_q[base_idx, :3], [5.0, 0.0, 0.0], atol=1e-4)

    def test_override_floating_joint(self):
        """override_root_xform=True with floating base places root at xform."""
        builder = newton.ModelBuilder()
        builder.add_urdf(
            self.SIMPLE_URDF,
            xform=wp.transform((3.0, 4.0, 0.0), wp.quat_identity()),
            floating=True,
            override_root_xform=True,
        )
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("test/base")
        np.testing.assert_allclose(body_q[base_idx, :3], [3.0, 4.0, 0.0], atol=1e-4)

    def test_override_without_xform_raises(self):
        """override_root_xform=True without providing xform should raise a ValueError."""
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError):
            builder.add_urdf(self.SIMPLE_URDF, override_root_xform=True)

    def test_override_base_joint(self):
        """override_root_xform=True with a custom base_joint applies xform directly
        instead of splitting position/rotation."""
        angle = np.pi / 4
        quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)
        target = (2.0, 3.0, 0.0)

        builder_override = newton.ModelBuilder()
        builder_override.add_urdf(
            self.SIMPLE_URDF,
            xform=wp.transform(target, quat),
            base_joint={
                "joint_type": newton.JointType.REVOLUTE,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0, 0, 1])],
            },
            override_root_xform=True,
        )

        builder_default = newton.ModelBuilder()
        builder_default.add_urdf(
            self.SIMPLE_URDF,
            xform=wp.transform(target, quat),
            base_joint={
                "joint_type": newton.JointType.REVOLUTE,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0, 0, 1])],
            },
            override_root_xform=False,
        )

        # With override: parent_xform = full xform, child_xform = identity
        self.assertEqual(len(builder_override.joint_X_c), len(builder_default.joint_X_c))
        override_child = builder_override.joint_X_c[0]
        default_child = builder_default.joint_X_c[0]

        # Default splits: child_xform gets inverse rotation
        np.testing.assert_allclose(
            [*override_child.p], [0, 0, 0], atol=1e-6, err_msg="override child_xform translation should be zero"
        )
        np.testing.assert_allclose(
            [*override_child.q], [0, 0, 0, 1], atol=1e-6, err_msg="override child_xform rotation should be identity"
        )
        # Default child_xform has the inverse rotation applied
        self.assertFalse(
            np.allclose([*default_child.q], [0, 0, 0, 1], atol=1e-6),
            msg="default child_xform should NOT be identity (rotation is split)",
        )


FRICTION_URDF = """
<robot name="friction_test">
<link name="base_link"/>
<link name="revolute_link"/>
<link name="prismatic_link"/>
<joint name="revolute_joint" type="revolute">
    <parent link="base_link"/>
    <child link="revolute_link"/>
    <origin xyz="0 1 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <dynamics damping="1.0" friction="0.25"/>
    <limit lower="-1.0" upper="1.0"/>
</joint>
<joint name="prismatic_joint" type="prismatic">
    <parent link="revolute_link"/>
    <child link="prismatic_link"/>
    <origin xyz="0 0.5 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <dynamics damping="2.0" friction="0.75"/>
    <limit lower="-0.5" upper="0.5"/>
</joint>
</robot>
"""


class TestUrdfJointFriction(unittest.TestCase):
    def test_joint_damping_mode_default_is_passive(self):
        """Import passive damping by default through both entry points."""
        for source, expected in (
            (FRICTION_URDF, [1.0, 2.0]),
            (
                FRICTION_URDF.replace('damping="1.0"', 'damping="0.0"').replace('damping="2.0"', 'damping="0.0"'),
                [0.0, 0.0],
            ),
            (FRICTION_URDF.replace(' damping="1.0"', "").replace(' damping="2.0"', ""), [0.5, 0.5]),
        ):
            for importer in (newton.ModelBuilder.add_urdf, direct_parse_urdf):
                with self.subTest(expected=expected, importer=importer.__qualname__):
                    builder = newton.ModelBuilder()
                    builder.default_joint_cfg.damping = 0.5
                    builder.default_joint_cfg.target_kd = 3.0
                    importer(builder, source)
                    model = builder.finalize(device="cpu")
                    np.testing.assert_allclose(model.joint_damping.numpy(), expected)
                    np.testing.assert_allclose(model.joint_target_kd.numpy(), [3.0, 3.0])
                    np.testing.assert_allclose(model.joint_friction.numpy(), [0.25, 0.75])

    def test_joint_damping_mode_invalid_does_not_modify_builder(self):
        """Reject unknown damping modes before importing any bodies."""
        for mode in ("unknown", None):
            for importer in (newton.ModelBuilder.add_urdf, direct_parse_urdf):
                with self.subTest(mode=mode, importer=importer.__qualname__):
                    builder = newton.ModelBuilder()
                    with self.assertRaisesRegex(ValueError, "joint_damping_mode"):
                        importer(builder, FRICTION_URDF, joint_damping_mode=mode)
                    self.assertEqual(builder.body_count, 0)

    def test_drive_joint_damping_mapping(self):
        """Import drive damping without doubling passive damping."""
        for urdf, expected in (
            (FRICTION_URDF, [1.0, 2.0]),
            (FRICTION_URDF.replace('damping="1.0"', 'damping="0.0"'), [0.0, 2.0]),
            (FRICTION_URDF.replace(' damping="1.0"', "").replace(' damping="2.0"', ""), [3.0, 3.0]),
        ):
            with self.subTest(expected=expected):
                builder = newton.ModelBuilder()
                builder.default_joint_cfg.damping = 0.5
                builder.default_joint_cfg.target_kd = 3.0
                parse_urdf(urdf, builder, joint_damping_mode="drive")
                model = builder.finalize(device="cpu")
                np.testing.assert_allclose(model.joint_target_kd.numpy(), expected)
                np.testing.assert_allclose(model.joint_damping.numpy(), [0.5, 0.5])
                np.testing.assert_allclose(model.joint_friction.numpy(), [0.25, 0.75])

    def test_drive_planar_joint_damping_mapping(self):
        """Apply configured passive damping to both planar axes in drive mode."""
        urdf = """
<robot name="planar_damping_test">
    <link name="base_link"/>
    <link name="child_link"/>
    <joint name="planar_joint" type="planar">
        <parent link="base_link"/>
        <child link="child_link"/>
        <axis xyz="0 0 1"/>
        <dynamics damping="4.0"/>
    </joint>
</robot>
"""
        for source, expected in ((urdf, 4.0), (urdf.replace('<dynamics damping="4.0"/>', ""), 3.0)):
            with self.subTest(expected=expected):
                builder = newton.ModelBuilder()
                builder.default_joint_cfg.damping = 0.5
                builder.default_joint_cfg.target_kd = 3.0
                parse_urdf(source, builder, joint_damping_mode="drive")
                model = builder.finalize(device="cpu")
                np.testing.assert_allclose(model.joint_target_kd.numpy(), [expected, expected])
                np.testing.assert_allclose(model.joint_damping.numpy(), [0.5, 0.5])

    def test_joint_damping_mode_is_per_import(self):
        """An opt-in import must not change defaults for the next asset."""
        builder = newton.ModelBuilder()
        builder.default_joint_cfg.damping = 0.5
        builder.default_joint_cfg.target_kd = 3.0
        parse_urdf(FRICTION_URDF, builder, joint_damping_mode="drive")
        parse_urdf(FRICTION_URDF, builder)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.joint_target_kd.numpy(), [1.0, 2.0, 3.0, 3.0])
        np.testing.assert_allclose(model.joint_damping.numpy(), [0.5, 0.5, 1.0, 2.0])

    def test_joint_damping_parsed_as_passive_damping(self):
        """Verify URDF joint damping populates passive damping, not drive damping."""
        builder = newton.ModelBuilder()
        parse_urdf(FRICTION_URDF, builder, joint_damping_mode="passive")
        model = builder.finalize()

        damping_values = model.joint_damping.numpy()
        target_kd_values = model.joint_target_kd.numpy()

        revolute_idx = builder.joint_label.index("friction_test/revolute_joint")
        prismatic_idx = builder.joint_label.index("friction_test/prismatic_joint")
        revolute_dof = builder.joint_qd_start[revolute_idx]
        prismatic_dof = builder.joint_qd_start[prismatic_idx]

        self.assertAlmostEqual(float(damping_values[revolute_dof]), 1.0, places=5)
        self.assertAlmostEqual(float(damping_values[prismatic_dof]), 2.0, places=5)
        self.assertAlmostEqual(float(target_kd_values[revolute_dof]), 0.0, places=5)
        self.assertAlmostEqual(float(target_kd_values[prismatic_dof]), 0.0, places=5)

    def test_joint_damping_uses_builder_default(self):
        """Use the passive damping default when URDF dynamics are absent."""
        builder = newton.ModelBuilder()
        builder.default_joint_cfg.damping = 0.5
        builder.default_joint_cfg.target_kd = 3.0
        parse_urdf(JOINT_URDF, builder, joint_damping_mode="passive")
        model = builder.finalize()

        joint_idx = builder.joint_label.index("joint_test/test_joint")
        dof_idx = builder.joint_qd_start[joint_idx]

        self.assertAlmostEqual(float(model.joint_damping.numpy()[dof_idx]), 0.5, places=5)
        self.assertAlmostEqual(float(model.joint_target_kd.numpy()[dof_idx]), 3.0, places=5)

    def test_planar_joint_damping_parsed_as_passive_damping(self):
        """Keep passive and target damping separate for both planar joint axes."""
        urdf = """
<robot name="planar_damping_test">
    <link name="base_link"/>
    <link name="child_link"/>
    <joint name="planar_joint" type="planar">
        <parent link="base_link"/>
        <child link="child_link"/>
        <axis xyz="0 0 1"/>
        <dynamics damping="4.0"/>
        <limit lower="-1.0" upper="1.0"/>
    </joint>
</robot>
"""
        builder = newton.ModelBuilder()
        builder.default_joint_cfg.target_kd = 3.0
        parse_urdf(urdf, builder, joint_damping_mode="passive")
        model = builder.finalize()

        joint_idx = builder.joint_label.index("planar_damping_test/planar_joint")
        dof_start = builder.joint_qd_start[joint_idx]

        np.testing.assert_allclose(model.joint_damping.numpy()[dof_start : dof_start + 2], [4.0, 4.0])
        np.testing.assert_allclose(model.joint_target_kd.numpy()[dof_start : dof_start + 2], [3.0, 3.0])

    def test_planar_joint_in_plane_axes_for_every_normal(self):
        """Build an orthonormal in-plane basis for every planar normal, including +-Y."""
        for normal in ("0 1 0", "0 -1 0", "0 -2 0", "1 0 0", "0 0 -1"):
            with self.subTest(normal=normal):
                urdf = f"""
<robot name="planar_axis_test">
    <link name="base_link"/>
    <link name="child_link"/>
    <joint name="planar_joint" type="planar">
        <parent link="base_link"/>
        <child link="child_link"/>
        <axis xyz="{normal}"/>
        <limit lower="-1.0" upper="1.0"/>
    </joint>
</robot>
"""
                builder = newton.ModelBuilder()
                parse_urdf(urdf, builder)
                joint_idx = builder.joint_label.index("planar_axis_test/planar_joint")
                dof_start = builder.joint_qd_start[joint_idx]
                u = np.array(builder.joint_axis[dof_start])
                v = np.array(builder.joint_axis[dof_start + 1])
                n = np.array([float(x) for x in normal.split()])
                n /= np.linalg.norm(n)

                np.testing.assert_allclose([np.linalg.norm(u), np.linalg.norm(v)], [1.0, 1.0], atol=1e-6)
                np.testing.assert_allclose([u @ v, u @ n, v @ n], [0.0, 0.0, 0.0], atol=1e-6)

    def test_joint_friction_parsed_from_urdf(self):
        """Joint friction values from <dynamics friction='...'> should be forwarded to the model."""
        builder = newton.ModelBuilder()
        parse_urdf(FRICTION_URDF, builder, joint_damping_mode="passive")
        model = builder.finalize()

        friction_values = model.joint_friction.numpy()

        # Find joint indices by label
        revolute_idx = None
        prismatic_idx = None
        for i, label in enumerate(builder.joint_label):
            if "revolute_joint" in label:
                revolute_idx = i
            elif "prismatic_joint" in label:
                prismatic_idx = i

        self.assertIsNotNone(revolute_idx, "revolute_joint not found")
        self.assertIsNotNone(prismatic_idx, "prismatic_joint not found")

        # Each of these joints has 1 DOF, so joint_qd_start gives us the DOF index
        rev_dof = builder.joint_qd_start[revolute_idx]
        pri_dof = builder.joint_qd_start[prismatic_idx]

        self.assertAlmostEqual(float(friction_values[rev_dof]), 0.25, places=5)
        self.assertAlmostEqual(float(friction_values[pri_dof]), 0.75, places=5)

    def test_joint_friction_defaults_to_zero(self):
        """Joints without <dynamics friction='...'> should default to 0.0 friction."""
        builder = newton.ModelBuilder()
        parse_urdf(JOINT_URDF, builder)
        model = builder.finalize()

        friction_values = model.joint_friction.numpy()
        for val in friction_values:
            self.assertAlmostEqual(float(val), 0.0, places=5)

    def test_named_material_color_on_primitive(self):
        """Robot-level named materials should resolve to colors on primitive shapes."""
        urdf = """
<robot name="named_mat_test">
    <material name="red"><color rgba="1.0 0.0 0.0 1.0"/></material>
    <link name="base_link">
        <visual>
            <geometry><sphere radius="0.5"/></geometry>
            <material name="red"/>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(urdf, builder)
        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(tuple(builder.shape_color[0]), (1.0, 0.0, 0.0))

    def test_inline_material_color_on_primitive(self):
        """Inline material color should apply to primitive shapes."""
        urdf = """
<robot name="inline_mat_test">
    <link name="base_link">
        <visual>
            <geometry><box size="1 1 1"/></geometry>
            <material name="green"><color rgba="0.0 1.0 0.0 1.0"/></material>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(urdf, builder)
        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(tuple(builder.shape_color[0]), (0.0, 1.0, 0.0))

    def test_named_material_color_multiple_primitives(self):
        """Named materials should resolve for all primitive shape types."""
        urdf = """
<robot name="multi_prim_test">
    <material name="blue"><color rgba="0.0 0.0 1.0 1.0"/></material>
    <link name="base_link">
        <visual>
            <geometry><box size="1 1 1"/></geometry>
            <material name="blue"/>
        </visual>
        <visual>
            <geometry><cylinder radius="0.5" length="1.0"/></geometry>
            <material name="blue"/>
        </visual>
        <visual>
            <geometry><sphere radius="0.5"/></geometry>
            <material name="blue"/>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(urdf, builder)
        self.assertEqual(builder.shape_count, 3)
        for i in range(3):
            self.assertEqual(tuple(builder.shape_color[i]), (0.0, 0.0, 1.0), f"shape {i}")

    def test_inline_overrides_named_material(self):
        """Inline color on a named material should override the robot-level definition."""
        urdf = """
<robot name="override_test">
    <material name="red"><color rgba="1.0 0.0 0.0 1.0"/></material>
    <link name="base_link">
        <visual>
            <geometry><sphere radius="0.5"/></geometry>
            <material name="red"><color rgba="0.0 1.0 0.0 1.0"/></material>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(urdf, builder)
        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(tuple(builder.shape_color[0]), (0.0, 1.0, 0.0))

    def test_inline_named_material_resolves_across_links(self):
        """Resolve an inline named material on a link imported before its definition."""
        urdf = """
<robot name="inline_named_mat_test">
    <link name="wheel">
        <visual>
            <geometry><sphere radius="0.5"/></geometry>
            <material name="red"><color rgba="1.0 0.0 0.0 1.0"/></material>
        </visual>
    </link>
    <link name="base_link">
        <visual>
            <geometry><box size="1 1 1"/></geometry>
            <material name="red"/>
        </visual>
    </link>
    <joint name="wheel_joint" type="continuous">
        <parent link="base_link"/>
        <child link="wheel"/>
    </joint>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(urdf, builder)
        self.assertEqual(builder.shape_count, 2)
        # base_link is the root, so its visual is imported before the wheel's defines the material.
        self.assertEqual(builder.body_label[builder.shape_body[0]], "inline_named_mat_test/base_link")
        for i in range(2):
            self.assertEqual(tuple(builder.shape_color[i]), (1.0, 0.0, 0.0), f"shape {i}")

    def test_inline_named_material_keeps_first_imported_definition(self):
        """Resolve a name that several links define to the definition imported first, not the first in the file."""
        urdf = """
<robot name="duplicate_named_mat_test">
    <link name="wheel">
        <visual>
            <geometry><sphere radius="0.5"/></geometry>
            <material name="paint"><color rgba="1.0 0.0 0.0 1.0"/></material>
        </visual>
    </link>
    <link name="base_link">
        <visual>
            <geometry><box size="1 1 1"/></geometry>
            <material name="paint"><color rgba="0.0 1.0 0.0 1.0"/></material>
        </visual>
        <visual>
            <geometry><box size="2 2 2"/></geometry>
            <material name="paint"/>
        </visual>
    </link>
    <joint name="wheel_joint" type="continuous">
        <parent link="base_link"/>
        <child link="wheel"/>
    </joint>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(urdf, builder)
        colors = {"base_link": [], "wheel": []}
        for body, color in zip(builder.shape_body, builder.shape_color, strict=True):
            colors[builder.body_label[body].rsplit("/", 1)[-1]].append(tuple(color))
        self.assertEqual(colors["base_link"], [(0.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
        self.assertEqual(colors["wheel"], [(1.0, 0.0, 0.0)])

    def test_inline_named_material_defined_on_collision_shape(self):
        """Resolve names defined on collision shapes, keeping the first definition in import order."""
        template = """
<robot name="collision_named_mat_test">
    <link name="wheel">
        {wheel}
    </link>
    <link name="base_link">
        {base}
    </link>
    <joint name="wheel_joint" type="continuous">
        <parent link="base_link"/>
        <child link="wheel"/>
    </joint>
</robot>
"""
        box = "<geometry><box size='1 1 1'/></geometry>"
        red = "<material name='paint'><color rgba='1.0 0.0 0.0 1.0'/></material>"
        green = "<material name='paint'><color rgba='0.0 1.0 0.0 1.0'/></material>"
        reference = "<material name='paint'/>"
        r, g = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
        # The shapes of base_link are imported first. Each case lists the colors in import order.
        cases = {
            "collision defined first": (
                f"<collision>{box}{green}</collision>",
                f"<visual>{box}{red}</visual><visual>{box}{reference}</visual>",
                {},
                [g, r, g],
            ),
            "collision defined last": (
                f"<visual>{box}{reference}</visual>",
                f"<collision>{box}{red}</collision>",
                {},
                [r, r],
            ),
            "collision not imported": (
                f"<collision>{box}{green}</collision>",
                f"<visual>{box}{red}</visual><visual>{box}{reference}</visual>",
                {"parse_visuals_as_colliders": True},
                [r, r],
            ),
            "visual without geometry": (
                f"<visual>{red}</visual><visual>{box}{green}</visual>",
                f"<visual>{box}{reference}</visual>",
                {},
                [g, g],
            ),
        }
        for name, (base, wheel, options, expected) in cases.items():
            with self.subTest(name):
                builder = newton.ModelBuilder()
                builder.add_urdf(template.format(base=base, wheel=wheel), **options)
                self.assertEqual([tuple(color) for color in builder.shape_color], expected)

    @requires("trimesh")
    def test_named_material_color_on_mesh(self):
        """Robot-level named materials should resolve to colors on mesh shapes."""
        urdf = """
<robot name="mesh_named_mat_test">
    <material name="red"><color rgba="1.0 0.0 0.0 1.0"/></material>
    <link name="base_link">
        <visual>
            <geometry><mesh filename="cube.obj"/></geometry>
            <material name="red"/>
        </visual>
    </link>
</robot>
"""
        builder = newton.ModelBuilder()
        parse_urdf(urdf, builder, {"cube.obj": MESH_OBJ})
        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(tuple(builder.shape_color[0]), (1.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
