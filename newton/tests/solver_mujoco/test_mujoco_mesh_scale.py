# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, missing_modules, requires


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    tris = vertices[faces]
    return float(np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0)


def _wedge_mesh_data() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.2],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int32,
    )
    return vertices, faces


@requires(*MUJOCO_MODULES)
class TestSolverMuJoCoMirroredMeshScale(unittest.TestCase):
    def test_mirrored_mesh_scales_preserve_outward_winding(self):
        """Preserve outward face winding when exporting mirrored or negatively scaled meshes."""
        vertices, faces = _wedge_mesh_data()
        base_volume = _signed_volume(vertices, faces)
        self.assertGreater(base_volume, 0.0)

        scales = (
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (-1.0, -1.0, 1.0),
            (-1.0, -1.0, -1.0),
            (2.0, -1.5, 3.0),
            (-2.0, -1.5, -3.0),
        )
        for add_convex_hull in (False, True):
            for scale in scales:
                with self.subTest(add_convex_hull=add_convex_hull, scale=scale):
                    mesh = newton.Mesh(vertices=vertices.copy(), indices=faces.copy(), compute_inertia=False)
                    orig_indices = mesh.indices.copy()

                    builder = newton.ModelBuilder()
                    body = builder.add_link(mass=1.0, com=wp.vec3(), inertia=wp.mat33(np.eye(3)))
                    add_shape = builder.add_shape_convex_hull if add_convex_hull else builder.add_shape_mesh
                    add_shape(
                        body=body,
                        mesh=mesh,
                        scale=scale,
                        cfg=newton.ModelBuilder.ShapeConfig(density=0.0),
                    )
                    joint = builder.add_joint_free(child=body)
                    builder.add_articulation([joint])
                    model = builder.finalize(device="cpu")

                    solver = SolverMuJoCo(model, use_mujoco_cpu=True)

                    self.assertEqual(solver.mj_model.nmesh, 1)
                    vol = _signed_volume(solver.mj_model.mesh_vert, solver.mj_model.mesh_face)
                    expected_vol = base_volume * abs(scale[0] * scale[1] * scale[2])
                    self.assertAlmostEqual(vol, expected_vol, places=6)
                    np.testing.assert_array_equal(mesh.indices, orig_indices)

    def test_zero_mesh_scale_still_raises(self):
        """Reject meshes with a zero scale factor instead of exporting degenerate geometry."""
        vertices, faces = _wedge_mesh_data()
        mesh = newton.Mesh(vertices=vertices, indices=faces, compute_inertia=False)

        builder = newton.ModelBuilder()
        body = builder.add_link(mass=1.0, com=wp.vec3(), inertia=wp.mat33(np.eye(3)))
        builder.add_shape_mesh(
            body=body,
            mesh=mesh,
            scale=(0.0, 0.0, 0.0),
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0),
        )
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        model = builder.finalize(device="cpu")

        with self.assertRaises(ValueError):
            SolverMuJoCo(model, use_mujoco_cpu=True)

    def test_mirrored_mesh_site_compiles(self):
        """Compile mesh sites with negative scale factors to positive site extents."""
        vertices, faces = _wedge_mesh_data()
        for scale in ((-1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)):
            with self.subTest(scale=scale):
                mesh = newton.Mesh(vertices=vertices, indices=faces, compute_inertia=False)
                builder = newton.ModelBuilder()
                body = builder.add_link(mass=1.0, com=wp.vec3(), inertia=wp.mat33(np.eye(3)))
                builder.add_shape_sphere(body=body, radius=0.1)
                builder.add_shape_mesh(
                    body=body,
                    mesh=mesh,
                    scale=scale,
                    cfg=newton.ModelBuilder.ShapeConfig(
                        density=0.0,
                        is_site=True,
                        has_shape_collision=False,
                        has_particle_collision=False,
                        collision_group=0,
                    ),
                )
                joint = builder.add_joint_free(child=body)
                builder.add_articulation([joint])
                model = builder.finalize(device="cpu")

                solver = SolverMuJoCo(model, use_mujoco_cpu=True, include_sites=True)
                self.assertEqual(solver.mj_model.nsite, 1)
                self.assertGreater(float(solver.mj_model.site_size[0][0]), 0.0)

    @requires("pxr.Usd")
    def test_usd_negative_scale_mesh_exports_outward(self):
        """Export negatively scaled USD collision meshes with outward winding and step them."""
        # Checked after USD, so a schema package that cannot import without pxr still skips.
        if missing_modules(["newton_usd_schemas"]):
            self.skipTest("Requires newton_usd_schemas")
        usd_source = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)
def Xform "World"
{
    def PhysicsScene "physicsScene" {}
    def Mesh "mirrored_wedge" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        float3[] points = [(0, 0, 0), (0.2, 0, 0), (0, 0.2, 0), (0, 0, 0.2)]
        int[] faceVertexCounts = [3, 3, 3, 3]
        int[] faceVertexIndices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]
        float3 xformOp:scale = (-1, 1, 1)
        uniform token[] xformOpOrder = ["xformOp:scale"]
    }
}
"""
        vertices, faces = _wedge_mesh_data()
        expected_vol = _signed_volume(vertices, faces)

        with tempfile.TemporaryDirectory() as tmpdir:
            usd_path = Path(tmpdir) / "mirrored_wedge.usda"
            usd_path.write_text(usd_source, encoding="utf-8")

            builder = newton.ModelBuilder()
            builder.add_usd(str(usd_path))
            body = builder.add_link(
                xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
                mass=1.0,
                com=wp.vec3(),
                inertia=wp.mat33(np.eye(3)),
            )
            builder.add_shape_sphere(body=body, radius=0.05)
            joint = builder.add_joint_free(child=body)
            builder.add_articulation([joint])
            model = builder.finalize(device="cpu")

            solver = SolverMuJoCo(model, use_mujoco_cpu=True)

            self.assertEqual(solver.mj_model.nmesh, 1)
            vol = _signed_volume(solver.mj_model.mesh_vert, solver.mj_model.mesh_face)
            self.assertAlmostEqual(vol, expected_vol, places=6)

            state_in = model.state()
            state_out = model.state()
            control = model.control()
            solver.step(state_in, state_out, control, None, 1.0 / 60.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
