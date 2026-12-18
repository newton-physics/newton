# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for Gaussian visual payloads embedded in deformable bodies."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.sensors import SensorCamera
from newton.tests.unittest_utils import get_test_devices, has_module, requires
from newton.viewer import ViewerFile, ViewerNull


def _soft_builder():
    builder = newton.ModelBuilder()
    builder.add_soft_grid(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=1,
        dim_y=1,
        dim_z=1,
        cell_x=1.0,
        cell_y=1.0,
        cell_z=1.0,
        density=100.0,
        k_mu=1.0e4,
        k_lambda=1.0e4,
        k_damp=0.0,
    )
    return builder


def _quat_matrix(quaternion):
    x, y, z, w = quaternion
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


class _GaussianProbe(ViewerNull):
    """Record Gaussian assets sent through the ordinary viewer shape path."""

    def __init__(self):
        super().__init__(num_frames=1)
        self.calls = []

    def log_gaussian(self, name, gaussian, xform=None, hidden=False):
        self.calls.append((name, gaussian, hidden))


class TestDeformableVisualGaussianBuilder(unittest.TestCase):
    """Public builder and finalized model behavior."""

    def test_add_tet_bound_gaussian_visual(self):
        """Create a stable model record for a tetrahedron-bound Gaussian field."""
        builder = _soft_builder()
        positions = np.array([[0.2, 0.2, 0.2], [0.4, 0.2, 0.2], [0.2, 0.4, 0.2], [0.2, 0.2, 0.4]], dtype=np.float32)
        gaussian = newton.Gaussian(positions=positions, scales=np.full((4, 3), 0.05, dtype=np.float32))
        index = builder.add_deformable_visual_gaussian(
            gaussian,
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, builder.tet_count),
                parent=np.zeros(4, dtype=np.int32),
                weights=np.full((4, 4), 0.25, dtype=np.float32),
            ),
            label="soft_splats",
        )

        model = builder.finalize()

        self.assertEqual(index, 0)
        self.assertEqual(model.deformable_visual_gaussian_count, 1)
        visual = model.deformable_visual_gaussians[index]
        self.assertIsInstance(visual, newton.geometry.DeformableVisualGaussian)
        self.assertIs(visual.gaussian, gaussian)
        self.assertEqual(visual.kind, newton.geometry.DeformableVisualMesh.Kind.TETRAHEDRON)
        self.assertEqual(visual.count, 4)
        self.assertEqual(visual.label, "soft_splats")
        self.assertEqual(visual.index, index)
        self.assertEqual(visual.world, -1)
        self.assertEqual(model.shape_world.numpy()[visual.shape], -1)

    def test_gaussian_visual_uses_active_world(self):
        """Keep each visual and backing shape in the world that owns its drivers."""
        prototype = _soft_builder()
        builder = newton.ModelBuilder()
        gaussian = newton.Gaussian(positions=np.array([[0.2, 0.2, 0.2]], dtype=np.float32))
        for _ in range(2):
            builder.begin_world()
            tet_start = builder.tet_count
            builder.add_builder(prototype)
            builder.add_deformable_visual_gaussian(
                gaussian, binding=newton.geometry.GaussianBinding.Tetrahedron(tet_range=(tet_start, builder.tet_count))
            )
            builder.end_world()

        model = builder.finalize(device="cpu")
        self.assertEqual([visual.world for visual in model.deformable_visual_gaussians], [0, 1])
        np.testing.assert_array_equal(model.shape_world.numpy(), [0, 1])

    def test_replicate_offsets_gaussian_drivers(self):
        """Keep independent bindings across copy modes while sharing rest appearance."""
        source = _soft_builder()
        positions = np.array([[0.2, 0.2, 0.2], [0.4, 0.2, 0.2]], dtype=np.float32)
        gaussian = newton.Gaussian(positions=positions, scales=np.full((2, 3), 0.05, dtype=np.float32))
        source.add_deformable_visual_gaussian(
            gaussian,
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, source.tet_count),
                parent=np.array([0, 1], dtype=np.int32),
                weights=np.full((2, 4), 0.25, dtype=np.float32),
            ),
            label="soft_splats",
        )

        for mode, worlds in (("separate_worlds", [0, 1]), ("shared_world", [0, 0]), ("global", [-1, -1])):
            with self.subTest(mode=mode):
                builder = newton.ModelBuilder()
                if mode == "shared_world":
                    builder.begin_world()
                builder.replicate(
                    source, copy_count=2, separate_worlds=mode == "separate_worlds", label_prefixes=["", "copy"]
                )
                if mode == "shared_world":
                    builder.end_world()
                model = builder.finalize(device="cpu")
                self.assertEqual(model.deformable_visual_gaussian_count, 2)
                self.assertEqual(
                    [visual.label for visual in model.deformable_visual_gaussians], ["soft_splats", "copy/soft_splats"]
                )
                self.assertEqual([visual.world for visual in model.deformable_visual_gaussians], worlds)
                np.testing.assert_array_equal(model.shape_world.numpy(), worlds)
                for i, visual in enumerate(model.deformable_visual_gaussians):
                    np.testing.assert_array_equal(visual.parent.numpy(), np.array([0, 1]) + i * source.tet_count)
                    self.assertIs(visual.gaussian, gaussian)

    def test_rejects_gaussian_visual_from_closed_world(self):
        """Reject late attachment without leaving a global shape or visual behind."""
        prototype = _soft_builder()
        builder = newton.ModelBuilder()
        builder.add_world(prototype)
        gaussian = newton.Gaussian(positions=np.array([[0.2, 0.2, 0.2]], dtype=np.float32))

        with self.assertRaisesRegex(ValueError, "current world is -1"):
            builder.add_deformable_visual_gaussian(
                gaussian, binding=newton.geometry.GaussianBinding.Tetrahedron(tet_range=(0, builder.tet_count))
            )

        model = builder.finalize(device="cpu")
        self.assertEqual(model.shape_count, 0)
        self.assertEqual(model.deformable_visual_gaussian_count, 0)
        self.assertEqual(model.tet_count, prototype.tet_count)
        np.testing.assert_array_equal(model.particle_q.numpy(), prototype.particle_q)

    def test_rejects_gaussian_drivers_outside_current_world(self):
        """Reject earlier-world and mixed-world bindings before adding a shape."""
        prototype = _soft_builder()
        for case in ("other_world_active", "other_world_closed", "mixed_drivers"):
            with self.subTest(case=case):
                builder = newton.ModelBuilder()
                builder.add_world(prototype)
                builder.begin_world()
                builder.add_builder(prototype)
                if case == "other_world_closed":
                    builder.end_world()
                parents = [0, prototype.tet_count] if case == "mixed_drivers" else [0]
                gaussian = newton.Gaussian(positions=np.full((len(parents), 3), 0.2, dtype=np.float32))

                with self.assertRaisesRegex(ValueError, "same world scope"):
                    builder.add_deformable_visual_gaussian(
                        gaussian,
                        binding=newton.geometry.GaussianBinding.Tetrahedron(
                            tet_range=(0, builder.tet_count),
                            parent=parents,
                            weights=np.full((len(parents), 4), 0.25, dtype=np.float32),
                        ),
                    )

                if builder.current_world != -1:
                    builder.end_world()
                model = builder.finalize(device="cpu")
                self.assertEqual(model.shape_count, 0)
                self.assertEqual(model.deformable_visual_gaussian_count, 0)

    def test_rejects_invalid_gaussian_visual_data(self):
        """Reject malformed appearance and unsupported bindings before finalization."""
        builder = _soft_builder()
        positions = np.array([[0.2, 0.2, 0.2]], dtype=np.float32)
        bad_sh = np.array([[np.nan, 0.0, 0.0]], dtype=np.float32)
        gaussian = newton.Gaussian(positions=positions, sh_coeffs=bad_sh)

        with self.assertRaisesRegex(ValueError, "Gaussian data must be finite"):
            builder.add_deformable_visual_gaussian(
                gaussian,
                binding=newton.geometry.GaussianBinding.Tetrahedron(
                    tet_range=(0, builder.tet_count), parent=[0], weights=np.full((1, 4), 0.25, dtype=np.float32)
                ),
            )

        gaussian = newton.Gaussian(positions=positions)
        with self.assertRaisesRegex(TypeError, "binding must be GaussianBinding.Tetrahedron"):
            builder.add_deformable_visual_gaussian(
                gaussian,
                binding="particle",
            )

    def test_viewer_omits_static_copy_of_deformable_gaussian(self):
        """Do not draw an undeformed rest copy through the ordinary shape path."""
        builder = _soft_builder()
        ordinary = newton.Gaussian(positions=np.array([[2.0, 0.0, 0.0]], dtype=np.float32))
        builder.add_shape_gaussian(-1, gaussian=ordinary)

        visual_gaussian = newton.Gaussian(positions=np.array([[0.2, 0.2, 0.2]], dtype=np.float32))
        builder.add_deformable_visual_gaussian(
            visual_gaussian,
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, builder.tet_count), parent=[0], weights=np.full((1, 4), 0.25, dtype=np.float32)
            ),
        )
        model = builder.finalize()
        viewer = _GaussianProbe()
        viewer.show_gaussians = True
        viewer.set_model(model)

        viewer.log_state(model.state())

        visible = [gaussian for _name, gaussian, hidden in viewer.calls if not hidden]
        self.assertEqual(visible, [ordinary])


@requires("pxr.Usd")
class TestDeformableVisualGaussianUSDImport(unittest.TestCase):
    """USD Gaussian graphics embedded in a volume deformable."""

    @staticmethod
    def _stage():
        """Create a meter-scale, Z-up in-memory stage."""
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        return stage

    @staticmethod
    def _add_volume(stage, path, x=0.0):
        """Add one volume body containing a single tetrahedron."""
        from pxr import UsdGeom

        body = UsdGeom.Xform.Define(stage, path)
        body.GetPrim().AddAppliedSchema("PhysicsDeformableBodyAPI")
        tet = UsdGeom.TetMesh.Define(stage, f"{path}/Sim")
        tet.CreatePointsAttr([(x, 0.0, 0.0), (x + 1.0, 0.0, 0.0), (x, 1.0, 0.0), (x, 0.0, 1.0)])
        tet.CreateTetVertexIndicesAttr([(0, 1, 2, 3)])
        tet.GetPrim().AddAppliedSchema("PhysicsVolumeDeformableSimAPI")
        tet.GetPrim().AddAppliedSchema("PhysicsCollisionAPI")
        return tet

    @staticmethod
    def _add_surface(stage, path):
        """Add a single-triangle surface body."""
        from pxr import Sdf, UsdGeom

        UsdGeom.Xform.Define(stage, path).GetPrim().AddAppliedSchema("PhysicsDeformableBodyAPI")
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/Sim")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        mesh.GetPrim().AddAppliedSchema("PhysicsSurfaceDeformableSimAPI")
        mesh.GetPrim().AddAppliedSchema("PhysicsCollisionAPI")
        mesh.GetPrim().CreateAttribute("physics:thicknesses", Sdf.ValueTypeNames.FloatArray).Set([0.001])
        mesh.GetPrim().CreateAttribute("physics:thicknesses:elementType", Sdf.ValueTypeNames.Token).Set("constant")
        return mesh

    @staticmethod
    def _add_gaussian(stage, path, positions, *, parent=None, weights=None, triangle=False):
        """Add one Gaussian field with optional authored embedding data."""
        from pxr import Sdf

        gaussian = stage.DefinePrim(path, "ParticleField3DGaussianSplat")
        gaussian.CreateAttribute("positions", Sdf.ValueTypeNames.Point3fArray).Set(positions)
        gaussian.CreateAttribute("scales", Sdf.ValueTypeNames.Float3Array).Set([(0.05, 0.04, 0.03)] * len(positions))
        if parent is not None:
            name = "triIndices" if triangle else "tetIndices"
            gaussian.CreateAttribute(f"newton:deformableSkin:{name}", Sdf.ValueTypeNames.IntArray).Set(parent)
        if weights is not None:
            dtype = Sdf.ValueTypeNames.Float3Array if triangle else Sdf.ValueTypeNames.Float4Array
            gaussian.CreateAttribute("newton:deformableSkin:influenceWeights", dtype).Set(weights)
        return gaussian

    def test_imports_authored_tet_embedding_without_static_duplicate(self):
        """Import authored Gaussian bindings through the public USD path."""
        stage = self._stage()
        self._add_volume(stage, "/World/Bear")
        self._add_gaussian(
            stage,
            "/World/Bear/Gaussian",
            [(0.1, 0.1, 0.1), (0.4, 0.2, 0.1)],
            parent=[0, 0],
            weights=[(0.7, 0.1, 0.1, 0.1), (0.3, 0.4, 0.2, 0.1)],
        )

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, root_path="/World")
        model = builder.finalize()

        self.assertEqual(model.deformable_visual_gaussian_count, 1)
        visual = model.deformable_visual_gaussians[0]
        self.assertEqual(visual.graphics_path, "/World/Bear/Gaussian")
        self.assertEqual(visual.sim_path, "/World/Bear/Sim")
        np.testing.assert_array_equal(visual.parent.numpy(), [0, 0])
        np.testing.assert_allclose(visual.weights.numpy(), [[0.7, 0.1, 0.1, 0.1], [0.3, 0.4, 0.2, 0.1]])
        self.assertEqual(result["path_shape_map"], {"/World/Bear/Gaussian": visual.shape})

        subtree = newton.ModelBuilder()
        subtree.add_usd(stage, root_path="/World/Bear/Sim")
        self.assertEqual(subtree.finalize(device="cpu").deformable_visual_gaussian_count, 0)

    def test_local_tet_indices_rebase_across_multiple_volume_bodies(self):
        """Rebase each field's local USD tet indices into the shared builder."""
        stage = self._stage()
        for name, x in (("Bear", 0.0), ("Rabbit", 2.0)):
            self._add_volume(stage, f"/World/{name}", x)
            self._add_gaussian(
                stage,
                f"/World/{name}/Gaussian",
                [(x + 0.2, 0.2, 0.2)],
                parent=[0],
                weights=[(0.4, 0.2, 0.2, 0.2)],
            )

        builder = newton.ModelBuilder()
        builder.add_usd(stage, root_path="/World")
        model = builder.finalize()

        self.assertEqual(model.deformable_visual_gaussian_count, 2)
        self.assertEqual([visual.parent.numpy().tolist() for visual in model.deformable_visual_gaussians], [[0], [1]])

    def test_computes_embedding_when_usd_omits_skinning_data(self):
        """Use Gaussian centers to compute a binding when no weights are authored."""
        stage = self._stage()
        self._add_volume(stage, "/World/Bear")
        self._add_gaussian(stage, "/World/Bear/Gaussian", [(0.25, 0.25, 0.25)])
        self._add_surface(stage, "/World/Cloth")
        self._add_gaussian(stage, "/World/Cloth/Gaussian", [(0.25, 0.25, 0.0)])

        builder = newton.ModelBuilder()
        builder.add_particle(wp.vec3(10.0), wp.vec3(0.0), 1.0)
        builder.add_usd(stage, root_path="/World")
        model = builder.finalize(device="cpu")
        visual, surface = model.deformable_visual_gaussians

        np.testing.assert_array_equal(visual.parent.numpy(), [0])
        np.testing.assert_allclose(visual.weights.numpy(), [[0.25, 0.25, 0.25, 0.25]])
        self.assertEqual(surface.kind, newton.geometry.DeformableVisualMesh.Kind.TRIANGLE)
        np.testing.assert_allclose(surface.weights.numpy(), [[0.5, 0.25, 0.25, 0.0]])

    def test_authored_embedding_follows_retained_tetrahedra(self):
        """Remap surviving USD tet IDs and skip visuals bound to a removed tet."""
        from pxr import Sdf

        unit = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.float32)
        points = np.concatenate([unit + np.array([2 * i, 0, 0]) for i in range(3)])
        for with_rest in (False, True):
            with self.subTest(with_rest=with_rest):
                stage = self._stage()
                tet = self._add_volume(stage, "/World/Toy")
                tet.GetPointsAttr().Set(points.tolist())
                tet.GetTetVertexIndicesAttr().Set([(0, 2, 1, 3), (4, 5, 6, 7), (8, 9, 10, 11)])
                if with_rest:
                    tet.GetPrim().CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray).Set(
                        points.tolist()
                    )
                    tet.GetPrim().CreateAttribute("physics:restTetVertexIndices", Sdf.ValueTypeNames.Int4Array).Set(
                        np.arange(12).reshape(3, 4).tolist()
                    )
                for name, parent in (("Kept", 1), ("Last", 2), ("Removed", 0)):
                    self._add_gaussian(
                        stage,
                        f"/World/Toy/{name}",
                        [(2 * parent + 0.25, 0.25, 0.25)],
                        parent=[parent],
                        weights=[(0.25,) * 4],
                    )
                builder = _soft_builder()
                tet_start, particle_start = builder.tet_count, builder.particle_count
                with self.assertLogs("newton", level="WARNING") as logs:
                    result = builder.add_usd(stage)
                model = builder.finalize(device="cpu")
                fields = model.deformable_visual_gaussians
                self.assertEqual([field.label for field in fields], ["/World/Toy/Kept", "/World/Toy/Last"])
                np.testing.assert_array_equal(fields[0].parent.numpy(), [tet_start])
                np.testing.assert_array_equal(fields[1].parent.numpy(), [tet_start + 1])
                self.assertNotIn("/World/Toy/Removed", result["path_shape_map"])
                self.assertIn("tetrahedron skipped during volume import", "\n".join(logs.output))

                state = model.state()
                visuals = newton.geometry.DeformableVisuals(model).update(state)
                before = visuals.gaussian_transforms.numpy()[:, :3].copy()
                moved = state.particle_q.numpy().copy()
                moved[particle_start + 4 : particle_start + 8, 2] += 1.0
                state.particle_q.assign(moved)
                visuals.update(state)
                expected = before.copy()
                expected[0, 2] += 1.0
                np.testing.assert_allclose(visuals.gaussian_transforms.numpy()[:, :3], expected, atol=1e-6)

    def test_malformed_embedding_is_skipped_without_static_fallback(self):
        """Do not leave a frozen Gaussian when the deformable binding is malformed."""
        stage = self._stage()
        self._add_volume(stage, "/World/Bear")
        self._add_gaussian(stage, "/World/Bear/Gaussian", [(0.25, 0.25, 0.25)], parent=[0])

        builder = newton.ModelBuilder()
        with self.assertLogs("newton", level="WARNING") as logs:
            result = builder.add_usd(stage, root_path="/World")
        self.assertIn("must be authored together", "\n".join(logs.output))

        self.assertEqual(builder.finalize().deformable_visual_gaussian_count, 0)
        self.assertNotIn("/World/Bear/Gaussian", result["path_shape_map"])

    def test_load_visual_shapes_false_skips_gaussian_visual(self):
        """Honor the shared visual-shape loading flag."""
        stage = self._stage()
        self._add_volume(stage, "/World/Bear")
        self._add_gaussian(stage, "/World/Bear/Gaussian", [(0.25, 0.25, 0.25)])

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage, root_path="/World", load_visual_shapes=False)

        self.assertEqual(builder.finalize().deformable_visual_gaussian_count, 0)
        self.assertNotIn("/World/Bear/Gaussian", result["path_shape_map"])

    def test_replicates_imported_gaussian_paths_and_drivers(self):
        """Rebase USD ownership and tet drivers into replicated worlds."""
        stage = self._stage()
        self._add_volume(stage, "/World/envs/env_0/Bear")
        self._add_gaussian(
            stage,
            "/World/envs/env_0/Bear/Gaussian",
            [(0.25, 0.25, 0.25)],
            parent=[0],
            weights=[(0.25, 0.25, 0.25, 0.25)],
        )
        template = newton.ModelBuilder()
        template.add_usd(stage, root_path="/World/envs/env_0")

        builder = newton.ModelBuilder()
        builder.replicate(
            template,
            2,
            source_path_prefix="/World/envs/env_0",
            destination_path_prefixes=["/World/envs/env_0", "/World/envs/env_1"],
        )
        model = builder.finalize()

        self.assertEqual(model.deformable_visual_gaussian_count, 2)
        self.assertEqual([visual.world for visual in model.deformable_visual_gaussians], [0, 1])
        self.assertEqual([visual.parent.numpy().tolist() for visual in model.deformable_visual_gaussians], [[0], [1]])
        self.assertEqual(
            [visual.graphics_path for visual in model.deformable_visual_gaussians],
            ["/World/envs/env_0/Bear/Gaussian", "/World/envs/env_1/Bear/Gaussian"],
        )
        self.assertNotEqual(model.deformable_visual_gaussians[0].shape, model.deformable_visual_gaussians[1].shape)

    def test_nonuniform_usd_transform_preserves_gaussian_covariance(self):
        """Bake an affine prim transform into rotated anisotropic splats exactly."""
        from pxr import Gf, Sdf, UsdGeom

        stage = self._stage()
        self._add_volume(stage, "/World/Bear")
        UsdGeom.Xformable(stage.GetPrimAtPath("/World/Bear")).AddScaleOp().Set((2.0, 1.0, 0.5))
        gaussian = self._add_gaussian(stage, "/World/Bear/Gaussian", [(0.2, 0.2, 0.2)])
        angle = math.radians(45.0)
        local_rotation = np.array([0.0, 0.0, math.sin(0.5 * angle), math.cos(0.5 * angle)], dtype=np.float32)
        gaussian.CreateAttribute("orientations", Sdf.ValueTypeNames.QuatfArray).Set(
            [Gf.Quatf(float(local_rotation[3]), Gf.Vec3f(*[float(value) for value in local_rotation[:3]]))]
        )
        local_scale = np.array([0.12, 0.04, 0.02], dtype=np.float32)
        gaussian.GetAttribute("scales").Set([Gf.Vec3f(*[float(value) for value in local_scale])])
        radiance = gaussian.CreateAttribute("radiance:sphericalHarmonicsCoefficients", Sdf.ValueTypeNames.Float3Array)
        radiance.Set([(0.0, -0.5, 0.5)])
        radiance.SetColorSpace("lin_rec709_scene")

        builder = newton.ModelBuilder()
        builder.add_usd(stage, root_path="/World")
        imported = builder.finalize().deformable_visual_gaussians[0].gaussian
        self.assertEqual(imported.sh_color_space, newton.utils.ColorSpace.LINEAR)
        np.testing.assert_allclose(imported.sh_coeffs, [[0.0, -0.5, 0.5]])

        linear = np.diag([2.0, 1.0, 0.5]).astype(np.float32)
        local_axes = _quat_matrix(local_rotation) @ np.diag(local_scale)
        expected_covariance = linear @ local_axes @ local_axes.T @ linear.T
        imported_axes = _quat_matrix(imported.rotations[0]) @ np.diag(imported.scales[0])
        np.testing.assert_allclose(imported_axes @ imported_axes.T, expected_covariance, rtol=1.0e-5, atol=1.0e-7)

    def test_rest_shape_does_not_change_initial_visual_covariance(self):
        """Without a bind pose, render the authored splats despite a different physics rest shape."""
        from pxr import Sdf

        stage = self._stage()
        tet = self._add_volume(stage, "/World/Bear")
        rest = np.asarray(tet.GetPointsAttr().Get()) * 0.5
        tet.GetPrim().CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray).Set(rest.tolist())
        self._add_gaussian(stage, "/World/Bear/Gaussian", [(0.2, 0.2, 0.2)])
        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.tet_poses.numpy()[0], 2.0 * np.eye(3))
        visuals = newton.geometry.DeformableVisuals(model)
        state = model.state()
        for stretch in (1.0, 1.5):
            state.particle_q.assign(model.particle_q.numpy() * stretch)
            visuals.update(state)
            transform = visuals.get_gaussian_transforms(0).numpy()[0]
            scales = visuals.get_gaussian_scales(0).numpy()[0]
            np.testing.assert_allclose(transform[:3], np.full(3, 0.2 * stretch), atol=1.0e-6)
            axes = _quat_matrix(transform[3:]) @ np.diag(scales)
            expected = np.diag((stretch * np.array([0.05, 0.04, 0.03])) ** 2)
            np.testing.assert_allclose(axes @ axes.T, expected, atol=1.0e-7)

    def test_simulation_bind_pose_drives_centers_and_covariance(self):
        """Keep visual reference geometry separate from the simulation's rest tet."""
        from pxr import Sdf, UsdGeom

        bind = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        center = np.array([0.2, 0.2, 0.2])
        # Stretch, rotate, and shear. The covariance must follow all three.
        motion = np.array([[0, -1, 0], [2, 0.3, 0], [0, 0, 0.5]])
        translation = np.array([0, 0, 3])
        placement = np.diag([1.5, 1.0, 0.8])
        for authored in (False, True):
            with self.subTest(authored=authored):
                stage = self._stage()
                tet = self._add_volume(stage, "/World/Bear")
                tet.GetPointsAttr().Set((bind @ motion.T + translation).tolist())
                prim = tet.GetPrim()
                prim.CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray).Set(
                    (bind * 0.5).tolist()
                )
                prim.AddAppliedSchema("PhysicsDeformablePoseAPI:bind")
                prim.CreateAttribute("physics:deformablePose:bind:purposes", Sdf.ValueTypeNames.TokenArray).Set(
                    ["bindPose"]
                )
                prim.CreateAttribute("physics:deformablePose:bind:points", Sdf.ValueTypeNames.Point3fArray).Set(
                    bind.tolist()
                )
                UsdGeom.Xformable(stage.GetPrimAtPath("/World/Bear")).AddScaleOp().Set((1.5, 1.0, 0.8))
                self._add_gaussian(
                    stage,
                    "/World/Bear/Gaussian",
                    [tuple(center)],
                    parent=[0] if authored else None,
                    weights=[(0.4, 0.2, 0.2, 0.2)] if authored else None,
                )
                template = newton.ModelBuilder()
                template.add_usd(stage)
                physics_only = newton.ModelBuilder()
                physics_only.add_usd(stage, load_visual_shapes=False)
                np.testing.assert_array_equal(template.tet_poses, physics_only.tet_poses)
                builder = newton.ModelBuilder()
                builder.add_world(template)
                builder.add_world(template, xform=wp.transform(wp.vec3(4, 0, 0), wp.quat_identity()))
                model = builder.finalize()
                visuals = newton.geometry.DeformableVisuals(model)
                visuals.update(model.state())
                for i in range(2):
                    transform = visuals.get_gaussian_transforms(i).numpy()[0]
                    scales = visuals.get_gaussian_scales(i).numpy()[0]
                    expected_center = placement @ (motion @ center + translation) + [4 * i, 0, 0]
                    np.testing.assert_allclose(transform[:3], expected_center, atol=2.0e-6)
                    axes = _quat_matrix(transform[3:]) @ np.diag(scales)
                    expected_axes = placement @ motion @ np.diag([0.05, 0.04, 0.03])
                    np.testing.assert_allclose(axes @ axes.T, expected_axes @ expected_axes.T, atol=1.0e-7, rtol=1.0e-4)

    def test_recording_restores_gaussian_visual_and_camera(self):
        """Preserve skinned geometry, color spaces, and RGB/depth output during playback."""
        from pxr import Sdf

        stage = self._stage()
        tet = self._add_volume(stage, "/World/Soft")
        bind = np.asarray(tet.GetPointsAttr().Get())
        tet.GetPointsAttr().Set((bind * 2).tolist())
        tet.GetPrim().AddAppliedSchema("PhysicsDeformablePoseAPI:bind")
        tet.GetPrim().CreateAttribute("physics:deformablePose:bind:purposes", Sdf.ValueTypeNames.TokenArray).Set(
            ["bindPose"]
        )
        tet.GetPrim().CreateAttribute("physics:deformablePose:bind:points", Sdf.ValueTypeNames.Point3fArray).Set(
            bind.tolist()
        )
        self._add_surface(stage, "/World/Cloth")
        for body, name, x, color_space in (
            ("Soft", "Gaussian", 0.2, "lin_rec709_scene"),
            ("Cloth", "SRGB", 0.5, "srgb_rec709_scene"),
        ):
            gaussian = self._add_gaussian(
                stage,
                f"/World/{body}/{name}",
                [(x, 0.2, 0.2)],
                parent=[0] if body == "Cloth" else None,
                weights=[(0.3, 0.5, 0.2)] if body == "Cloth" else None,
                triangle=body == "Cloth",
            )
            radiance = gaussian.CreateAttribute(
                "radiance:sphericalHarmonicsCoefficients", Sdf.ValueTypeNames.Float3Array
            )
            radiance.Set([(0.0, -0.5, 0.5)])
            radiance.SetColorSpace(color_space)
        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(3, 0, 0), wp.quat_identity()))
        builder.add_deformable_visual_mesh(
            [[0, 0, 0], [2, 0, 0], [0, 2, 0]], [0, 1, 2], kind="particle", parent=[0, 1, 2]
        )
        model = builder.finalize()
        state = model.state()
        state.particle_q.assign(state.particle_q.numpy() + np.array([0, 0, 0.2]))
        expected = newton.geometry.DeformableVisuals(model)
        expected.update(state)

        def camera_images(render_model, render_state):
            shape_sources = render_model.shape_source_ptr.numpy().copy()
            sensor = SensorCamera(
                render_model,
                deformable_surface_mode=SensorCamera.DeformableSurfaceMode.VISUAL_ONLY,
                default_render_config=SensorCamera.RenderConfig(
                    enable_particles=False,
                    gaussians_mode=SensorCamera.GaussianRenderMode.QUALITY,
                    max_distance=10.0,
                ),
            )
            np.testing.assert_array_equal(render_model.shape_source_ptr.numpy(), shape_sources)
            rays = sensor.compute_camera_rays_pinhole(16, 16, device=render_model.device, fov=math.radians(40))
            cameras = wp.array(
                [wp.transform(wp.vec3(0.4, 0.4, 3), wp.quat_identity())], dtype=wp.transform, device=render_model.device
            )
            depth = sensor.allocate_image_depth(render_model.world_count, 16, 16)
            rgb = sensor.allocate_image_color_hdr(render_model.world_count, 16, 16)
            sensor.update(render_state, cameras, rays, depth_image=depth, hdr_color_image=rgb)
            if render_model.device.is_cuda:
                before = rgb.numpy().copy()
                with wp.ScopedCapture(device=render_model.device) as capture:
                    sensor.update(render_state, cameras, rays, depth_image=depth, hdr_color_image=rgb)
                wp.capture_launch(capture.graph)
                np.testing.assert_allclose(rgb.numpy(), before, atol=1e-6)
            np.testing.assert_array_equal(render_model.shape_source_ptr.numpy(), shape_sources)
            return depth.numpy(), rgb.numpy()

        expected_depth, expected_rgb = camera_images(model, state)
        self.assertGreater(np.max(expected_rgb), 0.0)
        self.assertGreater(np.max(np.ptp(expected_rgb, axis=-1)), 0.01)
        for suffix in (".json", ".bin"):
            with self.subTest(format=suffix), tempfile.TemporaryDirectory() as directory:
                if suffix == ".bin" and not has_module("cbor2"):
                    self.skipTest("CBOR recording requires optional cbor2")
                path = str(Path(directory) / f"recording{suffix}")
                recorder = ViewerFile(path, auto_save=False)
                recorder.set_model(model)
                recorder.log_state(state)
                recorder.save_recording()
                playback = ViewerFile(path)
                playback.load_recording()
                restored = newton.Model(device=model.device)
                playback.load_model(restored)
                self.assertIsInstance(restored.deformable_visual_gaussians[0], newton.geometry.DeformableVisualGaussian)
                self.assertEqual(restored.deformable_visual_gaussians[0].graphics_path, "/World/Soft/Gaussian")
                self.assertEqual(
                    restored.deformable_visual_gaussians[1].kind, newton.geometry.DeformableVisualMesh.Kind.TRIANGLE
                )
                self.assertEqual(
                    [visual.gaussian.sh_color_space for visual in restored.deformable_visual_gaussians],
                    [newton.utils.ColorSpace.LINEAR, newton.utils.ColorSpace.SRGB],
                )
                restored_state = restored.state()
                playback.load_state(restored_state, 0)
                ViewerNull().set_model(restored)
                actual = newton.geometry.DeformableVisuals(restored)
                actual.update(restored_state)
                np.testing.assert_allclose(
                    actual.gaussian_transforms.numpy(), expected.gaussian_transforms.numpy(), atol=1.0e-6
                )
                np.testing.assert_allclose(
                    actual.gaussian_scales.numpy(), expected.gaussian_scales.numpy(), atol=1.0e-6
                )
                restored.bvh_build_shapes(restored_state)
                actual_depth, actual_rgb = camera_images(restored, restored_state)
                np.testing.assert_allclose(actual_depth, expected_depth, atol=1.0e-5)
                np.testing.assert_allclose(actual_rgb, expected_rgb, atol=1.0e-5)

                if suffix == ".json":
                    # Older recordings lack this metadata. Use Gaussian's sRGB default.
                    def without_color_space(value):
                        if isinstance(value, dict):
                            value.pop("sh_color_space", None)
                        return value

                    data = json.loads(Path(path).read_text(), object_hook=without_color_space)
                    Path(path).write_text(json.dumps(data))
                    playback.load_recording()
                    legacy = newton.Model(device=model.device)
                    playback.load_model(legacy)
                    self.assertEqual(len(legacy.deformable_visual_gaussians), 2)
                    self.assertTrue(
                        all(
                            v.gaussian.sh_color_space == newton.utils.ColorSpace.SRGB
                            for v in legacy.deformable_visual_gaussians
                        )
                    )


class TestDeformableVisualGaussianEvaluation(unittest.TestCase):
    """Reusable current Gaussian transforms and scales."""

    def test_rotated_first_copy_keeps_prototype_bind_frame(self):
        """Share Gaussian bind data even when the first copy is rotated and translated."""
        source = newton.ModelBuilder()
        for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
            source.add_particle(point, (0, 0, 0), 1.0)
        source.add_tetrahedron(0, 1, 2, 3)
        source.add_triangle(0, 1, 2)
        center = np.array([0.3, 0.2, 0.1])
        scales = np.array([0.04, 0.08, 0.12])
        field = newton.Gaussian(positions=[center], scales=[scales])
        source.add_deformable_visual_gaussian(
            field, binding=newton.geometry.GaussianBinding.Tetrahedron(tet_range=(0, 1))
        )
        source.add_deformable_visual_gaussian(
            field,
            binding=newton.geometry.GaussianBinding.Triangle(
                tri_range=(0, 1), parent=[0], weights=np.array([[0.5, 0.3, 0.2]])
            ),
        )
        xforms = [wp.transform((3, -2, 1), wp.quat(0.5, 0.5, 0.5, 0.5)), wp.transform()]
        builder = newton.ModelBuilder()
        builder.replicate(source, 2, xforms=xforms)
        model = builder.finalize(device="cpu")
        visuals = newton.geometry.DeformableVisuals(model).update(model.state())
        for visual in model.deformable_visual_gaussians:
            with self.subTest(world=visual.world, kind=visual.kind):
                placement = np.asarray(xforms[visual.world])
                rotation = _quat_matrix(placement[3:])
                transform = visuals.get_gaussian_transforms(visual).numpy()[0]
                np.testing.assert_allclose(transform[:3], rotation @ center + placement[:3], atol=1e-6)
                axes = _quat_matrix(transform[3:]) @ np.diag(visuals.get_gaussian_scales(visual).numpy()[0])
                np.testing.assert_allclose(axes @ axes.T, rotation @ np.diag(scales**2) @ rotation.T, atol=1e-6)
                np.testing.assert_allclose(model.shape_transform.numpy()[visual.shape], placement, atol=1e-6)

    def test_triangle_binding_preserves_thickness(self):
        """Mix surface and volume bindings across worlds, including captured updates."""
        prototype = _soft_builder()
        prototype.add_deformable_visual_gaussian(
            newton.Gaussian(positions=[[0.25, 0.25, 0.25]]),
            binding=newton.geometry.GaussianBinding.Tetrahedron(tet_range=(0, prototype.tet_count)),
        )
        first = prototype.particle_count
        for point in ((2, 0, 0), (3, 0, 0), (2, 1, 0)):
            prototype.add_particle(wp.vec3(*point), wp.vec3(0), 1.0)
        triangle = prototype.tri_count
        prototype.add_triangle(first, first + 1, first + 2)
        center = np.array([[2.6, 0.6, 0.2]], dtype=np.float32)
        scales = np.array([[0.08, 0.12, 0.04]], dtype=np.float32)
        prototype.add_deformable_visual_gaussian(
            newton.Gaussian(positions=center, scales=scales),
            binding=newton.geometry.GaussianBinding.Triangle(
                tri_range=(triangle, triangle + 1),
                parent=[triangle],
                weights=np.array([[-0.2, 0.6, 0.6]], dtype=np.float32),
            ),
        )
        builder = newton.ModelBuilder()
        builder.replicate(prototype, 2, spacing=(4, 0, 0))
        for device in get_test_devices():
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                state = model.state()
                rest = state.particle_q.numpy().copy()
                offset = rest[0] - np.asarray(prototype.particle_q[0])
                visuals = newton.geometry.DeformableVisuals(model).update(state)
                baseline = visuals.gaussian_transforms.numpy().copy()
                np.testing.assert_allclose(baseline[1, :3], center[0] + offset, atol=1e-6)
                graph = None
                if device.is_cuda:
                    with wp.ScopedCapture(device=device) as capture:
                        visuals.update(state)
                    graph = capture.graph
                rotation = _quat_matrix(wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.6))
                # In-plane shear/stretch should not scale the normal thickness.
                for deformation in (np.eye(3), rotation, rotation @ np.array([[1.5, 0.2, 0], [0, 0.7, 0], [0, 0, 1]])):
                    positions = rest.copy()
                    positions[first : first + 3] = (
                        (positions[first : first + 3] - offset) @ deformation.T + offset + [0, 0, 0.3]
                    )
                    state.particle_q.assign(positions)
                    if graph is None:
                        visuals.update(state)
                    else:
                        wp.capture_launch(graph)
                    actual = visuals.gaussian_transforms.numpy()
                    np.testing.assert_allclose(actual[[0, 2, 3]], baseline[[0, 2, 3]], atol=1e-6)
                    np.testing.assert_allclose(
                        actual[1, :3], (center @ deformation.T)[0] + offset + [0, 0, 0.3], atol=1e-6
                    )
                    axes = _quat_matrix(actual[1, 3:]) @ np.diag(visuals.gaussian_scales.numpy()[1])
                    expected = deformation @ np.diag(scales[0])
                    np.testing.assert_allclose(axes @ axes.T, expected @ expected.T, atol=1e-6)

    def test_outside_samples_keep_authored_centers(self):
        """Preserve off-proxy samples through affine motion and independent world updates."""
        for device in get_test_devices():
            with self.subTest(device=device):
                source = _soft_builder()
                center = np.array([[1.2, 0.3, 0.4]], dtype=np.float32)
                scales = np.array([[0.05, 0.08, 0.1]], dtype=np.float32)
                with self.assertLogs("newton", level="WARNING"):
                    source.add_deformable_visual_gaussian(
                        newton.Gaussian(center, scales=scales),
                        binding=newton.geometry.GaussianBinding.Tetrahedron(tet_range=(0, source.tet_count)),
                    )
                # Solver rest geometry is independent of the visual bind frame.
                source.tet_poses = [np.asarray(pose) * 2.0 for pose in source.tet_poses]
                builder = newton.ModelBuilder()
                builder.replicate(source, 2, spacing=(3, 0, 0))
                model = builder.finalize(device=device)
                state = model.state()
                rest = state.particle_q.numpy().copy()
                visuals = newton.geometry.DeformableVisuals(model).update(state)
                offsets = rest[:: source.particle_count] - np.asarray(source.particle_q[0])
                np.testing.assert_allclose(visuals.gaussian_transforms.numpy()[:, :3], center + offsets, atol=1e-6)
                graph = None
                if device.is_cuda:
                    with wp.ScopedCapture(device=device) as capture:
                        visuals.update(state)
                    graph = capture.graph
                for motion in (np.diag([-1.0, 1.0, 1.0]), np.array([[1.5, 0.2, 0], [0, 0.7, 0.1], [0, 0, 1]])):
                    changed = rest.copy()
                    changed[: source.particle_count] = (
                        rest[: source.particle_count] - offsets[0]
                    ) @ motion.T + offsets[0]
                    state.particle_q.assign(changed)
                    if graph is None:
                        visuals.update(state)
                    else:
                        wp.capture_launch(graph)
                    transforms = visuals.gaussian_transforms.numpy()
                    np.testing.assert_allclose(transforms[0, :3], (center @ motion.T)[0] + offsets[0], atol=1e-6)
                    np.testing.assert_allclose(transforms[1, :3], center[0] + offsets[1], atol=1e-6)
                    axes = _quat_matrix(transforms[0, 3:]) @ np.diag(visuals.gaussian_scales.numpy()[0])
                    expected = motion @ np.diag(scales[0])
                    np.testing.assert_allclose(axes @ axes.T, expected @ expected.T, atol=1e-6)

    def test_update_evaluates_tet_center_and_covariance(self):
        """Evaluate one Gaussian center and covariance through the shared visual result."""
        builder = _soft_builder()
        tet_indices = np.asarray(builder.tet_indices, dtype=np.int32).reshape(-1, 4)
        corners = np.asarray(builder.particle_q, dtype=np.float32)[tet_indices[0]]
        center = corners.mean(axis=0, keepdims=True)
        rest_scale = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
        gaussian = newton.Gaussian(positions=center, scales=rest_scale)
        builder.add_deformable_visual_gaussian(
            gaussian,
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, builder.tet_count), parent=[0], weights=np.full((1, 4), 0.25002, dtype=np.float32)
            ),
        )
        model = builder.finalize()
        state = model.state()
        visuals = newton.geometry.DeformableVisuals(model)

        returned = visuals.update(state)

        self.assertIs(returned, visuals)
        transforms = visuals.get_gaussian_transforms(0).numpy()
        scales = visuals.get_gaussian_scales(0).numpy()
        np.testing.assert_allclose(transforms[0, :3], center[0], atol=1.0e-6)
        np.testing.assert_allclose(np.sort(scales[0]), np.sort(rest_scale[0]), atol=1.0e-6)

    def test_shear_updates_full_covariance(self):
        """Preserve a signed embedding and its covariance under affine shear."""
        builder = _soft_builder()
        tet_indices = np.asarray(builder.tet_indices, dtype=np.int32).reshape(-1, 4)
        rest_particles = np.asarray(builder.particle_q, dtype=np.float32)
        weights = np.array([[-0.2, 0.4, 0.4, 0.4]], dtype=np.float32)
        center = weights @ rest_particles[tet_indices[0]]
        rest_scale = np.array([[0.08, 0.13, 0.21]], dtype=np.float32)
        gaussian = newton.Gaussian(positions=center, scales=rest_scale)
        builder.add_deformable_visual_gaussian(
            gaussian,
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, builder.tet_count), parent=[0], weights=weights
            ),
        )
        model = builder.finalize()
        np.testing.assert_allclose(model.deformable_visual_gaussians[0].weights.numpy(), weights)
        state = model.state()
        shear = np.array([[1.0, 0.35, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 0.7]], dtype=np.float32)
        state.particle_q.assign(rest_particles @ shear.T)
        visuals = newton.geometry.DeformableVisuals(model)

        visuals.update(state)

        transform = visuals.get_gaussian_transforms(0).numpy()[0]
        scales = visuals.get_gaussian_scales(0).numpy()[0]
        rotation = _quat_matrix(transform[3:7])
        actual_covariance = rotation @ np.diag(scales**2) @ rotation.T
        expected_covariance = shear @ np.diag(rest_scale[0] ** 2) @ shear.T
        np.testing.assert_allclose(actual_covariance, expected_covariance, atol=2.0e-6)
        np.testing.assert_allclose(transform[:3], (center @ shear.T)[0], atol=1.0e-6)

    def test_update_is_cuda_graph_capturable(self):
        """Reuse Gaussian buffers across ordered graphs with distinct states."""
        builder = _soft_builder()
        tet_indices = np.asarray(builder.tet_indices, dtype=np.int32).reshape(-1, 4)
        rest_particles = np.asarray(builder.particle_q, dtype=np.float32)
        center = rest_particles[tet_indices[0]].mean(axis=0, keepdims=True)
        builder.add_deformable_visual_gaussian(
            newton.Gaussian(positions=center, scales=np.full((1, 3), 0.1, dtype=np.float32)),
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, builder.tet_count), parent=[0], weights=np.full((1, 4), 0.25, dtype=np.float32)
            ),
        )
        model = builder.finalize()
        if not model.device.is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        state = model.state()
        other_state = model.state()
        other_state.particle_q.assign(rest_particles * 2.0)
        visuals = newton.geometry.DeformableVisuals(model)
        visuals.update(state)
        transforms_ptr = visuals.gaussian_transforms.ptr
        scales_ptr = visuals.gaussian_scales.ptr

        with wp.ScopedCapture(model.device) as capture:
            visuals.update(state)
        with wp.ScopedCapture(model.device) as other_capture:
            visuals.update(other_state)

        moved = rest_particles.copy()
        moved[:, 2] += 0.4
        state.particle_q.assign(moved)
        for graph, expected_center, expected_scale in (
            (capture.graph, center[0] + [0, 0, 0.4], 0.1),
            (other_capture.graph, center[0] * 2.0, 0.2),
            (capture.graph, center[0] + [0, 0, 0.4], 0.1),
        ):
            wp.capture_launch(graph)
            visuals.wait()

            self.assertEqual(visuals.gaussian_transforms.ptr, transforms_ptr)
            self.assertEqual(visuals.gaussian_scales.ptr, scales_ptr)
            np.testing.assert_allclose(visuals.get_gaussian_transforms(0).numpy()[0, :3], expected_center)
            np.testing.assert_allclose(visuals.get_gaussian_scales(0).numpy()[0], expected_scale, atol=1.0e-6)


class TestDeformableVisualGaussianSensor(unittest.TestCase):
    """Camera consumption through the public deformable visual output."""

    def test_shared_asset_keeps_per_shape_hit_capacity(self):
        """Sharing asset storage must not reduce the number of shape hits a ray can keep."""
        gaussian = newton.Gaussian([[0, 0, 0]], scales=[[0.2, 0.2, 0.2]], sh_coeffs=[[2, -1.7, -1.7]])
        builder = newton.ModelBuilder()
        for x in (-0.4, 0.4):
            builder.add_shape_gaussian(-1, gaussian=gaussian, xform=wp.transform(wp.vec3(x, 0, 0), wp.quat_identity()))
        model = builder.finalize(device="cpu")
        sensor = SensorCamera(model, default_render_config=SensorCamera.RenderConfig(enable_particles=False))
        self.assertEqual(sensor._render_context._render_state.num_gaussians, 2)
        rays = sensor.compute_camera_rays_pinhole(48, 32, fov=math.radians(55), device="cpu")
        cameras = wp.array([wp.transform(wp.vec3(0, 0, 2), wp.quat_identity())], dtype=wp.transform, device="cpu")
        rgb = sensor.allocate_image_color_hdr(1, 48, 32)
        sensor.update(model.state(), cameras, rays, hdr_color_image=rgb)
        image = rgb.numpy()[0]
        red = (image[..., 0] > image[..., 1] + 0.3) & (image[..., 0] > image[..., 2] + 0.3)
        self.assertGreater(np.count_nonzero(red[:, :24]), 3)
        self.assertGreater(np.count_nonzero(red[:, 24:]), 3)

    def test_camera_bounds_cover_large_gaussian_field(self):
        """Render samples outside the first lane of a multi-tile Gaussian field."""
        builder = _soft_builder()
        tet_indices = np.asarray(builder.tet_indices, dtype=np.int32).reshape(-1, 4)
        rest_particles = np.asarray(builder.particle_q, dtype=np.float32)
        corners = rest_particles[tet_indices[0]]
        count = 300
        positions = np.repeat(corners[0:1], count, axis=0)
        positions[1] = corners[3]
        weights = np.zeros((count, 4), dtype=np.float32)
        weights[:, 0] = 1.0
        weights[1] = (0.0, 0.0, 0.0, 1.0)
        builder.add_deformable_visual_gaussian(
            newton.Gaussian(
                positions=positions,
                scales=np.full((count, 3), 0.05, dtype=np.float32),
                opacities=np.full(count, 0.95, dtype=np.float32),
            ),
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, builder.tet_count), parent=np.zeros(count, dtype=np.int32), weights=weights
            ),
        )
        model = builder.finalize()
        state = model.state()
        sensor = SensorCamera(
            model,
            deformable_surface_mode=SensorCamera.DeformableSurfaceMode.VISUAL_ONLY,
            default_render_config=SensorCamera.RenderConfig(
                enable_particles=False,
                gaussians_mode=SensorCamera.GaussianRenderMode.QUALITY,
                max_distance=10.0,
            ),
        )
        width = 32
        height = 32
        camera_rays = sensor.compute_camera_rays_pinhole(width, height, device=model.device, fov=math.radians(40.0))
        target = corners[3]
        camera_transforms = wp.array(
            [wp.transformf(wp.vec3f(float(target[0]), float(target[1]), 2.0), wp.quat_identity())],
            dtype=wp.transformf,
            device=model.device,
        )
        depth_image = sensor.allocate_image_depth(model.world_count, width, height)

        sensor.update(state, camera_transforms, camera_rays, depth_image=depth_image)

        center_depth = float(depth_image.numpy()[0, height // 2, width // 2])
        self.assertGreater(center_depth, 0.0)

    def test_camera_tracks_tet_bound_gaussian(self):
        """Render a Gaussian visual without a separate static Gaussian shape."""
        builder = _soft_builder()
        tet_indices = np.asarray(builder.tet_indices, dtype=np.int32).reshape(-1, 4)
        rest_particles = np.asarray(builder.particle_q, dtype=np.float32)
        center = rest_particles[tet_indices[0]].mean(axis=0, keepdims=True)
        gaussian = newton.Gaussian(
            positions=center,
            scales=np.full((1, 3), 0.18, dtype=np.float32),
            opacities=np.array([0.95], dtype=np.float32),
        )
        builder.add_deformable_visual_gaussian(
            gaussian,
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, builder.tet_count), parent=[0], weights=np.full((1, 4), 0.25, dtype=np.float32)
            ),
            label="soft_splat",
        )
        model = builder.finalize()
        state = model.state()

        sensor = SensorCamera(
            model,
            deformable_surface_mode=SensorCamera.DeformableSurfaceMode.VISUAL_ONLY,
            default_render_config=SensorCamera.RenderConfig(
                enable_particles=False,
                gaussians_mode=SensorCamera.GaussianRenderMode.QUALITY,
                max_distance=10.0,
            ),
        )
        width = 32
        height = 32
        camera_rays = sensor.compute_camera_rays_pinhole(width, height, device=model.device, fov=math.radians(40.0))
        camera_transforms = wp.array(
            [wp.transformf(wp.vec3f(float(center[0, 0]), float(center[0, 1]), 2.0), wp.quat_identity())],
            dtype=wp.transformf,
            device=model.device,
        )
        depth_image = sensor.allocate_image_depth(model.world_count, width, height)

        rest_asset = gaussian._warp_data.transforms.numpy().copy()
        sensor.update(state, camera_transforms, camera_rays, depth_image=depth_image)
        rest_depth = float(depth_image.numpy()[0, height // 2, width // 2])

        moved = rest_particles.copy()
        moved[:, 2] += 0.4
        state.particle_q.assign(moved)
        sensor.update(state, camera_transforms, camera_rays, depth_image=depth_image)
        moved_depth = float(depth_image.numpy()[0, height // 2, width // 2])

        self.assertGreater(rest_depth, 0.0)
        self.assertGreater(moved_depth, 0.0)
        self.assertAlmostEqual(rest_depth - moved_depth, 0.4, delta=0.1)
        # A camera must not deform the asset reused by ordinary Gaussian shapes or another camera.
        np.testing.assert_array_equal(gaussian._warp_data.transforms.numpy(), rest_asset)

        direct_depth = depth_image.numpy().copy()
        rgb = sensor.allocate_image_color_hdr(model.world_count, width, height)
        sensor.update(state, camera_transforms, camera_rays, depth_image=depth_image, hdr_color_image=rgb)
        direct_rgb = rgb.numpy().copy()
        visuals = newton.geometry.DeformableVisuals(model)
        visuals.update(state)
        # Shared output is consumed as supplied; changing the source must not reskin it.
        state.particle_q.assign(rest_particles)
        sensor.update(
            state,
            camera_transforms,
            camera_rays,
            depth_image=depth_image,
            hdr_color_image=rgb,
            deformable_visuals=visuals,
        )
        np.testing.assert_allclose(depth_image.numpy(), direct_depth, atol=1e-6)
        np.testing.assert_allclose(rgb.numpy(), direct_rgb, atol=1e-6)
        if model.device.is_cuda:
            with wp.ScopedCapture(device=model.device) as capture:
                sensor.update(state, camera_transforms, camera_rays, depth_image=depth_image)
            wp.capture_launch(capture.graph)
            self.assertAlmostEqual(float(depth_image.numpy()[0, height // 2, width // 2]), rest_depth, delta=1e-5)
            state.particle_q.assign(moved)
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(depth_image.numpy(), direct_depth, atol=1e-6)

    def test_camera_keeps_replicated_gaussians_independent(self):
        """Match direct and shared camera output across independent world resets."""
        prototype = _soft_builder()
        tet_indices = np.asarray(prototype.tet_indices, dtype=np.int32).reshape(-1, 4)
        rest_particles = np.asarray(prototype.particle_q, dtype=np.float32)
        center = rest_particles[tet_indices[0]].mean(axis=0, keepdims=True)
        prototype.add_deformable_visual_gaussian(
            newton.Gaussian(
                positions=center,
                scales=np.full((1, 3), 0.18, dtype=np.float32),
                opacities=np.array([0.95], dtype=np.float32),
            ),
            binding=newton.geometry.GaussianBinding.Tetrahedron(
                tet_range=(0, prototype.tet_count), parent=[0], weights=np.full((1, 4), 0.25, dtype=np.float32)
            ),
        )
        builder = newton.ModelBuilder()
        builder.replicate(prototype, 2)
        for device in get_test_devices():
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                state = model.state()
                rest = state.particle_q.numpy().copy()
                moved = rest.copy()
                world_zero = model.particle_world.numpy() == 0
                moved[world_zero, 0] = center[0, 0] + 1.5 * (moved[world_zero, 0] - center[0, 0])
                moved[world_zero, 2] += 0.4

                sensor = SensorCamera(
                    model,
                    deformable_surface_mode=SensorCamera.DeformableSurfaceMode.VISUAL_ONLY,
                    default_render_config=SensorCamera.RenderConfig(
                        enable_particles=False,
                        gaussians_mode=SensorCamera.GaussianRenderMode.QUALITY,
                        max_distance=10.0,
                    ),
                )
                width = height = 32
                camera_rays = sensor.compute_camera_rays_pinhole(width, height, device=device, fov=math.radians(40.0))
                camera = wp.transformf(wp.vec3f(float(center[0, 0]), float(center[0, 1]), 2.0), wp.quat_identity())
                camera_transforms = wp.array([camera, camera], dtype=wp.transformf, device=device)
                depth_image = sensor.allocate_image_depth(model.world_count, width, height)
                rgb = sensor.allocate_image_color_hdr(model.world_count, width, height)
                sensor.update(state, camera_transforms, camera_rays, depth_image=depth_image, hdr_color_image=rgb)
                rest_depth, rest_rgb = depth_image.numpy().copy(), rgb.numpy().copy()
                self.assertTrue(np.all(rest_depth[:, height // 2, width // 2] > 0.0))

                visuals = newton.geometry.DeformableVisuals(model)
                visuals.update(state)
                sensor.update(
                    state,
                    camera_transforms,
                    camera_rays,
                    depth_image=depth_image,
                    hdr_color_image=rgb,
                    deformable_visuals=visuals,
                )
                graph = None
                if device.is_cuda:
                    with wp.ScopedCapture(device=device) as capture:
                        visuals.update(state)
                        sensor.update(
                            state,
                            camera_transforms,
                            camera_rays,
                            depth_image=depth_image,
                            hdr_color_image=rgb,
                            deformable_visuals=visuals,
                        )
                    graph = capture.graph

                for phase, positions in (("deform", moved), ("reset", rest)):
                    with self.subTest(phase=phase):
                        state.particle_q.assign(positions)
                        if graph is None:
                            visuals.update(state)
                            sensor.update(
                                state,
                                camera_transforms,
                                camera_rays,
                                depth_image=depth_image,
                                hdr_color_image=rgb,
                                deformable_visuals=visuals,
                            )
                        else:
                            wp.capture_launch(graph)
                        shared_depth, shared_rgb = depth_image.numpy().copy(), rgb.numpy().copy()
                        sensor.update(
                            state, camera_transforms, camera_rays, depth_image=depth_image, hdr_color_image=rgb
                        )
                        np.testing.assert_allclose(depth_image.numpy(), shared_depth, atol=1e-6)
                        np.testing.assert_allclose(rgb.numpy(), shared_rgb, atol=1e-6)
                        np.testing.assert_allclose(shared_depth[1], rest_depth[1], atol=1e-6)
                        np.testing.assert_allclose(shared_rgb[1], rest_rgb[1], atol=1e-6)
                        if phase == "deform":
                            depth = shared_depth[:, height // 2, width // 2]
                            self.assertTrue(np.all(depth > 0.0))
                            self.assertAlmostEqual(float(depth[1] - depth[0]), 0.4, delta=0.1)
                            self.assertGreater(float(np.max(np.abs(shared_rgb[0] - rest_rgb[0]))), 1e-3)
                        else:
                            np.testing.assert_allclose(shared_depth[0], rest_depth[0], atol=1e-6)
                            np.testing.assert_allclose(shared_rgb[0], rest_rgb[0], atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
