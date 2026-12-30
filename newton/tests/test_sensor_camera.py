# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import inspect
import math
import unittest
import weakref

import numpy as np
import warp as wp

import newton
from newton._src.geometry.types import SH_C0
from newton._src.render.types import LightType
from newton._src.render.utils import Utils
from newton.sensors import (
    SensorCamera,
)
from newton.tests.unittest_utils import get_test_devices, requires

# Transform placing a camera at the origin looking down -Z (identity pose). A
# camera with this transform sees a sphere placed at z = -2.
_IDENTITY_XFORM = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)


class TestSensorCamera(unittest.TestCase):
    @staticmethod
    def _rays(width: int, height: int, fov: float = math.radians(45.0), device: str = "cpu") -> wp.array4d[wp.vec3f]:
        """Camera-space pinhole rays, shape ``(height, width, 1, 2)``."""
        return SensorCamera.compute_camera_rays_pinhole(width, height, fov=fov, device=device)

    @staticmethod
    def _sphere_world_builder() -> newton.ModelBuilder:
        """A single-world scene with a sphere in front of an identity camera."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        sphere_body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, -2.0), q=wp.quat_identity()))
        builder.add_shape_sphere(sphere_body, radius=0.75, color=(0.25, 0.5, 0.75))
        return builder

    @classmethod
    def _build_sphere_scene(
        cls,
        *,
        world_count: int = 1,
    ) -> tuple[newton.Model, SensorCamera]:
        if world_count == 1:
            builder = cls._sphere_world_builder()
        else:
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            for _ in range(world_count):
                builder.add_world(cls._sphere_world_builder())

        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        return model, camera

    @staticmethod
    def _identity_transforms(view_count: int, device: str = "cpu") -> wp.array[wp.transformf]:
        """World-space identity camera poses, shape ``(view_count,)``."""
        return wp.array(np.tile(_IDENTITY_XFORM, (view_count, 1)), dtype=wp.transformf, device=device)

    @staticmethod
    def _camera_with_model(model: newton.Model, **camera_kwargs) -> SensorCamera:
        """A SensorCamera that renders ``model`` (owns an internal render context)."""
        return SensorCamera(model, **camera_kwargs)

    def test_camera_ray_helpers_live_on_sensor_camera(self) -> None:
        """Verify camera ray helpers live on SensorCamera."""
        sensor_helper_names = (
            "compute_camera_rays_pinhole",
            "compute_camera_rays_pinhole_usd",
            "compute_camera_rays_pinhole_opencv",
            "compute_camera_rays_fisheye_opencv",
            "compute_camera_rays_fisheye_ftheta",
            "compute_camera_rays_fisheye_kannala_brandt",
        )
        for helper_name in sensor_helper_names:
            self.assertTrue(hasattr(SensorCamera, helper_name))
            self.assertFalse(hasattr(Utils, helper_name))
        self.assertFalse(hasattr(Utils, "compute_pinhole_camera_rays"))
        self.assertFalse(hasattr(Utils, "compute_camera_transforms_usd"))
        self.assertFalse(hasattr(Utils, "create_default_light"))
        self.assertFalse(hasattr(Utils, "assign_checkerboard_material"))
        self.assertFalse(hasattr(Utils, "assign_checkerboard_material_to_all_shapes"))
        for helper_name in (
            "_create_image_output",
            "allocate_image_color",
            "allocate_image_depth",
            "allocate_image_depth_forward",
            "allocate_image_shape_index",
            "allocate_image_normal",
            "allocate_image_albedo",
            "allocate_image_color_hdr",
        ):
            self.assertFalse(hasattr(Utils, helper_name))

        width, height = 3, 3
        rays = [
            SensorCamera.compute_camera_rays_pinhole(width, height, fov=math.radians(45.0), device="cpu"),
            SensorCamera.compute_camera_rays_pinhole(
                width,
                height,
                focal_length=1.0,
                horizontal_aperture=2.0,
                vertical_aperture=2.0,
                device="cpu",
            ),
            SensorCamera.compute_camera_rays_pinhole_opencv(
                width, height, fx=2.0, fy=4.0, cx=1.0, cy=2.0, device="cpu"
            ),
            SensorCamera.compute_camera_rays_fisheye_opencv(
                width, height, fx=1.0, fy=1.0, cx=1.5, cy=1.5, device="cpu"
            ),
            SensorCamera.compute_camera_rays_fisheye_ftheta(
                width, height, optical_center_x=1.5, optical_center_y=1.5, device="cpu"
            ),
            SensorCamera.compute_camera_rays_fisheye_kannala_brandt(
                width, height, optical_center_x=1.5, optical_center_y=1.5, device="cpu"
            ),
        ]

        for ray_bundle in rays:
            self.assertEqual(ray_bundle.shape, (height, width, 1, 2))
            self.assertEqual(ray_bundle.dtype, wp.vec3f)

    def test_camera_ray_helpers_support_preallocated_output(self) -> None:
        """Verify camera ray helpers can write into caller output arrays."""
        width, height = 4, 3
        out_rays = wp.zeros((height, width, 1, 2), dtype=wp.vec3f, device="cpu")

        rays = SensorCamera.compute_camera_rays_pinhole(
            width, height, fov=math.radians(45.0), out_rays=out_rays, device="cpu"
        )

        self.assertIs(rays, out_rays)
        self.assertFalse(np.allclose(rays.numpy(), 0.0))

    def test_camera_ray_helpers_generate_multisamples(self) -> None:
        """Generate distinct subpixel rays from every camera model."""
        width, height = 4, 3
        default_rays = SensorCamera.compute_camera_rays_pinhole(width, height, fov=math.radians(45.0), device="cpu")
        one_sample_rays = SensorCamera.compute_camera_rays_pinhole(
            width, height, fov=math.radians(45.0), sample_count=1, device="cpu"
        )
        multisample_rays = SensorCamera.compute_camera_rays_pinhole(
            width, height, fov=math.radians(45.0), sample_count=4, device="cpu"
        )

        self.assertEqual(default_rays.shape, (height, width, 1, 2))
        self.assertEqual(one_sample_rays.shape, (height, width, 1, 2))
        self.assertEqual(multisample_rays.shape, (height, width, 4, 2))
        np.testing.assert_allclose(one_sample_rays.numpy(), default_rays.numpy(), atol=1.0e-6)
        sample_directions = multisample_rays.numpy()[1, 1, :, 1]
        self.assertFalse(np.allclose(sample_directions, sample_directions[0]))
        np.testing.assert_allclose(np.linalg.norm(sample_directions, axis=1), 1.0, atol=1.0e-6)

        calibrated_rays = (
            SensorCamera.compute_camera_rays_pinhole_opencv(
                width, height, fx=2.0, fy=2.0, cx=2.0, cy=1.5, sample_count=4, device="cpu"
            ),
            SensorCamera.compute_camera_rays_fisheye_opencv(
                width, height, fx=2.0, fy=2.0, cx=2.0, cy=1.5, sample_count=4, device="cpu"
            ),
            SensorCamera.compute_camera_rays_fisheye_ftheta(
                width, height, optical_center_x=2.0, optical_center_y=1.5, sample_count=4, device="cpu"
            ),
            SensorCamera.compute_camera_rays_fisheye_kannala_brandt(
                width, height, optical_center_x=2.0, optical_center_y=1.5, sample_count=4, device="cpu"
            ),
        )
        for rays in calibrated_rays:
            self.assertEqual(rays.shape, (height, width, 4, 2))
            directions = rays.numpy()[1, 1, :, 1]
            self.assertFalse(np.allclose(directions, directions[0]))

        out_rays = wp.empty((height, width, 4, 2), dtype=wp.vec3f, device="cpu")
        rays = SensorCamera.compute_camera_rays_pinhole(
            width,
            height,
            focal_length=1.0,
            horizontal_aperture=2.0,
            vertical_aperture=1.5,
            sample_count=4,
            out_rays=out_rays,
        )
        self.assertIs(rays, out_rays)
        for sample_count in (0, -1):
            with self.subTest(sample_count=sample_count):
                with self.assertRaisesRegex(ValueError, "sample_count must be positive"):
                    SensorCamera.compute_camera_rays_pinhole(
                        width, height, fov=1.0, sample_count=sample_count, device="cpu"
                    )

    def test_camera_multisample_offsets_center_on_pixel(self) -> None:
        """Center the pattern and place its first ray at the center when possible."""
        center_ray = SensorCamera.compute_camera_rays_pinhole(1, 1, fov=1.0, device="cpu").numpy()[0, 0, 0, 1]
        for sample_count in (2, 3, 4, 5, 6, 8, 16):
            with self.subTest(sample_count=sample_count):
                rays = SensorCamera.compute_camera_rays_pinhole(
                    1, 1, fov=1.0, sample_count=sample_count, device="cpu"
                ).numpy()[0, 0, :, 1]
                ray_slopes = -rays[:, :2] / rays[:, 2, None]
                np.testing.assert_allclose(ray_slopes.mean(axis=0), (0.0, 0.0), atol=1.0e-6)
                self.assertEqual(len(np.unique(np.round(ray_slopes, 6), axis=0)), sample_count)
                if sample_count == 2:
                    self.assertFalse(np.allclose(rays[0], center_ray))
                else:
                    np.testing.assert_allclose(rays[0], center_ray, atol=1.0e-6)
                    ring = ray_slopes[1:]
                    radii = np.linalg.norm(ring, axis=1)
                    np.testing.assert_allclose(radii, radii[0], atol=1.0e-6)
                    angles = np.sort(np.mod(np.arctan2(ring[:, 1], ring[:, 0]), 2.0 * math.pi))
                    gaps = np.diff(np.append(angles, angles[0] + 2.0 * math.pi))
                    np.testing.assert_allclose(gaps, 2.0 * math.pi / (sample_count - 1), atol=1.0e-6)

    def test_camera_ray_helpers_reject_batched_inputs(self) -> None:
        """Verify camera ray helpers accept only single-camera parameters."""
        width, height = 4, 3

        with self.assertRaisesRegex(ValueError, "fov cannot be provided with aperture parameters"):
            SensorCamera.compute_camera_rays_pinhole(
                width,
                height,
                fov=math.radians(45.0),
                focal_length=1.0,
                horizontal_aperture=2.0,
                vertical_aperture=2.0,
                device="cpu",
            )

        with self.assertRaises(TypeError):
            SensorCamera.compute_camera_rays_pinhole(width, height, fov=[math.radians(45.0)], device="cpu")

        with self.assertRaises(TypeError):
            SensorCamera.compute_camera_rays_pinhole(
                width,
                height,
                focal_length=wp.array([1.0], dtype=wp.float32, device="cpu"),
                horizontal_aperture=2.0,
                vertical_aperture=2.0,
                device="cpu",
            )

        out_rays = wp.zeros((1, height, width, 2), dtype=wp.vec3f, device="cpu")
        with self.assertRaisesRegex(ValueError, "out_rays must have shape"):
            SensorCamera.compute_camera_rays_pinhole(width, height, fov=math.radians(45.0), out_rays=out_rays)

    def test_pinhole_rays_reject_out_of_range_parameters(self) -> None:
        """Verify pinhole ray generation rejects non-positive focal length and out-of-range fov."""
        width, height = 4, 3
        for bad_fov in (0.0, math.pi, -0.1, math.pi + 0.1):
            with self.assertRaisesRegex(ValueError, r"fov must be in \(0, pi\)"):
                SensorCamera.compute_camera_rays_pinhole(width, height, fov=bad_fov, device="cpu")
        with self.assertRaisesRegex(ValueError, "must be positive"):
            SensorCamera.compute_camera_rays_pinhole(
                width, height, focal_length=0.0, horizontal_aperture=2.0, vertical_aperture=2.0, device="cpu"
            )

    def test_pinhole_rays_camera_fov_is_deprecated(self) -> None:
        """Verify the deprecated camera_fov alias warns and matches fov."""
        expected = SensorCamera.compute_camera_rays_pinhole(4, 3, fov=0.8, device="cpu").numpy()
        with self.assertWarns(newton.NewtonDeprecationWarning):
            rays = SensorCamera.compute_camera_rays_pinhole(4, 3, camera_fov=0.8, device="cpu")
        np.testing.assert_array_equal(rays.numpy(), expected)
        with self.assertWarns(newton.NewtonDeprecationWarning), self.assertRaises(ValueError):
            SensorCamera.compute_camera_rays_pinhole(4, 3, fov=0.8, camera_fov=0.8, device="cpu")

    def test_update_validates_rays_and_transforms(self) -> None:
        """Verify update rejects mistyped or misshaped rays and camera transforms."""
        width, height = 8, 6
        model, camera = self._build_sphere_scene()
        state = model.state()
        rays = self._rays(width, height)
        camera_transforms = self._identity_transforms(model.world_count)

        with self.assertRaisesRegex(ValueError, "camera_transforms must have dtype"):
            camera.update(state, rays, rays)
        with self.assertRaisesRegex(ValueError, "camera_transforms must have shape"):
            camera.update(state, camera_transforms.reshape((model.world_count, 1)), rays)
        with self.assertRaisesRegex(ValueError, "camera_rays must have dtype"):
            camera.update(state, camera_transforms, camera_transforms)
        with self.assertRaisesRegex(ValueError, "camera_rays must have shape"):
            camera.update(state, camera_transforms, wp.zeros((height, width, 2, 3), dtype=wp.vec3f, device="cpu"))
        with self.assertRaisesRegex(ValueError, "camera_rays must have shape"):
            camera.update(state, camera_transforms, rays.reshape((height, width, 2)))
        with self.assertRaises(TypeError):
            camera.update(state, camera_transforms, np.zeros((height, width, 2), dtype=np.float32))

    def _resolve_multisampled_against_single_sample(self, anti_aliasing) -> None:
        """Render a one-hit/one-miss bundle and compare it to the single-ray baseline.

        The bundle's first sample hits the sphere and its second sample has a zero
        direction (a forced miss), so SSAA and MSAA both blend the sphere against the
        clear color while keeping nearest-hit depth, normal, and shape index.
        """
        model, camera = self._build_sphere_scene()
        state = model.state()
        transforms = self._identity_transforms(1)
        single_sample_rays = self._rays(1, 1)
        ray_values = single_sample_rays.numpy()
        multisample_values = np.zeros((1, 1, 2, 2, 3), dtype=np.float32)
        multisample_values[:, :, 0] = ray_values[:, :, 0]
        multisample_rays = wp.array(multisample_values, dtype=wp.vec3f, device="cpu")

        single_color = camera.allocate_image_color(1, 1, 1)
        multisample_color = camera.allocate_image_color(1, 1, 1)
        single_depth = camera.allocate_image_depth(1, 1, 1)
        multisample_depth = camera.allocate_image_depth(1, 1, 1)
        single_forward_depth = camera.allocate_image_depth_forward(1, 1, 1)
        multisample_forward_depth = camera.allocate_image_depth_forward(1, 1, 1)
        single_normal = camera.allocate_image_normal(1, 1, 1)
        multisample_normal = camera.allocate_image_normal(1, 1, 1)
        single_shape_index = camera.allocate_image_shape_index(1, 1, 1)
        multisample_shape_index = camera.allocate_image_shape_index(1, 1, 1)
        camera.update(
            state,
            transforms,
            single_sample_rays,
            color_image=single_color,
            depth_image=single_depth,
            forward_depth_image=single_forward_depth,
            normal_image=single_normal,
            shape_index_image=single_shape_index,
        )
        camera.update(
            state,
            transforms,
            multisample_rays,
            color_image=multisample_color,
            depth_image=multisample_depth,
            forward_depth_image=multisample_forward_depth,
            normal_image=multisample_normal,
            shape_index_image=multisample_shape_index,
            render_config=camera.RenderConfig(anti_aliasing=anti_aliasing),
        )

        self.assertNotEqual(int(multisample_color.numpy()[0, 0, 0]), int(single_color.numpy()[0, 0, 0]))
        np.testing.assert_allclose(multisample_depth.numpy(), single_depth.numpy(), atol=1.0e-6)
        np.testing.assert_allclose(multisample_forward_depth.numpy(), single_forward_depth.numpy(), atol=1.0e-6)
        np.testing.assert_allclose(multisample_normal.numpy(), single_normal.numpy(), atol=1.0e-6)
        np.testing.assert_array_equal(multisample_shape_index.numpy(), single_shape_index.numpy())

    def test_update_resolves_ssaa_rays(self) -> None:
        """Supersample color across all pixel rays and retain nearest-hit geometry."""
        self._resolve_multisampled_against_single_sample(SensorCamera.AntiAliasing.SSAA)

    def test_update_resolves_msaa_rays(self) -> None:
        """Multisample coverage while shading only the nearest hit once."""
        self._resolve_multisampled_against_single_sample(SensorCamera.AntiAliasing.MSAA)

    def test_update_rejects_invalid_anti_aliasing(self) -> None:
        """Reject an unknown resolve mode before rendering the output."""
        model, camera = self._build_sphere_scene()
        color = camera.allocate_image_color(1, 1, 1)
        with self.assertRaisesRegex(ValueError, "Invalid anti_aliasing mode"):
            camera.update(
                model.state(),
                self._identity_transforms(1),
                self._rays(1, 1),
                color_image=color,
                render_config=camera.RenderConfig(anti_aliasing=99),
            )

    def test_msaa_blends_overlapping_objects_without_background(self) -> None:
        """Blend two objects at an edge instead of bleeding the background.

        When a pixel's subsamples land on two different objects (never the background),
        MSAA must shade both surfaces and composite them - matching SSAA and staying
        fully opaque - rather than painting the nearest object or blending toward the
        clear color.
        """
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        red_body = builder.add_body(xform=wp.transform(p=wp.vec3(-0.3, 0.0, -2.0), q=wp.quat_identity()))
        builder.add_shape_sphere(red_body, radius=0.5, color=(1.0, 0.0, 0.0))
        blue_body = builder.add_body(xform=wp.transform(p=wp.vec3(0.3, 0.0, -2.0), q=wp.quat_identity()))
        builder.add_shape_sphere(blue_body, radius=0.5, color=(0.0, 0.0, 1.0))
        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        state = model.state()
        transforms = self._identity_transforms(1)

        dir_red = np.array([-0.3, 0.0, -2.0], dtype=np.float32)
        dir_red /= np.linalg.norm(dir_red)
        dir_blue = np.array([0.3, 0.0, -2.0], dtype=np.float32)
        dir_blue /= np.linalg.norm(dir_blue)

        def _single_ray(direction: np.ndarray) -> wp.array4d[wp.vec3f]:
            values = np.zeros((1, 1, 1, 2, 3), dtype=np.float32)
            values[0, 0, 0, 1] = direction
            return wp.array(values, dtype=wp.vec3f, device="cpu")

        bundle_values = np.zeros((1, 1, 2, 2, 3), dtype=np.float32)
        bundle_values[0, 0, 0, 1] = dir_red
        bundle_values[0, 0, 1, 1] = dir_blue
        bundle_rays = wp.array(bundle_values, dtype=wp.vec3f, device="cpu")

        red_color = camera.allocate_image_color(1, 1, 1)
        blue_color = camera.allocate_image_color(1, 1, 1)
        msaa_color = camera.allocate_image_color(1, 1, 1)
        ssaa_color = camera.allocate_image_color(1, 1, 1)
        camera.update(state, transforms, _single_ray(dir_red), color_image=red_color)
        camera.update(state, transforms, _single_ray(dir_blue), color_image=blue_color)
        camera.update(
            state,
            transforms,
            bundle_rays,
            color_image=msaa_color,
            render_config=camera.RenderConfig(anti_aliasing=SensorCamera.AntiAliasing.MSAA),
        )
        camera.update(
            state,
            transforms,
            bundle_rays,
            color_image=ssaa_color,
            render_config=camera.RenderConfig(anti_aliasing=SensorCamera.AntiAliasing.SSAA),
        )

        red_packed = int(red_color.numpy()[0, 0, 0])
        blue_packed = int(blue_color.numpy()[0, 0, 0])
        msaa_packed = int(msaa_color.numpy()[0, 0, 0])
        # Both surfaces contribute: the blend matches neither object rendered alone.
        self.assertNotIn(msaa_packed, (red_packed, blue_packed))
        # Every subsample hit geometry, so the pixel stays fully opaque - no background bleed.
        self.assertEqual((msaa_packed >> 24) & 0xFF, 255)
        # Shading each surface once yields the same composite as supersampling here.
        self.assertEqual(msaa_packed, int(ssaa_color.numpy()[0, 0, 0]))
        # The red and blue channels are both present in the blend.
        self.assertGreater(msaa_packed & 0xFF, 0)
        self.assertGreater((msaa_packed >> 16) & 0xFF, 0)

    def test_msaa_shades_fully_covered_shape_at_center(self) -> None:
        """Use the center ray first when generated rays all hit one surface."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, -4.0), q=wp.quat_identity()))
        builder.add_shape_sphere(body, radius=2.0, color=(1.0, 0.5, 0.2))
        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        camera.create_default_light()
        state = model.state()
        transforms = self._identity_transforms(1)
        center_rays = SensorCamera.compute_camera_rays_pinhole(1, 1, fov=0.8, device="cpu")
        center_hdr = camera.allocate_image_color_hdr(1, 1, 1)
        camera.update(state, transforms, center_rays, hdr_color_image=center_hdr)

        for sample_count in (3, 4, 8):
            with self.subTest(sample_count=sample_count):
                rays = SensorCamera.compute_camera_rays_pinhole(1, 1, fov=0.8, sample_count=sample_count, device="cpu")
                msaa_hdr = camera.allocate_image_color_hdr(1, 1, 1)
                camera.update(
                    state,
                    transforms,
                    rays,
                    hdr_color_image=msaa_hdr,
                    render_config=camera.RenderConfig(anti_aliasing=camera.AntiAliasing.MSAA),
                )
                np.testing.assert_allclose(msaa_hdr.numpy(), center_hdr.numpy(), atol=1.0e-6)

    @staticmethod
    def _center_hdr(camera: SensorCamera, model: newton.Model, **update_kwargs) -> np.ndarray:
        rays = SensorCamera.compute_camera_rays_pinhole(1, 1, fov=0.8, device="cpu")
        hdr = camera.allocate_image_color_hdr(1, 1, 1)
        camera.update(
            model.state(), TestSensorCamera._identity_transforms(1), rays, hdr_color_image=hdr, **update_kwargs
        )
        return hdr.numpy().reshape(-1)[:3]

    def test_default_ambient_light_matches_previous_constants(self) -> None:
        """The default ambient keeps the old ``0.5 * (0.4, 0.4, 0.45)`` sky term."""
        model, camera = self._build_sphere_scene()
        hdr = self._center_hdr(camera, model)
        # The center ray hits the sphere facing +Z (the up axis), so only the sky term contributes.
        srgb = np.array([0.25, 0.5, 0.75])
        albedo = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        np.testing.assert_allclose(hdr, albedo * np.array([0.2, 0.2, 0.225]), rtol=1.0e-3)

    def test_set_ambient_light_scales_ambient_without_recompiling(self) -> None:
        model, camera = self._build_sphere_scene()
        default_hdr = self._center_hdr(camera, model)
        kernel_count = len(camera._render_context._kernel_cache)

        camera.set_ambient_light((0.4, 0.4, 0.45))
        np.testing.assert_allclose(self._center_hdr(camera, model), 2.0 * default_hdr, rtol=1.0e-5)

        camera.set_ambient_light((0.2, 0.4, 0.9), ground_color=(0.0, 0.0, 0.0))
        tinted = self._center_hdr(camera, model)
        np.testing.assert_allclose(tinted, default_hdr * np.array([1.0, 2.0, 4.0]), rtol=1.0e-5)
        self.assertEqual(len(camera._render_context._kernel_cache), kernel_count)

    def test_ambient_light_survives_first_render_capture(self) -> None:
        """Preserve ambient lighting and subsequent color changes when the first render is captured."""
        devices = [device for device in get_test_devices() if device.is_cuda]
        if not devices:
            self.skipTest("Requires CUDA graph capture")
        srgb = np.array([0.25, 0.5, 0.75])
        albedo = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

        for device in devices:
            with self.subTest(device=device):
                model = self._sphere_world_builder().finalize(device=device)
                camera = SensorCamera(model)
                state = model.state()
                transforms = self._identity_transforms(1, device=device)
                rays = self._rays(1, 1, device=device)
                hdr = camera.allocate_image_color_hdr(1, 1, 1)

                with wp.ScopedCapture(device=device) as capture:
                    camera.update(state, transforms, rays, hdr_color_image=hdr)

                wp.capture_launch(capture.graph)
                np.testing.assert_allclose(hdr.numpy().reshape(-1)[:3], albedo * (0.2, 0.2, 0.225), rtol=1.0e-5)

                for sky in ((0.4, 0.2, 0.1), (0.1, 0.3, 0.6)):
                    camera.set_ambient_light(sky, ground_color=(0.0, 0.0, 0.0))
                    wp.capture_launch(capture.graph)
                    np.testing.assert_allclose(hdr.numpy().reshape(-1)[:3], albedo * sky, rtol=1.0e-5)

    def test_set_ambient_light_uniform_ground(self) -> None:
        """``ground_color=None`` gives the same ambient for every surface orientation."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, -2.0), q=wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.75, color=(1.0, 1.0, 1.0))
        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        camera.set_ambient_light((0.3, 0.3, 0.3))
        rays = SensorCamera.compute_camera_rays_pinhole(16, 16, fov=0.8, device="cpu")
        hdr = camera.allocate_image_color_hdr(1, 16, 16)
        shape_index = camera.allocate_image_shape_index(1, 16, 16)
        camera.update(
            model.state(), self._identity_transforms(1), rays, hdr_color_image=hdr, shape_index_image=shape_index
        )
        hit = shape_index.numpy().reshape(-1) == 0
        self.assertGreater(int(hit.sum()), 4)
        np.testing.assert_allclose(hdr.numpy().reshape(-1, 3)[hit], 0.3, rtol=1.0e-5)

    def test_default_light_color_scales_direct_light(self) -> None:
        model, camera = self._build_sphere_scene()
        config = camera.RenderConfig(enable_ambient_lighting=False)
        camera.create_default_light()
        white = self._center_hdr(camera, model, render_config=config)
        self.assertGreater(float(white.min()), 0.0)
        kernel_count = len(camera._render_context._kernel_cache)

        camera.create_default_light(color=(0.5, 1.0, 2.0))
        tinted = self._center_hdr(camera, model, render_config=config)
        np.testing.assert_allclose(tinted, white * np.array([0.5, 1.0, 2.0]), rtol=1.0e-5)
        self.assertEqual(len(camera._render_context._kernel_cache), kernel_count)

    def test_lighting_follows_model_up_axis(self) -> None:
        """A Y-up scene rotated from a Z-up one renders the same image with default lighting."""
        rot = newton.Axis.Z.quat_between_axes(newton.Axis.Y)
        images = []
        for up_axis, q in ((newton.Axis.Z, wp.quat_identity()), (newton.Axis.Y, rot)):
            builder = newton.ModelBuilder(up_axis=up_axis)
            body = builder.add_body(xform=wp.transform(p=wp.quat_rotate(q, wp.vec3(0.0, 0.0, -2.0)), q=q))
            builder.add_shape_sphere(body, radius=0.75, color=(0.25, 0.5, 0.75))
            ground = builder.add_body(xform=wp.transform(p=wp.quat_rotate(q, wp.vec3(0.0, 0.0, -4.0)), q=q))
            builder.add_shape_box(ground, hx=3.0, hy=3.0, hz=0.1, color=(0.8, 0.8, 0.8))
            model = builder.finalize(device="cpu")
            camera = SensorCamera(model)
            camera.create_default_light()
            rays = SensorCamera.compute_camera_rays_pinhole(24, 24, fov=1.2, device="cpu")
            hdr = camera.allocate_image_color_hdr(1, 24, 24)
            transforms = wp.array([wp.transformf(wp.vec3f(0.0), wp.quatf(q))], dtype=wp.transformf, device="cpu")
            camera.update(model.state(), transforms, rays, hdr_color_image=hdr)
            images.append(hdr.numpy())
        self.assertGreater(float(images[0].max()), 0.0)
        np.testing.assert_allclose(images[1], images[0], atol=1.0e-4)

    def test_msaa_shades_distinct_particles_separately(self) -> None:
        """Keep shading from adjacent particles independent despite their shared hit ID."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for x in (-0.3, 0.3):
            builder.add_particle(pos=wp.vec3(x, 0.0, -2.0), vel=wp.vec3(0.0), mass=1.0, radius=0.25)
        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        camera.create_default_light()
        ray_values = np.zeros((1, 1, 2, 2, 3), dtype=np.float32)
        for sample_index, x in enumerate((-0.3, 0.3)):
            direction = np.array([x, 0.0, -2.0], dtype=np.float32)
            ray_values[0, 0, sample_index, 1] = direction / np.linalg.norm(direction)
        rays = wp.array(ray_values, dtype=wp.vec3f, device="cpu")
        transforms = self._identity_transforms(1)
        ssaa_hdr = camera.allocate_image_color_hdr(1, 1, 1)
        msaa_hdr = camera.allocate_image_color_hdr(1, 1, 1)

        camera.update(
            model.state(),
            transforms,
            rays,
            hdr_color_image=ssaa_hdr,
            render_config=camera.RenderConfig(anti_aliasing=camera.AntiAliasing.SSAA),
        )
        camera.update(
            model.state(),
            transforms,
            rays,
            hdr_color_image=msaa_hdr,
            render_config=camera.RenderConfig(anti_aliasing=camera.AntiAliasing.MSAA),
        )

        np.testing.assert_allclose(msaa_hdr.numpy(), ssaa_hdr.numpy(), atol=1.0e-6)

    def test_msaa_reuses_shading_for_one_particle(self) -> None:
        """Shade repeated hits on one particle using the first covered sample."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_particle(pos=wp.vec3(0.0, 0.0, -2.0), vel=wp.vec3(0.0), mass=1.0, radius=0.75)
        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        camera.create_default_light()
        transforms = self._identity_transforms(1)
        rays = SensorCamera.compute_camera_rays_pinhole(1, 1, fov=0.8, sample_count=3, device="cpu")
        first_rays = wp.array(rays.numpy()[:, :, 0:1].copy(), dtype=wp.vec3f, device="cpu")
        first_hdr = camera.allocate_image_color_hdr(1, 1, 1)
        msaa_hdr = camera.allocate_image_color_hdr(1, 1, 1)

        camera.update(model.state(), transforms, first_rays, hdr_color_image=first_hdr)
        camera.update(
            model.state(),
            transforms,
            rays,
            hdr_color_image=msaa_hdr,
            render_config=camera.RenderConfig(anti_aliasing=camera.AntiAliasing.MSAA),
        )

        np.testing.assert_allclose(msaa_hdr.numpy(), first_hdr.numpy(), atol=1.0e-6)

    def test_msaa_reuses_shading_per_deformable_face(self) -> None:
        """Group repeated hits on one cloth face without merging different faces."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0),
            vertices=[
                wp.vec3(-0.8, -0.3, -2.0),
                wp.vec3(-0.2, -0.3, -2.0),
                wp.vec3(-0.5, 0.5, -2.0),
                wp.vec3(0.2, -0.3, -2.0),
                wp.vec3(0.8, -0.3, -2.3),
                wp.vec3(0.5, 0.5, -2.0),
            ],
            indices=[0, 1, 2, 3, 4, 5],
            density=1.0,
        )
        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        camera.create_default_light()
        # A nearby spotlight makes shading vary across one planar face, so this
        # test can distinguish per-face reuse from per-sample shading.
        camera._render_context._lights_type = wp.array([LightType.SPOTLIGHT], dtype=wp.int32, device="cpu")
        camera._render_context._lights_position = wp.array([wp.vec3f(-0.5, 0.0, 0.0)], dtype=wp.vec3f, device="cpu")
        camera._render_context._lights_orientation = wp.array([wp.vec3f(0.0, 0.0, -1.0)], dtype=wp.vec3f, device="cpu")
        state = model.state()
        transforms = self._identity_transforms(1)
        ray_values = np.zeros((1, 1, 3, 2, 3), dtype=np.float32)
        for sample_index, target in enumerate(((-0.65, 0.0, -2.0), (-0.45, 0.0, -2.0), (0.5, 0.0, -2.1))):
            direction = np.array(target, dtype=np.float32)
            ray_values[0, 0, sample_index, 1] = direction / np.linalg.norm(direction)
        rays = wp.array(ray_values, dtype=wp.vec3f, device="cpu")
        msaa_hdr = camera.allocate_image_color_hdr(1, 1, 1)
        single_hdr = camera.allocate_image_color_hdr(1, 1, 1)
        single_colors = []
        for sample_index in range(3):
            single_ray = wp.array(ray_values[:, :, sample_index : sample_index + 1], dtype=wp.vec3f, device="cpu")
            camera.update(state, transforms, single_ray, hdr_color_image=single_hdr)
            single_colors.append(single_hdr.numpy().copy())
        camera.update(
            state,
            transforms,
            rays,
            hdr_color_image=msaa_hdr,
            render_config=camera.RenderConfig(anti_aliasing=camera.AntiAliasing.MSAA),
        )

        self.assertGreater(np.max(np.abs(single_colors[0] - single_colors[1])), 1.0e-4)
        self.assertGreater(np.max(np.abs(single_colors[1] - single_colors[2])), 1.0e-4)
        np.testing.assert_allclose(msaa_hdr.numpy(), (2.0 * single_colors[0] + single_colors[2]) / 3.0, atol=1.0e-6)

    def test_update_rejects_multisample_rays_without_anti_aliasing(self) -> None:
        """Reject multisampled rays when the resolve mode is left at NONE."""
        model, camera = self._build_sphere_scene()
        rays = SensorCamera.compute_camera_rays_pinhole(1, 1, fov=1.0, sample_count=4, device="cpu")
        color = camera.allocate_image_color(1, 1, 1)

        with self.assertRaisesRegex(ValueError, "anti_aliasing"):
            camera.update(model.state(), self._identity_transforms(1), rays, color_image=color)

    def test_update_syncs_deformables_by_default(self) -> None:
        """Verify update() syncs deformable meshes by default and skips it with sync_deformables=False."""
        width, height = 8, 6
        model, camera = self._build_sphere_scene()
        state = model.state()
        rays = self._rays(width, height)
        transforms = self._identity_transforms(model.world_count)
        depth = wp.zeros((model.world_count, height, width), dtype=wp.float32, device="cpu")

        # Spy on the internal render-context sync to observe who triggers it.
        calls = []
        real_update = camera._render_context.update
        camera._render_context.update = lambda state, deformable_visuals=None: calls.append(state)
        try:
            camera.update(state, transforms, rays, depth_image=depth)
            self.assertEqual(len(calls), 1, "update() must sync deformable meshes by default")

            camera.update(state, transforms, rays, depth_image=depth, sync_deformables=False)
            self.assertEqual(len(calls), 1, "sync_deformables=False must skip the sync")

            camera.sync_deformable_meshes(state)
            self.assertEqual(len(calls), 2, "sync_deformable_meshes() must sync explicitly")
        finally:
            camera._render_context.update = real_update

        # The render still produced a valid frame (rigid scene needs no sync).
        self.assertGreater(float(depth.numpy()[0, height // 2, width // 2]), 0.0)

    def test_scene_config_from_model(self) -> None:
        """Verify a model-backed SensorCamera exposes output buffers, static utils, and scene config."""
        width, height = 4, 3
        model, camera = self._build_sphere_scene()
        view_count = model.world_count

        self.assertFalse(hasattr(model, "render_context"))
        self.assertFalse(hasattr(camera, "render_context"))
        self.assertEqual(camera.device, model.device)
        self.assertFalse(hasattr(camera, "_model_ref"))

        output_specs = (
            (camera.allocate_image(view_count, width, height, wp.float32), wp.float32),
            (camera.allocate_image_color(view_count, width, height), wp.uint32),
            (camera.allocate_image_depth(view_count, width, height), wp.float32),
            (camera.allocate_image_depth_forward(view_count, width, height), wp.float32),
            (camera.allocate_image_shape_index(view_count, width, height), wp.uint32),
            (camera.allocate_image_normal(view_count, width, height), wp.vec3f),
            (camera.allocate_image_albedo(view_count, width, height), wp.uint32),
            (camera.allocate_image_color_hdr(view_count, width, height), wp.vec3f),
        )
        for output, dtype in output_specs:
            with self.subTest(dtype=dtype):
                self.assertEqual(output.shape, (view_count, height, width))
                self.assertEqual(output.dtype, dtype)
                self.assertEqual(output.device, model.device)
        color_rgba = SensorCamera.Utils.to_rgba_from_color(camera.allocate_image_color(view_count, width, height))
        self.assertEqual(color_rgba.shape, (view_count, height, width, 4))
        # Scene configuration is surfaced on the camera; the render context is private.
        camera.create_default_light(enable_shadows=True)
        camera.assign_checkerboard_material(shape_indices=[0])

    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_update_requires_arrays_on_model_device(self) -> None:
        """Verify update rejects rays or transforms that are not on the model device."""
        width, height = 2, 2
        model = self._sphere_world_builder().finalize(device="cuda:0")
        camera = SensorCamera(model)
        self.assertEqual(camera.device, model.device)
        state = model.state()

        cpu_rays = self._rays(width, height, device="cpu")
        cpu_transforms = self._identity_transforms(model.world_count, device="cpu")
        cuda_rays = self._rays(width, height, device="cuda:0")
        cuda_transforms = self._identity_transforms(model.world_count, device="cuda:0")

        with self.assertRaisesRegex(RuntimeError, "camera_transforms must be on the model device"):
            camera.update(state, cpu_transforms, cuda_rays)
        with self.assertRaisesRegex(RuntimeError, "camera_rays must be on the model device"):
            camera.update(state, cuda_transforms, cpu_rays)

    def test_fully_transparent_shape_does_not_occlude(self, device: str = "cpu", backend: str = "warp") -> None:
        """A shape with opacity 0 is skipped, so the shape behind it stays visible."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        ball_body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, -3.0), q=wp.quat_identity()))
        ball = builder.add_shape_sphere(ball_body, radius=0.5, color=(1.0, 0.0, 0.0))
        helper_body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, -1.5), q=wp.quat_identity()))
        helper = builder.add_shape_box(helper_body, hx=1.0, hy=1.0, hz=0.05, opacity=0.0)
        model = builder.finalize(device=device)
        if backend == "optix":
            model.bvh_build_shapes(model.state(), backend="optix")
        camera = SensorCamera(model, backend=backend)
        rays = self._rays(8, 8, fov=math.radians(40.0), device=device)
        depth = wp.zeros((1, 8, 8), dtype=wp.float32, device=device)
        shape_index = wp.zeros((1, 8, 8), dtype=wp.uint32, device=device)
        camera.update(
            model.state(),
            self._identity_transforms(1, device),
            rays,
            depth_image=depth,
            shape_index_image=shape_index,
        )

        self.assertEqual(int(shape_index.numpy()[0, 4, 4]), ball)
        self.assertNotIn(helper, np.unique(shape_index.numpy()))
        self.assertAlmostEqual(float(depth.numpy()[0, 4, 4]), 2.5, delta=0.05)

    def test_camera_inside_box_sees_its_walls(self, device: str = "cpu", backend: str = "warp") -> None:
        """See the box's walls from inside and release old OptiX shapes after rebuilding."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        box = builder.add_shape_box(body=-1, hx=1.0, hy=1.0, hz=1.0)
        model = builder.finalize(device=device)
        state = model.state()
        if backend == "optix":
            model.bvh_build_shapes(state, backend="optix")
        camera = SensorCamera(model, backend=backend)
        depth = wp.zeros((1, 8, 8), dtype=wp.float32, device=device)
        shape_index = wp.zeros((1, 8, 8), dtype=wp.uint32, device=device)
        camera.update(
            state,
            self._identity_transforms(1, device),
            self._rays(8, 8, fov=math.radians(40.0), device=device),
            depth_image=depth,
            shape_index_image=shape_index,
        )

        np.testing.assert_array_equal(shape_index.numpy(), box)
        self.assertAlmostEqual(float(depth.numpy()[0, 4, 4]), 1.0, delta=0.05)

        if backend == "optix":
            old_shapes = weakref.ref(model.optix_shapes)
            model.bvh_build_shapes(state, backend="optix")
            self.assertIsNone(old_shapes(), "A cached camera kernel retained the previous OptiX shapes")

    def test_update_renders_from_camera_transforms(self) -> None:
        """Verify SensorCamera renders from the camera transforms passed to update."""
        width, height = 16, 12
        model, camera = self._build_sphere_scene()
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count

        depth = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")
        shape_index = wp.zeros((view_count, height, width), dtype=wp.uint32, device="cpu")

        # Identity transforms see the sphere placed in front of the camera.
        camera_transforms = self._identity_transforms(view_count)
        camera.update(state, camera_transforms, rays, depth_image=depth, shape_index_image=shape_index)

        center = (0, height // 2, width // 2)
        identity_center_depth = float(depth.numpy()[center])
        self.assertGreater(identity_center_depth, 0.0)
        self.assertTrue(np.any(shape_index.numpy() != 0xFFFFFFFF))
        self.assertFalse(hasattr(model, "render_context"))

        # Move the camera behind the sphere; the center ray no longer hits it.
        behind = np.tile(np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (view_count, 1))
        camera_transforms.assign(behind)
        depth.zero_()
        camera.update(state, camera_transforms, rays, depth_image=depth)
        self.assertEqual(float(depth.numpy()[center]), 0.0)

    def test_convex_hull_renders_like_its_mesh(self, device: str = "cpu", backend: str = "warp") -> None:
        """Verify convex-hull shapes render, matching the same geometry added as a triangle mesh.

        The box mesh has per-face vertices with normals and UVs, which the hull's collision mesh
        deduplicates, so the hull must not shade with the source mesh's per-vertex normals.
        """
        width, height = 16, 16
        depths, normals = [], []
        for convex in (True, False):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            mesh = newton.Mesh.create_box(0.2, 0.2, 0.1, compute_inertia=False)
            if convex:
                builder.add_shape_convex_hull(-1, mesh=mesh)
            else:
                builder.add_shape_mesh(-1, mesh=mesh)
            model = builder.finalize(device=device)
            if backend == "optix":
                model.bvh_build_shapes(model.state(), backend="optix")
            camera = SensorCamera(model, backend=backend)
            # Camera 2 m above the origin looking down -Z at the box's top face (z = 0.1 m).
            above = np.array([[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
            depth = camera.allocate_image_depth(1, width, height)
            normal = camera.allocate_image_normal(1, width, height)
            camera.update(
                model.state(),
                wp.array(above, dtype=wp.transformf, device=device),
                self._rays(width, height, math.radians(30.0), device=device),
                depth_image=depth,
                normal_image=normal,
            )
            depths.append(depth.numpy()[0])
            normals.append(normal.numpy()[0])

        np.testing.assert_allclose(depths[0][height // 2, width // 2], 1.9, atol=1e-3)
        np.testing.assert_allclose(depths[0], depths[1], atol=1e-3)
        np.testing.assert_allclose(normals[0][height // 2, width // 2], (0.0, 0.0, 1.0), atol=1e-3)
        np.testing.assert_allclose(normals[0], normals[1], atol=1e-3)

    def test_update_respects_disable_clear_flag(self) -> None:
        """Verify SensorCamera clears output images for DISABLE_CLEAR worlds."""
        width, height = 16, 12
        model, camera = self._build_sphere_scene(world_count=2)
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count

        camera.default_clear_data = SensorCamera.ClearData(clear_depth=-2.0, clear_shape_index=123)
        world_indices = wp.array(
            [0, int(SensorCamera.WorldRenderFlag.DISABLE_CLEAR)],
            dtype=wp.int32,
            device="cpu",
        )
        depth = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")
        shape_index = wp.zeros((view_count, height, width), dtype=wp.uint32, device="cpu")

        camera.update(
            state,
            self._identity_transforms(view_count),
            rays,
            depth_image=depth,
            shape_index_image=shape_index,
            world_indices=world_indices,
        )

        depth_np = depth.numpy()
        shape_index_np = shape_index.numpy()
        self.assertGreater(float(depth_np[0, height // 2, width // 2]), 0.0)
        self.assertEqual(float(depth_np[1, height // 2, width // 2]), -2.0)
        self.assertEqual(int(shape_index_np[1, height // 2, width // 2]), 123)

    def test_update_clears_reserved_and_out_of_range_world_indices(self) -> None:
        """Verify -1 (reserved global) and out-of-range world indices clear, not preserve."""
        width, height = 16, 12
        model, camera = self._build_sphere_scene(world_count=2)
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count

        camera.default_clear_data = SensorCamera.ClearData(clear_depth=-2.0)
        # View 0: -1 is reserved for future global-world rendering (unsupported);
        # view 1: an index >= world_count. Neither is a sentinel, so both clear.
        world_indices = wp.array([-1, model.world_count], dtype=wp.int32, device="cpu")
        depth = wp.full((view_count, height, width), value=42.0, dtype=wp.float32, device="cpu")

        camera.update(
            state,
            self._identity_transforms(view_count),
            rays,
            depth_image=depth,
            world_indices=world_indices,
        )

        depth_np = depth.numpy()
        # Both views are cleared to the clear value, not left at the 42.0 prefill.
        np.testing.assert_allclose(depth_np[0], -2.0)
        np.testing.assert_allclose(depth_np[1], -2.0)

    def test_update_respects_disable_preserve_flag(self) -> None:
        """Verify SensorCamera preserves output images for DISABLE_PRESERVE worlds."""
        width, height = 16, 12
        model, camera = self._build_sphere_scene(world_count=2)
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count

        world_indices = wp.array(
            [0, int(SensorCamera.WorldRenderFlag.DISABLE_PRESERVE)],
            dtype=wp.int32,
            device="cpu",
        )
        depth = wp.full((view_count, height, width), value=42.0, dtype=wp.float32, device="cpu")
        shape_index = wp.full((view_count, height, width), value=456, dtype=wp.uint32, device="cpu")

        camera.update(
            state,
            self._identity_transforms(view_count),
            rays,
            depth_image=depth,
            shape_index_image=shape_index,
            world_indices=world_indices,
        )

        depth_np = depth.numpy()
        shape_index_np = shape_index.numpy()
        self.assertGreater(float(depth_np[0, height // 2, width // 2]), 0.0)
        np.testing.assert_allclose(depth_np[1], 42.0)
        np.testing.assert_array_equal(shape_index_np[1], np.full((height, width), 456, dtype=np.uint32))

    def test_update_defaults_world_indices_to_identity(self) -> None:
        """Verify update maps view i to world i when world_indices is omitted."""
        width, height = 16, 12
        model, camera = self._build_sphere_scene(world_count=2)
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count
        depth = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")

        # No world_indices passed: each view renders its own world (identity mapping).
        camera.update(state, self._identity_transforms(view_count), rays, depth_image=depth)

        center = (height // 2, width // 2)
        self.assertTrue(all(float(depth.numpy()[v][center]) > 0.0 for v in range(view_count)))

    def test_update_without_world_indices_maps_view_to_world(self) -> None:
        """Verify omitting world_indices renders view i into world i, with no cached mapping array."""
        width, height = 8, 6
        model, camera = self._build_sphere_scene(world_count=5)
        state = model.state()
        rays = self._rays(width, height)
        center = (height // 2, width // 2)

        # The sensor holds no default-mapping array; the renderer uses the view index.
        self.assertFalse(hasattr(camera, "_default_world_indices"))

        # Rendering different view counts (each <= world_count) works with no mapping;
        # each view renders its own world, so every view sees its sphere.
        for view_count in (3, 5, 2, 4):
            depth = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")
            camera.update(state, self._identity_transforms(view_count), rays, depth_image=depth)
            self.assertTrue(all(float(depth.numpy()[v][center]) > 0.0 for v in range(view_count)))

    def test_world_indices_decouple_views_from_worlds(self) -> None:
        """Verify multiple views can render one shared world from different poses."""
        width, height = 8, 6
        # One world (sphere at z=-2) but three views, all rendering world 0.
        model, camera = self._build_sphere_scene()
        state = model.state()
        rays = self._rays(width, height)
        self.assertEqual(model.world_count, 1)

        # Three views of world 0 from progressively closer poses.
        transforms = np.tile(_IDENTITY_XFORM, (3, 1))
        transforms[1, 2] = -0.5
        transforms[2, 2] = -1.0
        camera_transforms = wp.array(transforms, dtype=wp.transformf, device="cpu")
        world_indices = wp.array(np.zeros(3, dtype=np.int32), dtype=wp.int32, device="cpu")

        depth = camera.allocate_image_depth(3, width, height)
        self.assertEqual(depth.shape, (3, height, width))
        camera.update(state, camera_transforms, rays, depth_image=depth, world_indices=world_indices)

        d = depth.numpy()
        center = (height // 2, width // 2)
        self.assertTrue(all(float(d[v][center]) > 0.0 for v in range(3)))
        # The closer camera measures a smaller hit distance.
        self.assertGreater(float(d[0][center]), float(d[2][center]))

    def test_update_rejects_default_world_indices_exceeding_world_count(self) -> None:
        """Verify the default identity mapping is rejected when there are more views than worlds."""
        width, height = 8, 6
        model, camera = self._build_sphere_scene()  # 1 world
        state = model.state()
        rays = self._rays(width, height)
        # Two views on a one-world model with no explicit mapping would index world 1.
        camera_transforms = self._identity_transforms(2)
        depth = wp.zeros((2, height, width), dtype=wp.float32, device="cpu")
        with self.assertRaisesRegex(ValueError, "exceeds model.world_count"):
            camera.update(state, camera_transforms, rays, depth_image=depth)

        # An explicit mapping to the valid world renders both views.
        world_indices = wp.array(np.zeros(2, dtype=np.int32), dtype=wp.int32, device="cpu")
        camera.update(state, camera_transforms, rays, depth_image=depth, world_indices=world_indices)
        center = (height // 2, width // 2)
        self.assertTrue(all(float(depth.numpy()[v][center]) > 0.0 for v in range(2)))

    def test_bound_camera_outputs(self) -> None:
        """Verify bound-sensor depth for hits and misses in every world across anti-aliasing modes."""
        # A quad 2 m in front of a global camera, replicated into two worlds: the image center hits
        # the quad and the corners miss it.
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        quad = np.array([[-0.5, -0.5, -2.0], [0.5, -0.5, -2.0], [0.5, 0.5, -2.0], [-0.5, 0.5, -2.0]])
        world.add_shape_mesh(-1, mesh=newton.Mesh(quad.astype(np.float32), [0, 1, 2, 0, 2, 3]))
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_camera(-1, fov=math.radians(60.0), label="cam")
        builder.replicate(world, 2)
        width, height = 8, 8
        center, corner = (height // 2, width // 2), (0, 0)
        modes = (
            (SensorCamera.AntiAliasing.NONE, 1),
            (SensorCamera.AntiAliasing.SSAA, 4),
            (SensorCamera.AntiAliasing.MSAA, 4),
        )
        for device in get_test_devices():
            model = builder.finalize(device=device)
            state = model.state()
            for mode, samples in modes:
                with self.subTest(device=str(device), anti_aliasing=mode.name):
                    camera = SensorCamera(
                        model,
                        cameras="cam",
                        width=width,
                        height=height,
                        sample_count=samples,
                        default_render_config=SensorCamera.RenderConfig(anti_aliasing=mode),
                    )
                    np.testing.assert_array_equal(camera.view_world.numpy(), [0, 1])
                    depth = camera.allocate_image_depth()
                    camera.update(state, depth_image=depth)

                    depth_np = depth.numpy()
                    for view in range(2):
                        # Hit: depth to the quad. Miss: the clear value.
                        self.assertAlmostEqual(float(depth_np[view][center]), 2.0, delta=0.05)
                        self.assertEqual(float(depth_np[view][corner]), 0.0)

    def test_bound_camera_ray_sources(self) -> None:
        """Verify projected, given and site rays, clip ranges, view tables, and that given rays are copied."""
        # A quad 2 m in front of the origin, where every camera and the site sit.
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        quad = np.array([[-0.5, -0.5, -2.0], [0.5, -0.5, -2.0], [0.5, 0.5, -2.0], [-0.5, 0.5, -2.0]])
        world.add_shape_mesh(-1, mesh=newton.Mesh(quad.astype(np.float32), [0, 1, 2, 0, 2, 3]))
        world.add_site(-1, label="site")
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        fov = math.radians(60.0)
        builder.add_camera(-1, fov=fov, label="pinhole")
        cam_a = builder.add_camera(-1, fov=fov, label="cam_a")
        builder.add_camera(-1, fov=fov, label="cam_b")
        builder.replicate(world, 1)
        width, height = 8, 8
        center = (height // 2, width // 2)
        for device in get_test_devices():
            model = builder.finalize(device=device)
            state = model.state()

            def render(camera, state=state):
                depth = camera.allocate_image_depth()
                camera.update(state, depth_image=depth)
                return depth.numpy()

            with self.subTest(device=str(device)):
                # The in-kernel pinhole generator matches the same camera given precomputed pinhole rays.
                hit_rays = SensorCamera.compute_camera_rays_pinhole(width, height, fov=fov, device=device)
                generated = render(SensorCamera(model, cameras="pinhole", width=width, height=height))
                camera = SensorCamera(model, cameras="pinhole", width=width, height=height)
                camera.set_camera_rays(hit_rays, cameras="pinhole")
                given = render(camera)
                self.assertAlmostEqual(float(generated[0][center]), 2.0, delta=0.05)
                np.testing.assert_allclose(generated, given, atol=1e-4)

                # A near clip behind the quad and a far clip in front of it both turn the hit into a miss.
                for clip in ((2.5, 10.0), (0.01, 1.5)):
                    camera = SensorCamera(model, cameras="pinhole", width=width, height=height, clipping_range=clip)
                    self.assertEqual(float(render(camera)[0][center]), 0.0, msg=f"clipping_range={clip}")

                # Given rays are copied into the sensor: reusing the caller's buffer after a call must not
                # change the stored rays, even when a later call re-packs the storage.
                buffer = wp.clone(hit_rays)
                camera = SensorCamera(model, cameras="cam_*", width=width, height=height)
                self.assertIsNone(camera.view_site)
                camera.set_camera_rays(buffer, cameras="cam_a")
                storage = camera._camera_rays.ptr
                camera.set_camera_rays(buffer, cameras="cam_a")
                self.assertEqual(camera._camera_rays.ptr, storage)
                buffer.zero_()
                camera.set_camera_rays(buffer, cameras="cam_b")
                depth = render(camera)
                view_a = camera.view_camera.numpy().tolist().index(cam_a)
                self.assertAlmostEqual(float(depth[view_a][center]), 2.0, delta=0.05)
                self.assertEqual(float(depth[1 - view_a][center]), 0.0)
                with self.assertRaises(ValueError):
                    camera.set_camera_rays(hit_rays, sites="site")

                # Reselecting views reuses free slots without moving the storage, so a graph captured
                # earlier renders the new rays.
                if wp.get_device(device).is_cuda and wp.is_mempool_enabled(device):
                    depth = camera.allocate_image_depth()
                    camera.update(state, depth_image=depth)
                    with wp.ScopedCapture(device=device) as capture:
                        camera.update(state, depth_image=depth)
                    storage = camera._camera_rays.ptr
                    for rays, selection, expected in (
                        (hit_rays, "cam_*", (2.0, 2.0)),  # both views share slot 0; slot 1 becomes free
                        (wp.zeros_like(hit_rays), "cam_a", (0.0, 2.0)),  # cam_a moves to the free slot 1
                    ):
                        camera.set_camera_rays(rays, cameras=selection)
                        self.assertEqual(camera._camera_rays.ptr, storage, msg=selection)
                        wp.capture_launch(capture.graph)
                        center_depth = depth.numpy()[:, center[0], center[1]]
                        np.testing.assert_allclose(center_depth[[view_a, 1 - view_a]], expected, atol=0.05)

                # Sites have no intrinsics and render only once given rays.
                camera = SensorCamera(model, sites="site", width=width, height=height)
                self.assertIsNone(camera.view_camera)
                self.assertEqual(camera.view_site.numpy().tolist(), [model.shape_label.index("site")])
                with self.assertRaises(RuntimeError):
                    render(camera)
                with self.assertRaises(ValueError):
                    camera.set_camera_rays(hit_rays, cameras="cam_a")
                camera.set_camera_rays(hit_rays, sites="site")
                self.assertAlmostEqual(float(render(camera)[0][center]), 2.0, delta=0.05)

                # Without a selection, set_camera_rays() replaces the rays of every view.
                camera = SensorCamera(model, cameras="*", width=width, height=height)
                self.assertEqual(camera.view_count, 3)
                np.testing.assert_allclose(render(camera)[:, center[0], center[1]], 2.0, atol=0.05)
                camera.set_camera_rays(wp.zeros_like(hit_rays))
                np.testing.assert_allclose(render(camera)[:, center[0], center[1]], 0.0)

    def test_site_sensor_without_cameras(self) -> None:
        """Verify a site-bound sensor renders on a model without cameras in the default ray mode."""
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        quad = np.array([[-0.5, -0.5, -2.0], [0.5, -0.5, -2.0], [0.5, 0.5, -2.0], [-0.5, 0.5, -2.0]])
        world.add_shape_mesh(-1, mesh=newton.Mesh(quad.astype(np.float32), [0, 1, 2, 0, 2, 3]))
        world.add_site(-1, label="site")
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, 1)
        width = height = 8
        for device in get_test_devices():
            with self.subTest(device=str(device)):
                model = builder.finalize(device=device)
                self.assertEqual(model.camera_count, 0)
                camera = SensorCamera(model, sites="site", width=width, height=height)
                camera.set_camera_rays(SensorCamera.compute_camera_rays_pinhole(width, height, fov=1.0, device=device))
                depth = camera.allocate_image_depth()
                camera.update(model.state(), depth_image=depth)
                self.assertAlmostEqual(float(depth.numpy()[0, height // 2, width // 2]), 2.0, delta=0.05)

    def test_bound_pinhole_follows_model_and_state(self) -> None:
        """Verify bound views follow intrinsics changes and body poses, also in a captured graph."""
        # A 1 m quad 2 m in front of the camera: a 60-degree corner ray misses it, a 4x longer lens hits it.
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        quad = np.array([[-0.5, -0.5, -2.0], [0.5, -0.5, -2.0], [0.5, 0.5, -2.0], [-0.5, 0.5, -2.0]])
        world.add_shape_mesh(-1, mesh=newton.Mesh(quad.astype(np.float32), [0, 1, 2, 0, 2, 3]))
        world.add_camera(-1, fov=math.radians(60.0), label="pinhole")
        body = world.add_body(xform=wp.transform_identity(), label="body")
        world.add_camera(body, xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()), label="mounted")
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, 1)
        corner = (0, 0)
        for device in get_test_devices():
            with self.subTest(device=str(device)):
                model = builder.finalize(device=device)
                state = model.state()
                camera = SensorCamera(model, cameras="pinhole", width=8, height=8)
                self.assertEqual(camera._camera_rays.size, 0)
                depth = camera.allocate_image_depth()
                focal = model.camera_focal_length.numpy()

                camera.update(state, depth_image=depth)
                self.assertEqual(float(depth.numpy()[0][corner]), 0.0)
                model.camera_focal_length.assign(focal * 4.0)
                camera.update(state, depth_image=depth)
                self.assertGreater(float(depth.numpy()[0][corner]), 2.0)

                if wp.get_device(device).is_cuda and wp.is_mempool_enabled(device):
                    model.camera_focal_length.assign(focal)
                    with wp.ScopedCapture(device=device) as capture:
                        camera.update(state, depth_image=depth)
                    wp.capture_launch(capture.graph)
                    self.assertEqual(float(depth.numpy()[0][corner]), 0.0)
                    model.camera_focal_length.assign(focal * 4.0)
                    wp.capture_launch(capture.graph)
                    self.assertGreater(float(depth.numpy()[0][corner]), 2.0)

                # A camera on a body follows the body pose in the state.
                mounted = SensorCamera(model, cameras="mounted", width=8, height=8)
                depth = mounted.allocate_image_depth()
                center = (4, 4)
                for height in (0.0, 1.0):
                    state.body_q.assign([wp.transform((0.0, 0.0, height), wp.quat_identity())])
                    mounted.update(state, depth_image=depth)
                    self.assertAlmostEqual(float(depth.numpy()[0][center]), 2.5 + height, delta=0.05)

    def test_camera_aperture_follows_image_aspect(self) -> None:
        """Verify apertures keep the camera's pixel aspect ratio at any image aspect ratio."""
        world = newton.ModelBuilder()
        world.add_shape_sphere(-1, xform=wp.transform((0.0, 0.0, -2.0), wp.quat_identity()), radius=0.5)
        world.add_camera(-1, focal_length=0.05, horizontal_aperture=0.036, vertical_aperture=0.024, label="square")
        # Pixels twice as tall as wide: the aperture spans a 36 x 12 px image exactly.
        world.add_camera(
            -1,
            focal_length=0.05,
            horizontal_aperture=0.036,
            vertical_aperture=0.024,
            pixel_aspect_ratio=0.5,
            label="tall_pixels",
        )
        world.add_camera(-1, focal_length=0.05, vertical_aperture=0.024, label="vertical_only")
        builder = newton.ModelBuilder()
        builder.replicate(world, 1)
        # Expected (horizontal, vertical) aperture over focal length, per image size and camera.
        cases = {
            (48, 32): {"square": (0.72, 0.48), "tall_pixels": (0.72, 0.96), "vertical_only": (0.72, 0.48)},
            (64, 64): {"square": (0.72, 0.72), "tall_pixels": (0.72, 1.44), "vertical_only": (0.48, 0.48)},
            (36, 12): {"square": (1.44, 0.48), "tall_pixels": (0.72, 0.48), "vertical_only": (1.44, 0.48)},
        }
        for device in get_test_devices():
            model = builder.finalize(device=device)
            labels = [label.rsplit("/", 1)[-1] for label in model.camera_label]
            for (width, height), expected in cases.items():
                with self.subTest(device=str(device), size=(width, height)):
                    camera = SensorCamera(model, cameras="*", width=width, height=height)
                    camera._compute_pinhole_params(camera._view_pinhole)
                    pinhole = camera._view_pinhole.numpy()
                    for view, camera_index in enumerate(camera.view_camera.numpy()):
                        name = labels[camera_index]
                        np.testing.assert_allclose(pinhole[view][:2], expected[name], rtol=1e-5, err_msg=name)

    def test_replicate_and_collapse_move_cameras(self) -> None:
        """Verify fixed cameras follow replicated copies and cameras on merged bodies follow the merge."""
        source = newton.ModelBuilder()
        root = source.add_link(mass=1.0)
        child = source.add_link(mass=1.0)
        joints = [
            source.add_joint_free(root),
            source.add_joint_fixed(root, child, parent_xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity())),
        ]
        source.add_articulation(joints)
        mounted = source.add_camera(child, xform=wp.transform((0.0, 0.5, 0.0), wp.quat_identity()))
        fixed_xform = wp.transform((1.0, 0.0, 0.0), wp.quat_rpy(0.3, 0.0, 0.0))
        fixed = source.add_camera(-1, xform=fixed_xform)
        source.collapse_fixed_joints()
        self.assertEqual(source.camera_body[mounted], root)
        np.testing.assert_allclose(np.asarray(source.camera_transform[mounted])[:3], [0.0, 0.5, 1.0], atol=1e-6)

        xforms = [
            wp.transform((2.0, 0.0, 0.0), wp.quat_rpy(0.0, 0.0, 0.5 * math.pi)),
            wp.transform((0.0, 3.0, 0.0), wp.quat_identity()),
        ]
        scene = newton.ModelBuilder()
        scene.replicate(source, len(xforms), xforms=xforms)
        for copy, xform in enumerate(xforms):
            with self.subTest(copy=copy):
                offset = copy * source.camera_count
                self.assertEqual(scene.camera_body[offset + mounted], copy * source.body_count + root)
                np.testing.assert_allclose(
                    np.asarray(scene.camera_transform[offset + mounted]),
                    np.asarray(source.camera_transform[mounted]),
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    np.asarray(scene.camera_transform[offset + fixed]), np.asarray(xform * fixed_xform), atol=1e-6
                )

    def test_bound_camera_planar_clipping(self) -> None:
        """Verify projected rays clip on depth along -Z while given rays clip along each ray."""
        # A wide wall 2 m in front of the cameras. With a 90-degree field of view the corner ray of an
        # 8 x 8 image reaches the wall about 3.2 m away.
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        wall = np.array([[-50.0, -50.0, -2.0], [50.0, -50.0, -2.0], [50.0, 50.0, -2.0], [-50.0, 50.0, -2.0]])
        world.add_shape_mesh(-1, mesh=newton.Mesh(wall.astype(np.float32), [0, 1, 2, 0, 2, 3]))
        fov = math.radians(90.0)
        world.add_camera(-1, fov=fov, clipping_range=(0.1, 2.05), label="pinhole")
        world.add_camera(-1, fov=fov, clipping_range=(0.1, 2.05), label="given")
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, 1)
        width = height = 8
        center, corner = (height // 2, width // 2), (0, 0)
        for device in get_test_devices():
            with self.subTest(device=str(device)):
                model = builder.finalize(device=device)
                state = model.state()
                rays = SensorCamera.compute_camera_rays_pinhole(width, height, fov=fov, device=device)
                expected_corner = float(np.linalg.norm(rays.numpy()[0, 0, 0, 1] * 2.0 / -rays.numpy()[0, 0, 0, 1][2]))
                camera = SensorCamera(model, cameras="*", width=width, height=height)
                camera.set_camera_rays(rays, cameras="given")
                depth = camera.allocate_image_depth()
                camera.update(state, depth_image=depth)
                depth_np = depth.numpy()
                views = camera.view_camera.numpy().tolist()
                pinhole_view, given_view = views.index(0), views.index(1)
                # The wall is 2 m deep everywhere, inside the pinhole camera's 2.05 m far plane.
                self.assertAlmostEqual(float(depth_np[pinhole_view][corner]), expected_corner, delta=0.02)
                self.assertAlmostEqual(float(depth_np[pinhole_view][center]), 2.0, delta=0.05)
                # Along the ray, the corner is beyond 2.05 m and clipped; the center is not.
                self.assertEqual(float(depth_np[given_view][corner]), 0.0)
                self.assertAlmostEqual(float(depth_np[given_view][center]), 2.0, delta=0.05)

                # Rays passed to one update() call clip along the ray for every view.
                camera.update(state, camera_rays=rays, depth_image=depth)
                self.assertEqual(float(depth.numpy()[pinhole_view][corner]), 0.0)
                self.assertAlmostEqual(float(depth.numpy()[pinhole_view][center]), 2.0, delta=0.05)

    def test_bound_camera_rejects_invalid_arrays(self) -> None:
        """Verify bound sensors validate caller arrays and define their attributes when unbound."""
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        world.add_camera(-1, fov=1.0, label="cam")
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, 2)
        model = builder.finalize(device="cpu")
        state = model.state()

        unbound = SensorCamera(model)
        for name in ("width", "height", "sample_count", "view_count", "view_camera", "view_site", "view_world"):
            self.assertIsNone(getattr(unbound, name), name)

        # The image size belongs to the sensor, not the camera.
        with self.assertRaisesRegex(ValueError, "width and height are required"):
            SensorCamera(model, cameras="cam", width=4)

        # Several samples per pixel need an anti-aliasing mode that combines them.
        with self.assertRaisesRegex(ValueError, "sample_count > 1 requires"):
            SensorCamera(model, cameras="cam", width=4, height=4, sample_count=4)

        camera = SensorCamera(model, cameras="cam", width=4, height=4)
        depth = camera.allocate_image_depth()
        with self.assertRaises(ValueError):
            camera.compute_view_transforms(state, out=wp.zeros(1, dtype=wp.transformf, device="cpu"))
        with self.assertRaises(ValueError):
            camera.compute_view_transforms(state, out=wp.zeros(2, dtype=wp.vec3f, device="cpu"))
        with self.assertRaises(ValueError):
            camera.update(state, wp.zeros(2, dtype=wp.vec3f, device="cpu"), depth_image=depth)
        with self.assertRaises(ValueError):
            camera.update(state, camera_rays=wp.zeros((4, 4), dtype=wp.vec3f, device="cpu"), depth_image=depth)
        rays = SensorCamera.compute_camera_rays_pinhole(4, 4, fov=1.0, device="cpu")
        with self.assertRaises(TypeError):
            camera.set_camera_rays([rays, rays], cameras="cam")

    def test_add_camera_rejects_invalid_input_without_side_effects(self) -> None:
        """Verify rejected cameras leave the builder unchanged."""
        values = newton.ModelBuilder()
        values.add_body()
        with self.assertRaises(TypeError):
            values.add_camera(0.9)
        with self.assertRaises(TypeError):
            values.add_camera("0")
        for intrinsics in (
            {"focal_length": 1.0e39, "vertical_aperture": 0.02},
            {"focal_length": 1.0e-46, "vertical_aperture": 0.02},
            {"focal_length": 0.05, "vertical_aperture": 0.02, "horizontal_aperture_offset": 1.0e39},
        ):
            with self.assertRaises(ValueError, msg=str(intrinsics)):
                values.add_camera(0, **intrinsics)
        self.assertEqual(values.camera_count, 0)
        builder = newton.ModelBuilder()
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="tag", namespace="test", frequency=newton.Model.AttributeFrequency.SHAPE, dtype=wp.float32
            )
        )
        builder.add_camera(-1, label="valid")
        invalid = (
            (ValueError, {"focal_length": float("nan"), "vertical_aperture": 0.02}),
            (ValueError, {"horizontal_aperture_offset": float("inf")}),
            (ValueError, {"clipping_range": (0.1, float("inf"))}),
            (ValueError, {"pixel_aspect_ratio": 0.0}),
            (ValueError, {"pixel_aspect_ratio": float("nan")}),
            (ValueError, {"pixel_aspect_ratio": 1.0e-46}),
            (AttributeError, {"custom_attributes": {"test:missing": 1.0}}),
            (ValueError, {"custom_attributes": {"test:tag": 1.0}}),
            (Exception, {"xform": (1.0, 2.0)}),
        )
        for error, kwargs in invalid:
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}), self.assertRaises(error):
                builder.add_camera(-1, **kwargs)
        self.assertEqual(builder.camera_count, 1)
        for name in (
            "camera_label",
            "camera_world",
            "camera_body",
            "camera_transform",
            "camera_focal_length",
            "camera_pixel_aspect_ratio",
        ):
            self.assertEqual(len(getattr(builder, name)), 1, name)

    @staticmethod
    def _cloth_color_scene(device):
        """Build two overlapping worlds with distinct face colors and views from both sides."""
        colors = np.array([[0.8, 0.1, 0.2], [0.1, 0.6, 0.3], [0.2, 0.3, 0.7], [0.6, 0.4, 0.1]], dtype=np.float32)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for world in range(2):
            cloth = newton.ModelBuilder(up_axis=newton.Axis.Z)
            cloth.add_cloth_mesh(
                pos=wp.vec3(0.0, 0.0, 1.0),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=wp.vec3(0.0),
                vertices=[(x + dx, y, 0.0) for x in (-0.5, 0.5) for dx, y in ((-0.3, -0.3), (0.3, -0.3), (0.0, 0.6))],
                indices=[0, 1, 2, 3, 4, 5],
                density=1.0,
                color=colors[2 * world : 2 * world + 2],
            )
            builder.add_world(cloth)
        model = builder.finalize(device=device)
        camera = SensorCamera(model)
        # Orthographic rays hit the two triangle interiors, away from shared edges.
        rays = np.zeros((1, 2, 1, 2, 3), dtype=np.float32)
        rays[0, :, 0, 0, 0] = (-0.5, 0.5)
        rays[0, :, 0, 1, 2] = -1.0
        rays = wp.array(rays, dtype=wp.vec3f, device=device)
        flip = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi)
        poses = wp.array(
            [wp.transform((0.0, 0.0, z), q) for z, q in ((3.0, wp.quat_identity()), (-1.0, flip)) for _ in range(2)],
            dtype=wp.transformf,
            device=device,
        )
        world_indices = wp.array([1, 0, 1, 0], dtype=wp.int32, device=device)
        expected = colors.reshape(2, 1, 2, 3)[[1, 0, 1, 0]]
        return model, camera, rays, poses, world_indices, expected

    @staticmethod
    def _unpack_rgb(image):
        """Unpack RGB channels from a packed RGBA image."""
        packed = image.numpy()
        return np.stack([(packed >> shift) & 0xFF for shift in (0, 8, 16)], axis=-1)

    def test_cloth_albedo_uses_per_face_colors(self) -> None:
        """Verify albedo-only renders select each face's color across worlds and viewing sides."""
        for device in get_test_devices():
            model, camera, rays, poses, worlds, expected_srgb = self._cloth_color_scene(device)
            state = model.state()
            albedo = camera.allocate_image_albedo(4, 2, 1)
            for color_space in (newton.utils.ColorSpace.SRGB, newton.utils.ColorSpace.LINEAR):
                expected = expected_srgb
                if color_space == newton.utils.ColorSpace.LINEAR:
                    expected = np.apply_along_axis(newton.utils.color_srgb_to_linear, -1, expected)
                for textures in (False, True):
                    with self.subTest(device=device, color_space=color_space, textures=textures):
                        camera.update(
                            state,
                            poses,
                            rays,
                            world_indices=worlds,
                            albedo_image=albedo,
                            render_config=SensorCamera.RenderConfig(
                                enable_textures=textures,
                                output_color_space=color_space,
                                enable_backface_culling=False,
                            ),
                        )
                        np.testing.assert_allclose(self._unpack_rgb(albedo), expected * 255.0, atol=2)

            # Ordinary cloth still renders from the State buffer, without a camera-owned copy.
            self.assertEqual(camera._render_context._triangle_mesh.points.ptr, state.particle_q.ptr)

    def test_cloth_renders_triangle_colors_from_both_sides(self) -> None:
        """Verify two-sided depth, camera-facing normals, and per-face color under directional light."""
        for device in get_test_devices():
            model, camera, rays, poses, worlds, expected = self._cloth_color_scene(device)
            state = model.state()
            depth = camera.allocate_image_depth(4, 2, 1)
            albedo = camera.allocate_image_albedo(4, 2, 1)
            normal = camera.allocate_image_normal(4, 2, 1)
            color = camera.allocate_image_color(4, 2, 1)
            hdr = camera.allocate_image_color_hdr(4, 2, 1)
            with self.subTest(device=device, output="depth-only"):
                camera.update(
                    state,
                    poses,
                    rays,
                    world_indices=worlds,
                    depth_image=depth,
                    render_config=SensorCamera.RenderConfig(enable_backface_culling=False),
                )
                np.testing.assert_allclose(depth.numpy(), 2.0, atol=1e-5)

            for light_direction in (-1.0, 1.0):
                camera.create_default_light(enable_shadows=False, direction=wp.vec3(0.0, 0.0, light_direction))
                with self.subTest(device=device, light_direction=light_direction):
                    camera.update(
                        state,
                        poses,
                        rays,
                        world_indices=worlds,
                        albedo_image=albedo,
                        normal_image=normal,
                        color_image=color,
                        hdr_color_image=hdr,
                        render_config=SensorCamera.RenderConfig(
                            enable_ambient_lighting=False, enable_backface_culling=False
                        ),
                    )
                    np.testing.assert_allclose(self._unpack_rgb(albedo), expected * 255.0, atol=2)
                    expected_normals = np.zeros((4, 1, 2, 3), dtype=np.float32)
                    expected_normals[:2, :, :, 2] = 1.0
                    expected_normals[2:, :, :, 2] = -1.0
                    np.testing.assert_allclose(normal.numpy(), expected_normals, atol=1e-5)
                    lit = (expected_normals[..., 2:] * light_direction < 0.0).astype(np.float32)
                    np.testing.assert_allclose(self._unpack_rgb(color), expected * lit * 255.0, atol=2)
                    np.testing.assert_allclose(
                        hdr.numpy(),
                        np.apply_along_axis(newton.utils.color_srgb_to_linear, -1, expected) * lit,
                        atol=1e-5,
                    )

    def test_cloth_respects_backface_culling(self) -> None:
        """Honor default and explicit culling settings in both triangle intersection paths."""
        for device in get_test_devices():
            model, camera, rays, poses, worlds, _ = self._cloth_color_scene(device)
            state = model.state()
            depth = camera.allocate_image_depth(4, 2, 1)
            normal = camera.allocate_image_normal(4, 2, 1)
            for render_normals in (False, True):
                for culling in (None, False, True):
                    with self.subTest(device=device, render_normals=render_normals, culling=culling):
                        config = None if culling is None else SensorCamera.RenderConfig(enable_backface_culling=culling)
                        camera.update(
                            state,
                            poses,
                            rays,
                            world_indices=worlds,
                            depth_image=depth,
                            normal_image=normal if render_normals else None,
                            render_config=config,
                        )
                        expected_depth = np.full((4, 1, 2), 2.0)
                        if culling is not False:
                            expected_depth[2:] = 0.0
                        np.testing.assert_allclose(depth.numpy(), expected_depth, atol=1e-5)

    def test_texture_projection_modes_texture_uvless_shapes(self) -> None:
        """Verify cubic and triplanar projection texture UV-less shapes and differ.

        A checkerboard is projected onto a UV-less sphere; both projection modes
        must texture it, and they must produce distinct results on the curved
        surface.
        """
        width, height = 32, 32

        def render(mode: int) -> np.ndarray:
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            sphere_body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, -2.5), q=wp.quat_identity()))
            sphere = builder.add_shape_sphere(sphere_body, radius=1.2, color=(1.0, 1.0, 1.0))
            model = builder.finalize(device="cpu")
            camera = self._camera_with_model(model)
            camera.default_render_config = SensorCamera.RenderConfig(enable_textures=True, texture_projection_mode=mode)
            camera.assign_checkerboard_material(shape_indices=[sphere])
            state = model.state()
            rays = self._rays(width, height, math.radians(60.0))
            albedo = camera.allocate_image_albedo(model.world_count, width, height)
            camera.update(state, self._identity_transforms(model.world_count), rays, albedo_image=albedo)
            return albedo.numpy()

        cubic = render(SensorCamera.TextureProjectionMode.CUBIC)
        triplanar = render(SensorCamera.TextureProjectionMode.TRIPLANAR)

        # Both modes project the checkerboard onto the UV-less sphere (not flat white).
        self.assertGreater(len(np.unique(cubic)), 1)
        self.assertGreater(len(np.unique(triplanar)), 1)
        # The two projection modes produce distinct results on a curved surface.
        self.assertFalse(np.array_equal(cubic, triplanar))

    def test_in_memory_rgb_and_grayscale_textures(self) -> None:
        """Verify meshes with in-memory RGB ``(H, W, 3)`` or grayscale ``(H, W)`` textures render opaque.

        The textured mesh is a body variant selected after the camera is created, so the
        camera must sample textures that no shape held at construction.
        """
        width, height = 8, 8
        for name, texture, expected in (
            ("rgb", np.tile(np.array([200, 40, 10], dtype=np.uint8), (4, 4, 1)), (200, 40, 10)),
            ("gray", np.full((4, 4), 90, dtype=np.uint8), (90, 90, 90)),
        ):
            with self.subTest(texture=name):
                mesh = newton.Mesh(
                    np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32),
                    np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
                    uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32),
                    compute_inertia=False,
                    texture=texture,
                )
                untextured = newton.ModelBuilder(up_axis=newton.Axis.Z)
                untextured.add_shape_box(untextured.add_body(), hx=0.1, hy=0.1, hz=0.1)
                textured = newton.ModelBuilder(up_axis=newton.Axis.Z)
                textured.add_shape_mesh(textured.add_body(), mesh=mesh, color=(1.0, 1.0, 1.0))
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                builder.add_body_variants(builder.add_body(), [untextured, textured], initial=0)
                model = builder.finalize(device="cpu")
                camera = SensorCamera(model, default_render_config=SensorCamera.RenderConfig(enable_textures=True))
                model.select_body_variants(wp.array([1], dtype=wp.int32, device="cpu"))
                state = model.state()
                model.bvh_refit_shapes(state)
                above = np.array([[0.0, 0.0, 1.8, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
                albedo = camera.allocate_image_albedo(1, width, height)
                camera.update(
                    state,
                    wp.array(above, dtype=wp.transformf, device="cpu"),
                    self._rays(width, height, math.radians(60.0)),
                    albedo_image=albedo,
                )
                packed = int(albedo.numpy()[0, height // 2, width // 2])
                rgb = np.array([packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFF])
                np.testing.assert_allclose(rgb, expected, atol=2)

    def test_mesh_texture_transform_maps_uvs(self) -> None:
        """Verify ``Mesh.texture_transform`` is applied to mesh UVs, as in the viewers."""
        width, height = 16, 16
        # Red for u < 0.5 and green for u >= 0.5.
        texture = np.zeros((8, 16, 4), dtype=np.uint8)
        texture[..., 3] = 255
        texture[:, :8, 0] = 255
        texture[:, 8:, 1] = 255

        def albedo_at_u_quarter(texture_transform) -> np.ndarray:
            mesh = newton.Mesh(
                np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32),
                np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
                uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32),
                compute_inertia=False,
                texture=texture,
                texture_transform=texture_transform,
            )
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            builder.add_shape_mesh(-1, mesh=mesh, color=(1.0, 1.0, 1.0))
            model = builder.finalize(device="cpu")
            camera = SensorCamera(model, default_render_config=SensorCamera.RenderConfig(enable_textures=True))
            # The quad fills the view of a camera 1.8 m above it; pixel column 4 sees u = 0.25.
            above = np.array([[0.0, 0.0, 1.8, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
            albedo = camera.allocate_image_albedo(1, width, height)
            camera.update(
                model.state(),
                wp.array(above, dtype=wp.transformf, device="cpu"),
                self._rays(width, height, math.radians(60.0)),
                albedo_image=albedo,
            )
            packed = int(albedo.numpy()[0, height // 2, 4])
            return np.array([packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFF])

        identity = albedo_at_u_quarter(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
        shifted = albedo_at_u_quarter(((1.0, 0.0, 0.5), (0.0, 1.0, 0.0)))
        np.testing.assert_allclose(identity, (255, 0, 0), atol=2)
        np.testing.assert_allclose(shifted, (0, 255, 0), atol=2)

    def test_shape_texture_and_mesh_data_ids(self) -> None:
        """Verify each shape indexes the texture and the UVs and normals of its source.

        Shapes that share a source object share both ids. Sources that are equal but distinct
        objects share one texture and keep their own UVs and normals. A convex hull takes its
        source's texture but none of its UVs and normals. Ids number the data in shape order.
        """
        box = newton.Mesh.create_box(0.2, 0.2, 0.1, compute_inertia=False)
        uvs = np.asarray(box.uvs, dtype=np.float32)
        normals = np.asarray(box.normals, dtype=np.float32)
        red = np.full((4, 4, 4), (255, 0, 0, 255), dtype=np.uint8)
        green = np.full((8, 8, 4), (0, 255, 0, 255), dtype=np.uint8)

        textured = newton.Mesh(box.vertices, box.indices, uvs=uvs, texture=red, compute_inertia=False)
        twin = newton.Mesh(box.vertices, box.indices, uvs=uvs, texture=red.copy(), compute_inertia=False)
        untextured = newton.Mesh(box.vertices, box.indices, uvs=uvs * 0.5, normals=normals, compute_inertia=False)
        bare = newton.Mesh(box.vertices, box.indices, texture=green, compute_inertia=False)

        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        world.add_shape_sphere(-1, radius=0.1)
        world.add_shape_mesh(-1, mesh=textured)
        world.add_shape_mesh(-1, mesh=textured)
        world.add_shape_mesh(-1, mesh=twin)
        world.add_shape_convex_hull(-1, mesh=textured)
        world.add_shape_mesh(-1, mesh=untextured)
        world.add_shape_mesh(-1, mesh=bare)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, 2)
        builder.add_ground_plane()
        model = builder.finalize(device="cpu")

        context = SensorCamera(model)._render_context
        # Both worlds share the sources, so they share the ids; the ground plane comes last.
        np.testing.assert_array_equal(
            context._shape_texture_ids.numpy(), [-1, 0, 0, 0, 0, -1, 1, -1, 0, 0, 0, 0, -1, 1, -1]
        )
        np.testing.assert_array_equal(
            context._shape_mesh_data_ids.numpy(), [-1, 0, 0, 1, -1, 2, -1, -1, 0, 0, 1, -1, 2, -1, -1]
        )
        self.assertEqual(len(context._texture_data_source), 2)
        self.assertEqual(context._texture_data_source[0].texture.width, 4)
        self.assertEqual(context._texture_data_source[1].texture.width, 8)
        self.assertEqual(len(context._mesh_data_source), 3)
        np.testing.assert_array_equal(context._mesh_data_source[0].uvs.numpy(), uvs)
        self.assertIsNone(context._mesh_data_source[0].normals)
        np.testing.assert_array_equal(context._mesh_data_source[1].uvs.numpy(), uvs)
        self.assertIsNone(context._mesh_data_source[1].normals)
        self.assertNotEqual(context._mesh_data_source[0].uvs.ptr, context._mesh_data_source[1].uvs.ptr)
        np.testing.assert_array_equal(context._mesh_data_source[2].uvs.numpy(), uvs * 0.5)
        np.testing.assert_array_equal(context._mesh_data_source[2].normals.numpy(), normals)

        untextured_context = SensorCamera(model, load_textures=False)._render_context
        np.testing.assert_array_equal(untextured_context._shape_texture_ids.numpy(), [-1] * 15)
        np.testing.assert_array_equal(
            untextured_context._shape_mesh_data_ids.numpy(), [-1, 0, 0, 1, -1, 2, -1, -1, 0, 0, 1, -1, 2, -1, -1]
        )
        self.assertEqual(len(untextured_context._texture_data_source), 0)
        self.assertEqual(len(untextured_context._mesh_data_source), 3)

        # The same sources in the opposite order: the hull now precedes the mesh shapes of its
        # source, so it numbers the texture while the first mesh shape numbers the UVs.
        reverse = newton.ModelBuilder(up_axis=newton.Axis.Z)
        reverse.add_shape_mesh(-1, mesh=bare)
        reverse.add_shape_mesh(-1, mesh=untextured)
        reverse.add_shape_convex_hull(-1, mesh=textured)
        reverse.add_shape_mesh(-1, mesh=twin)
        reverse.add_shape_mesh(-1, mesh=textured)
        reverse.add_shape_mesh(-1, mesh=textured)
        reverse.add_shape_sphere(-1, radius=0.1)
        reverse_context = SensorCamera(reverse.finalize(device="cpu"))._render_context
        np.testing.assert_array_equal(reverse_context._shape_texture_ids.numpy(), [0, -1, 1, 1, 1, 1, -1])
        np.testing.assert_array_equal(reverse_context._shape_mesh_data_ids.numpy(), [-1, 0, -1, 1, 2, 2, -1])
        self.assertEqual(len(reverse_context._texture_data_source), 2)
        self.assertEqual(reverse_context._texture_data_source[0].texture.width, 8)
        self.assertEqual(reverse_context._texture_data_source[1].texture.width, 4)
        self.assertEqual(len(reverse_context._mesh_data_source), 3)
        np.testing.assert_array_equal(reverse_context._mesh_data_source[0].uvs.numpy(), uvs * 0.5)
        np.testing.assert_array_equal(reverse_context._mesh_data_source[0].normals.numpy(), normals)

    def test_variant_shape_texture_and_mesh_data_ids(self) -> None:
        """Verify variant shapes index the texture and mesh data tables that the shape rows index.

        Variant shapes are numbered after the shape rows: they reuse what the rows loaded and
        add the data that only an unselected variant uses.
        """
        box = newton.Mesh.create_box(0.2, 0.2, 0.1, compute_inertia=False)
        uvs = np.asarray(box.uvs, dtype=np.float32)
        red = np.full((4, 4, 4), (255, 0, 0, 255), dtype=np.uint8)
        green = np.full((8, 8, 4), (0, 255, 0, 255), dtype=np.uint8)
        textured = newton.Mesh(box.vertices, box.indices, uvs=uvs, texture=red, compute_inertia=False)
        untextured = newton.Mesh(box.vertices, box.indices, uvs=uvs * 0.5, compute_inertia=False)
        bare = newton.Mesh(box.vertices, box.indices, texture=green, compute_inertia=False)

        hull_variant = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body = hull_variant.add_body()
        hull_variant.add_shape_convex_hull(body, mesh=textured)
        hull_variant.add_shape_mesh(body, mesh=bare)
        mesh_variant = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body = mesh_variant.add_body()
        mesh_variant.add_shape_mesh(body, mesh=untextured)
        mesh_variant.add_shape_mesh(body, mesh=textured)

        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body = world.add_body()
        world.add_shape_mesh(body, mesh=untextured)
        world.add_body_variants(body, [hull_variant, mesh_variant])
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, 2)
        model = builder.finalize(device="cpu")
        # The worlds share one copy of the variants: the hull variant's shapes, then the mesh variant's.
        self.assertEqual(len(model._variant_shape_source), 4)
        self.assertIs(model._variant_shape_source[0], textured)
        self.assertIs(model._variant_shape_source[1], bare)
        self.assertIs(model._variant_shape_source[2], untextured)
        self.assertIs(model._variant_shape_source[3], textured)

        context = SensorCamera(model)._render_context
        # Per world: the fixed mesh, then two rows holding the hull variant.
        np.testing.assert_array_equal(context._shape_texture_ids.numpy(), [-1, 0, 1, -1, 0, 1])
        np.testing.assert_array_equal(context._shape_mesh_data_ids.numpy(), [0, -1, -1, 0, -1, -1])
        np.testing.assert_array_equal(context._variant_texture_ids.numpy(), [0, 1, -1, 0])
        np.testing.assert_array_equal(context._variant_mesh_data_ids.numpy(), [-1, -1, 0, 1])
        self.assertEqual(len(context._texture_data_source), 2)
        self.assertEqual(context._texture_data_source[0].texture.width, 4)
        self.assertEqual(context._texture_data_source[1].texture.width, 8)
        self.assertEqual(len(context._mesh_data_source), 2)
        np.testing.assert_array_equal(context._mesh_data_source[0].uvs.numpy(), uvs * 0.5)
        np.testing.assert_array_equal(context._mesh_data_source[1].uvs.numpy(), uvs)

    def test_update_uses_default_render_settings(self) -> None:
        """Verify update falls back to the default clear data and render config."""
        parameters = inspect.signature(SensorCamera.update).parameters
        self.assertIn("camera_transforms", parameters)
        self.assertIn("camera_rays", parameters)
        self.assertIn("world_indices", parameters)
        self.assertIn("clear_data", parameters)
        self.assertIn("render_config", parameters)
        self.assertNotIn("load_textures", parameters)
        self.assertNotIn("world_enabled", parameters)
        self.assertNotIn("model", parameters)

        width, height = 16, 12
        model = self._sphere_world_builder().finalize(device="cpu")
        # Defaults may also be provided at construction.
        camera = SensorCamera(
            model,
            default_clear_data=SensorCamera.ClearData(clear_depth=-2.0, clear_shape_index=123),
            default_render_config=SensorCamera.RenderConfig(max_distance=0.1),
            load_textures=False,
        )
        self.assertFalse(hasattr(camera, "load_textures"))

        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count

        depth = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")
        shape_index = wp.zeros((view_count, height, width), dtype=wp.uint32, device="cpu")

        # No per-call overrides: max_distance=0.1 misses the sphere, so the depth
        # and shape-index outputs take the default clear values.
        camera.update(
            state,
            self._identity_transforms(view_count),
            rays,
            depth_image=depth,
            shape_index_image=shape_index,
        )

        self.assertEqual(float(depth.numpy()[0, height // 2, width // 2]), -2.0)
        self.assertEqual(int(shape_index.numpy()[0, height // 2, width // 2]), 123)

    def test_update_overrides_default_render_settings(self) -> None:
        """Verify per-call clear_data and render_config override the defaults."""
        width, height = 16, 12
        model, camera = self._build_sphere_scene()
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count
        center = (0, height // 2, width // 2)

        # Defaults would clear to -7.0 and cull the sphere (max_distance=0.1)...
        camera.default_clear_data = SensorCamera.ClearData(clear_depth=-7.0)
        camera.default_render_config = SensorCamera.RenderConfig(max_distance=0.1)

        depth = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")
        # ...but the per-call overrides raise max_distance so the sphere is hit.
        camera.update(
            state,
            self._identity_transforms(view_count),
            rays,
            depth_image=depth,
            clear_data=SensorCamera.ClearData(clear_depth=-3.0),
            render_config=SensorCamera.RenderConfig(max_distance=1000.0),
        )
        self.assertGreater(float(depth.numpy()[center]), 0.0)

        # A miss with the override clear_data writes the override's clear value.
        depth.zero_()
        behind = np.tile(np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (view_count, 1))
        camera.update(
            state,
            wp.array(behind, dtype=wp.transformf, device="cpu"),
            rays,
            depth_image=depth,
            clear_data=SensorCamera.ClearData(clear_depth=-3.0),
            render_config=SensorCamera.RenderConfig(max_distance=1000.0),
        )
        self.assertEqual(float(depth.numpy()[center]), -3.0)

    def test_update_supports_all_render_orders_with_3d_outputs(self) -> None:
        """Verify SensorCamera renders every render order into 3-D outputs."""
        width, height = 16, 12

        for render_order in SensorCamera.RenderOrder:
            with self.subTest(render_order=render_order):
                model, camera = self._build_sphere_scene()
                state = model.state()
                rays = self._rays(width, height)
                camera.default_render_config = SensorCamera.RenderConfig(render_order=render_order)

                depth = wp.zeros((model.world_count, height, width), dtype=wp.float32, device="cpu")

                camera.update(state, self._identity_transforms(model.world_count), rays, depth_image=depth)

                self.assertGreater(float(depth.numpy()[0, height // 2, width // 2]), 0.0)

    def test_tiled_render_order_accepts_partial_tiles(self) -> None:
        """Verify tiled rendering matches view-priority output when tiles do not divide the image."""
        model, camera = self._build_sphere_scene()
        state = model.state()
        width, height = 17, 11
        rays = self._rays(width, height, fov=math.radians(20.0))
        transforms = self._identity_transforms(1)

        outputs = []
        for render_config in (
            SensorCamera.RenderConfig(render_order=SensorCamera.RenderOrder.VIEW_PRIORITY),
            SensorCamera.RenderConfig(render_order=SensorCamera.RenderOrder.TILED, tile_width=8, tile_height=5),
        ):
            color = camera.allocate_image_color(1, width, height)
            depth = camera.allocate_image_depth(1, width, height)
            camera.update(state, transforms, rays, color_image=color, depth_image=depth, render_config=render_config)
            outputs.append((color.numpy(), depth.numpy()))

        (reference_color, reference_depth), (tiled_color, tiled_depth) = outputs
        self.assertGreater(int(np.count_nonzero(reference_depth > 0.0)), 0)
        np.testing.assert_array_equal(tiled_color, reference_color)
        np.testing.assert_array_equal(tiled_depth, reference_depth)

    def test_renders_flat_heightfield_from_above(self) -> None:
        """Verify heightfield shapes are rendered and fill the view from above."""
        # Flat heightfield at z=1 spanning [-2, 2]^2.
        data = np.full((3, 3), 1.0, dtype=np.float32)
        heightfield = newton.Heightfield(data=data, nrow=3, ncol=3, hx=2.0, hy=2.0, min_z=1.0, max_z=1.0)
        res = 16
        for device in get_test_devices():
            with self.subTest(device=device):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                builder.add_shape_heightfield(heightfield=heightfield)
                model = builder.finalize(device=device)
                state = model.state()

                camera = SensorCamera(model)
                # 30-deg fov: the footprint half-extent at depth 4 is 4*tan(15deg)=1.07 < 2,
                # so the terrain fills the whole frame.
                rays = self._rays(res, res, fov=math.radians(30.0), device=device)
                # Camera 5 m above the origin with identity orientation looks straight down (-Z).
                transforms = wp.array(
                    [wp.transform(wp.vec3(0.0, 0.0, 5.0), wp.quat_identity())], dtype=wp.transformf, device=device
                )
                depth = camera.allocate_image_depth(1, res, res)
                camera.update(state, transforms, rays, depth_image=depth)

                d = depth.numpy()[0]
                hit = int(np.count_nonzero(d > 0.0))
                # The surface sits at min_z, so a bottom cap coplanar with it would make rays miss (issue #4452).
                self.assertEqual(hit, res * res, msg=f"heightfield should fill the view; only {hit}/{res * res} hit")
                # Every ray sees the flat surface at z=1 from z=5: depth ~4, up to ~4.25 toward the frame edges.
                self.assertGreater(float(d.min()), 3.9)
                self.assertLess(float(d.max()), 4.4)
                self.assertAlmostEqual(float(d[res // 2, res // 2]), 4.0, delta=0.05)

    def test_multiworld_particles_render_consistently(self) -> None:
        """Verify particle depth is identical across translated worlds.

        Catches incorrect per-world particle BVH index mapping, which renders
        wrong depth and, on CUDA, can cause illegal memory accesses.
        """
        world_count, spacing = 4, 10.0
        width, height = 32, 24
        radius = 0.04
        blueprint = newton.ModelBuilder(up_axis=newton.Axis.Z)
        blueprint.default_particle_radius = radius
        blueprint.add_particle_grid(
            pos=wp.vec3(-0.4, -0.4, 0.1),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=8,
            dim_y=8,
            dim_z=2,
            cell_x=0.1,
            cell_y=0.1,
            cell_z=0.1,
            mass=0.0,
            jitter=0.0,
            radius_mean=radius,
            radius_std=0.0,
        )
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for world_id in range(world_count):
            builder.add_world(blueprint, xform=wp.transform(wp.vec3(world_id * spacing, 0.0, 0.0), wp.quat_identity()))

        for device in get_test_devices():
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                camera = SensorCamera(model, default_render_config=SensorCamera.RenderConfig(max_distance=10.0))
                rays = self._rays(width, height, fov=math.radians(60.0), device=device)
                # One camera per world, placed above that world's particle block.
                transforms = wp.array(
                    [wp.transform(wp.vec3(w * spacing, 0.0, 3.0), wp.quat_identity()) for w in range(world_count)],
                    dtype=wp.transformf,
                    device=device,
                )
                depth = camera.allocate_image_depth(world_count, width, height)
                camera.update(model.state(), transforms, rays, depth_image=depth)

                depth_np = depth.numpy()
                self.assertGreater(int(np.count_nonzero(depth_np[0] > 0.0)), 0)
                for w in range(1, world_count):
                    # Agreement up to fp32 differences introduced by the world translations.
                    np.testing.assert_allclose(depth_np[w], depth_np[0], rtol=0.0, atol=1e-4)

    def test_render_config_toggles_particles_beside_cloth(self) -> None:
        """Verify ``enable_particles`` hides standalone particles but keeps cloth rendered as triangles."""
        from newton._src.render.raytrace import (  # noqa: PLC0415
            PARTICLES_SHAPE_ID,
            TRIANGLE_MESH_SHAPE_ID,
        )

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_cloth_grid(
            pos=wp.vec3(2.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1,
            fix_top=True,
        )
        builder.add_particle(pos=wp.vec3(0.0, 0.0, -2.0), vel=wp.vec3(0.0), mass=1.0, radius=0.25)
        model = builder.finalize(device="cpu")
        state = model.state()
        camera = SensorCamera(model)
        rays = self._rays(1, 1, fov=math.radians(30.0))
        cloth_vertex = model.particle_q.numpy()[0]
        cloth_transforms = wp.array(
            [wp.transform(wp.vec3(*cloth_vertex[:2], cloth_vertex[2] + 0.5), wp.quat_identity())],
            dtype=wp.transformf,
            device="cpu",
        )

        def render(transforms, **config):
            depth = camera.allocate_image_depth(1, 1, 1)
            shape_index = camera.allocate_image_shape_index(1, 1, 1)
            camera.update(
                state,
                transforms,
                rays,
                depth_image=depth,
                shape_index_image=shape_index,
                render_config=SensorCamera.RenderConfig(max_distance=10.0, **config),
            )
            return float(depth.numpy()[0, 0, 0]), int(shape_index.numpy()[0, 0, 0])

        self.assertEqual(render(self._identity_transforms(1), enable_particles=False)[0], 0.0)
        depth, shape_index = render(self._identity_transforms(1), enable_particles=True)
        self.assertGreater(depth, 0.0)
        self.assertEqual(shape_index, int(PARTICLES_SHAPE_ID))
        depth, shape_index = render(cloth_transforms, enable_particles=True, enable_backface_culling=False)
        self.assertGreater(depth, 0.0)
        self.assertEqual(shape_index, int(TRIANGLE_MESH_SHAPE_ID))

    def test_volume_deformable_renders_surface_not_particles(self) -> None:
        """Verify a volume deformable renders its surface triangles instead of its particles."""
        from newton._src.render.raytrace import TRIANGLE_MESH_SHAPE_ID  # noqa: PLC0415

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_soft_grid(
            pos=wp.vec3(-0.1, -0.1, -2.1),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2,
            dim_y=2,
            dim_z=2,
            cell_x=0.1,
            cell_y=0.1,
            cell_z=0.1,
            density=1000.0,
            k_mu=1.0,
            k_lambda=1.0,
            k_damp=0.0,
            particle_radius=0.25,
        )
        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        depth = camera.allocate_image_depth(1, 1, 1)
        shape_index = camera.allocate_image_shape_index(1, 1, 1)
        camera.update(
            model.state(),
            self._identity_transforms(1),
            self._rays(1, 1, fov=math.radians(30.0)),
            depth_image=depth,
            shape_index_image=shape_index,
            render_config=SensorCamera.RenderConfig(
                enable_backface_culling=False, enable_particles=True, max_distance=10.0
            ),
        )

        self.assertGreater(float(depth.numpy()[0, 0, 0]), 0.0)
        self.assertEqual(int(shape_index.numpy()[0, 0, 0]), int(TRIANGLE_MESH_SHAPE_ID))

    def test_multiple_sensor_cameras_render_same_model(self) -> None:
        """Verify multiple independent SensorCamera instances can render the same model."""
        width, height = 8, 6
        model = self._sphere_world_builder().finalize(device="cpu")
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count

        depth_a = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")
        depth_b = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")

        # Each camera owns its own private render context for the same model.
        camera_a = self._camera_with_model(model)
        camera_b = self._camera_with_model(model)

        camera_a.update(state, self._identity_transforms(view_count), rays, depth_image=depth_a)
        camera_b.update(state, self._identity_transforms(view_count), rays, depth_image=depth_b)

        self.assertGreater(float(depth_a.numpy()[0, height // 2, width // 2]), 0.0)
        self.assertGreater(float(depth_b.numpy()[0, height // 2, width // 2]), 0.0)

    # --- Rendering output channels ---

    @staticmethod
    def _shaded_sphere_model(color: tuple[float, float, float] = (0.5, 0.5, 0.5)) -> newton.Model:
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, -2.0), q=wp.quat_identity()))
        builder.add_shape_sphere(body, radius=1.0, color=color)
        return builder.finalize(device="cpu")

    def _render_color_and_hdr(self, output_color_space) -> tuple[np.ndarray, np.ndarray]:
        width, height = 4, 4
        model = self._shaded_sphere_model()
        camera = self._camera_with_model(model)
        camera.default_render_config = SensorCamera.RenderConfig(output_color_space=output_color_space)
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count
        color = camera.allocate_image_color(view_count, width, height)
        hdr = camera.allocate_image_color_hdr(view_count, width, height)
        camera.update(state, self._identity_transforms(view_count), rays, color_image=color, hdr_color_image=hdr)
        return np.asarray(color.numpy(), dtype=np.uint32), np.asarray(hdr.numpy(), dtype=np.float32)

    def test_render_hdr_color_output(self) -> None:
        """Verify SensorCamera produces a finite, non-zero HDR color channel."""
        color, hdr = self._render_color_and_hdr(newton.utils.ColorSpace.SRGB)
        self.assertEqual(color.shape, (1, 4, 4))
        self.assertEqual(hdr.shape, (1, 4, 4, 3))
        self.assertEqual(color.dtype, np.uint32)
        self.assertEqual(hdr.dtype, np.float32)
        self.assertTrue(np.isfinite(hdr).all())
        self.assertGreater(hdr.max(), 0.0)

    def test_hdr_color_matches_srgb_packed_color(self) -> None:
        """Verify packed color is the sRGB encoding of the HDR color for SRGB output."""
        color, hdr = self._render_color_and_hdr(newton.utils.ColorSpace.SRGB)
        clipped = np.clip(hdr, 0.0, 1.0)
        expected = np.where(clipped <= 0.0031308, clipped * 12.92, 1.055 * np.power(clipped, 1.0 / 2.4) - 0.055)
        packed = color.view(np.uint8).reshape(*color.shape, 4)[..., :3].astype(np.float32) / 255.0
        np.testing.assert_allclose(expected, packed, atol=1.0 / 255.0)

    def test_hdr_color_matches_linear_packed_color(self) -> None:
        """Verify packed color equals the clipped HDR color for LINEAR output."""
        color, hdr = self._render_color_and_hdr(newton.utils.ColorSpace.LINEAR)
        packed = color.view(np.uint8).reshape(*color.shape, 4)[..., :3].astype(np.float32) / 255.0
        np.testing.assert_allclose(np.clip(hdr, 0.0, 1.0), packed, atol=1.0 / 255.0)

    def test_albedo_output_follows_output_color_space(self) -> None:
        """Verify albedo packing honors the render-config output color space."""
        width, height = 8, 8
        model = self._shaded_sphere_model(color=(0.25, 0.5, 0.75))

        def render_albedo(space) -> np.ndarray:
            camera = self._camera_with_model(model)
            camera.default_render_config = SensorCamera.RenderConfig(output_color_space=space)
            state = model.state()
            rays = self._rays(width, height)
            albedo = camera.allocate_image_albedo(model.world_count, width, height)
            camera.update(state, self._identity_transforms(model.world_count), rays, albedo_image=albedo)
            return albedo.numpy()

        srgb = render_albedo(newton.utils.ColorSpace.SRGB)
        linear = render_albedo(newton.utils.ColorSpace.LINEAR)
        self.assertFalse(np.array_equal(srgb, linear))

    def test_render_forward_depth_output(self) -> None:
        """Verify forward-depth is positive and never exceeds ray-hit distance."""
        width, height = 16, 12
        model, camera = self._build_sphere_scene()
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count
        depth = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")
        forward = wp.zeros((view_count, height, width), dtype=wp.float32, device="cpu")
        camera.update(
            state, self._identity_transforms(view_count), rays, depth_image=depth, forward_depth_image=forward
        )
        center = (0, height // 2, width // 2)
        fwd = float(forward.numpy()[center])
        ray = float(depth.numpy()[center])
        self.assertGreater(fwd, 0.0)
        self.assertLessEqual(fwd, ray + 1.0e-4)

    # --- Utils to_rgba / flatten helpers (ported; new 3-D Utils) ---

    def test_forward_depth_uses_camera_origin(self) -> None:
        """Measure custom-ray hits from the camera plane with a rotated camera."""
        pose = wp.transform(wp.vec3(3.0, -2.0, 1.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.7))
        for device in get_test_devices():
            with self.subTest(device=device):
                builder = newton.ModelBuilder()
                builder.add_shape_box(
                    -1,
                    xform=pose * wp.transform(wp.vec3(0.0, 0.0, -5.0), wp.quat_identity()),
                    hx=2.0,
                    hy=2.0,
                    hz=1.0,
                )
                model = builder.finalize(device=device)
                camera = SensorCamera(model)
                transforms = wp.array([pose], dtype=wp.transformf, device=device)
                rays_np = np.zeros((1, 3, 1, 2, 3), dtype=np.float32)
                # Pixel 0 uses a zero origin. Pixel 1 has lateral and forward
                # offsets but still hits the camera-relative plane at 4 m.
                rays_np[..., 1, 2] = -1.0
                rays_np[0, 1, 0, 0] = (0.25, 0.1, -1.0)
                rays_np[0, 2, 0, 0] = (0.0, 0.0, -1.0)
                rays_np[0, 2, 0, 1, 2] = 1.0
                rays = wp.array(rays_np, dtype=wp.vec3f, device=device)
                depth = camera.allocate_image_depth(1, 3, 1)
                forward = camera.allocate_image_depth(1, 3, 1)
                camera.update(
                    model.state(),
                    transforms,
                    rays,
                    depth_image=depth,
                    forward_depth_image=forward,
                    clear_data=SensorCamera.ClearData(clear_depth=-7.0),
                )
                np.testing.assert_allclose(forward.numpy(), [[[4.0, 4.0, -7.0]]], atol=1.0e-5)
                np.testing.assert_allclose(depth.numpy(), [[[4.0, 3.0, -7.0]]], atol=1.0e-5)
                converted = SensorCamera.Utils.convert_ray_depth_to_forward_depth(depth, transforms, rays)
                np.testing.assert_allclose(converted.numpy(), forward.numpy(), atol=1.0e-5)

    def test_forward_depth_conversion_preserves_invalid_depth(self) -> None:
        """Preserve zero and negative depth sentinels with custom ray origins."""
        for device in get_test_devices():
            with self.subTest(device=device):
                rays_np = np.zeros((1, 3, 1, 2, 3), dtype=np.float32)
                rays_np[..., 0, 2] = -1.0
                rays_np[..., 1, 2] = -1.0
                rays = wp.array(rays_np, dtype=wp.vec3f, device=device)
                depth = wp.array([[[3.0, 0.0, -7.0]]], dtype=wp.float32, device=device)
                forward = SensorCamera.Utils.convert_ray_depth_to_forward_depth(
                    depth, self._identity_transforms(1, device=device), rays
                )
                np.testing.assert_allclose(forward.numpy(), [[[4.0, 0.0, -7.0]]], atol=1.0e-5)

    def test_utils_to_rgba_helpers_produce_canonical_outputs(self) -> None:
        """Verify the Utils to_rgba helpers return ``(view, H, W, 4)`` uint8 arrays."""
        width, height = 8, 6
        model, camera = self._build_sphere_scene()
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count
        color = camera.allocate_image_color(view_count, width, height)
        depth = camera.allocate_image_depth(view_count, width, height)
        normal = camera.allocate_image_normal(view_count, width, height)
        shape_index = camera.allocate_image_shape_index(view_count, width, height)
        camera.update(
            state,
            self._identity_transforms(view_count),
            rays,
            color_image=color,
            depth_image=depth,
            normal_image=normal,
            shape_index_image=shape_index,
        )

        for rgba in (
            SensorCamera.Utils.to_rgba_from_color(color),
            SensorCamera.Utils.to_rgba_from_depth(depth, depth_range=(0.0, 10.0)),
            SensorCamera.Utils.to_rgba_from_normal(normal),
            SensorCamera.Utils.to_rgba_from_shape_index(shape_index),
        ):
            self.assertEqual(rgba.shape, (view_count, height, width, 4))
            self.assertEqual(rgba.dtype, wp.uint8)

    def test_utils_postprocessing_helpers(self) -> None:
        """Verify forward-depth conversion, normal/depth flatten, palette colorize, and depth-range branches."""
        width, height, views_per_row = 6, 4, 2
        model, camera = self._build_sphere_scene(world_count=4)
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count
        camera_transforms = self._identity_transforms(view_count)
        depth = camera.allocate_image_depth(view_count, width, height)
        normal = camera.allocate_image_normal(view_count, width, height)
        shape_index = camera.allocate_image_shape_index(view_count, width, height)
        camera.update(
            state, camera_transforms, rays, depth_image=depth, normal_image=normal, shape_index_image=shape_index
        )

        center = (0, height // 2, width // 2)
        self.assertGreater(float(depth.numpy()[center]), 0.0)

        # Ray-distance depth -> forward (planar) depth; must not exceed ray depth.
        forward = SensorCamera.Utils.convert_ray_depth_to_forward_depth(depth, camera_transforms, rays)
        self.assertEqual(forward.shape, depth.shape)
        self.assertEqual(forward.dtype, wp.float32)
        self.assertLessEqual(float(forward.numpy()[center]), float(depth.numpy()[center]) + 1.0e-4)

        # Flatten normal/depth into one tiled (rows*H, cols*W, 4) grid buffer.
        views_per_col = -(-view_count // views_per_row)
        for flat in (
            SensorCamera.Utils.flatten_normal_image_to_rgba(normal, views_per_row=views_per_row),
            SensorCamera.Utils.flatten_depth_image_to_rgba(depth, views_per_row=views_per_row),
        ):
            self.assertEqual(flat.shape, (views_per_col * height, views_per_row * width, 4))
            self.assertEqual(flat.dtype, wp.uint8)

        # Shape-index colorized via a caller palette (out-of-range indices -> black).
        palette = wp.array(np.array([[10, 20, 30]], dtype=np.uint8), dtype=wp.uint8, device="cpu")
        colored = SensorCamera.Utils.to_rgba_from_shape_index(shape_index, colors=palette)
        self.assertEqual(colored.shape, (view_count, height, width, 4))

        # Exercise automatic ranges and host-side validation using the same CPU image.
        auto = SensorCamera.Utils.to_rgba_from_depth(depth)
        self.assertEqual(auto.shape, (view_count, height, width, 4))
        invalid_ranges = [
            ((1.0,), "exactly two"),
            ((1.0, 1.0), "near < far"),
            ((0.0, math.inf), "finite"),
            (wp.zeros((1, 2), dtype=wp.float32, device="cpu"), "shape"),
            (wp.array([0.0, 2.0], dtype=wp.float64, device="cpu"), "dtype"),
        ]
        cuda_device = next((d for d in get_test_devices() if d.is_cuda), None)
        if cuda_device is not None:
            invalid_ranges.append((wp.array([0.0, 2.0], dtype=wp.float32, device=cuda_device), "device"))
        for helper in (SensorCamera.Utils.to_rgba_from_depth, SensorCamera.Utils.flatten_depth_image_to_rgba):
            for depth_range, message in invalid_ranges:
                with self.subTest(helper=helper.__name__, message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        helper(depth, depth_range=depth_range)

    def test_utils_depth_helpers_clamp_ranges(self) -> None:
        """Match tuple and array ranges, endpoint clamping, and miss colors across layouts."""
        values = np.array([[[0.0, 0.5, 1.0], [2.0, 3.0, 4.0]], [[4.0, 3.0, 2.0], [1.0, 0.5, 0.0]]], dtype=np.float32)
        gray = np.array([[[0, 255, 255], [152, 50, 50]], [[50, 50, 152], [255, 255, 0]]], dtype=np.uint8)
        expected = np.full((*values.shape, 4), 255, dtype=np.uint8)
        expected[..., :3] = gray[..., None]
        expected_tiled = np.concatenate(list(expected), axis=1)
        for device in get_test_devices():
            depth = wp.array(values, dtype=wp.float32, device=device)
            for depth_range in ((1.0, 3.0), wp.array([1.0, 3.0], dtype=wp.float32, device=device)):
                with self.subTest(device=device, range_type=type(depth_range).__name__):
                    rgba = SensorCamera.Utils.to_rgba_from_depth(depth, depth_range=depth_range)
                    tiled = SensorCamera.Utils.flatten_depth_image_to_rgba(
                        depth, depth_range=depth_range, views_per_row=2
                    )
                    np.testing.assert_array_equal(rgba.numpy(), expected)
                    np.testing.assert_array_equal(tiled.numpy(), expected_tiled)

    def test_utils_depth_helpers_capture_array_ranges(self) -> None:
        """Reuse device-resident ranges and output buffers during CUDA graph replay."""
        devices = [d for d in get_test_devices() if wp.get_device(d).is_cuda]
        if not devices:
            self.skipTest("Requires CUDA graph capture")
        for device in devices:
            depth = wp.array([[[1.0, 2.0]]], dtype=wp.float32, device=device)
            depth_range = wp.array([0.0, 4.0], dtype=wp.float32, device=device)
            rgba = SensorCamera.Utils.to_rgba_from_depth(depth, depth_range=depth_range)
            tiled = SensorCamera.Utils.flatten_depth_image_to_rgba(depth, depth_range=depth_range)
            with wp.ScopedCapture(device=device) as capture:
                SensorCamera.Utils.to_rgba_from_depth(depth, depth_range=depth_range, out_buffer=rgba)
                SensorCamera.Utils.flatten_depth_image_to_rgba(depth, depth_range=depth_range, out_buffer=tiled)
            depth_range.assign([0.0, 8.0])
            wp.capture_launch(capture.graph)
            expected = np.array([[[[229, 229, 229, 255], [203, 203, 203, 255]]]], dtype=np.uint8)
            np.testing.assert_array_equal(rgba.numpy(), expected)
            np.testing.assert_array_equal(tiled.numpy(), expected[0])

    def test_utils_shape_index_hash_colors_differ_by_index(self) -> None:
        """Verify the shape-index hash palette maps two distinct valid indices to distinct colors."""
        # One view, one row, two pixels holding shape indices 0 and 1.
        shape_index = wp.array(np.array([[[0, 1]]], dtype=np.uint32), dtype=wp.uint32, device="cpu")
        rgba = SensorCamera.Utils.to_rgba_from_shape_index(shape_index).numpy()
        color_0 = tuple(int(c) for c in rgba[0, 0, 0, :3])
        color_1 = tuple(int(c) for c in rgba[0, 0, 1, :3])
        self.assertNotEqual(color_0, color_1)

    def test_utils_flatten_rejects_views_per_row_below_one(self) -> None:
        """Verify the flatten helpers reject a non-positive ``views_per_row``."""
        width, height = 4, 3
        model, camera = self._build_sphere_scene()
        state = model.state()
        rays = self._rays(width, height)
        view_count = model.world_count
        color = camera.allocate_image_color(view_count, width, height)
        camera.update(state, self._identity_transforms(view_count), rays, color_image=color)
        with self.assertRaisesRegex(ValueError, "views_per_row"):
            SensorCamera.Utils.flatten_color_image_to_rgba(color, views_per_row=0)

    @staticmethod
    def _gaussian(color_space, positions, opacities, sh_coeffs, scale=0.5, **kwargs):
        return newton.Gaussian(
            positions=np.asarray(positions, dtype=np.float32),
            scales=np.full((len(positions), 3), scale, dtype=np.float32),
            opacities=np.asarray(opacities, dtype=np.float32),
            sh_coeffs=np.asarray(sh_coeffs, dtype=np.float32),
            sh_color_space=color_space,
            **kwargs,
        )

    def _render_pixel(self, builder, *, rays=None, render_config=None, clear_data=None):
        """Render world 0 into one pixel and return its HDR color, depth, and packed color."""
        model = builder.finalize(device="cpu")
        camera = SensorCamera(model)
        hdr = camera.allocate_image_color_hdr(1, 1, 1)
        depth = camera.allocate_image_depth(1, 1, 1)
        color = camera.allocate_image_color(1, 1, 1)
        camera.update(
            model.state(),
            self._identity_transforms(1),
            self._rays(1, 1) if rays is None else rays,
            hdr_color_image=hdr,
            depth_image=depth,
            color_image=color,
            render_config=render_config,
            clear_data=clear_data,
        )
        return hdr.numpy().reshape(3), float(depth.numpy().reshape(-1)[0]), int(color.numpy().reshape(-1)[0])

    def _render_gaussians(self, color_space, positions, opacities, sh_coeffs, **kwargs):
        builder = newton.ModelBuilder()
        builder.add_shape_gaussian(body=-1, gaussian=self._gaussian(color_space, positions, opacities, sh_coeffs))
        return self._render_pixel(builder, **kwargs)

    def test_shape_wins_over_particle_at_equal_depth(self):
        """Report the rigid shape when a particle is hit at the same distance, with and without splats."""
        for with_splat in (False, True):
            with self.subTest(with_splat=with_splat):
                builder = newton.ModelBuilder()
                builder.add_particle(pos=wp.vec3(0.0, 0.0, -2.0), vel=wp.vec3(0.0), mass=1.0, radius=0.5)
                shape = builder.add_shape_sphere(
                    -1, xform=wp.transform((0.0, 0.0, -2.0), wp.quat_identity()), radius=0.5
                )
                if with_splat:
                    gaussian = self._gaussian(
                        newton.utils.ColorSpace.LINEAR, [[0.0, 0.0, -1.0]], [0.25], [[0.0, 0.0, 0.0]]
                    )
                    builder.add_shape_gaussian(body=-1, gaussian=gaussian)
                model = builder.finalize(device="cpu")
                camera = SensorCamera(model)
                shape_index = camera.allocate_image_shape_index(1, 1, 1)
                camera.update(
                    model.state(), self._identity_transforms(1), self._rays(1, 1), shape_index_image=shape_index
                )
                self.assertEqual(int(shape_index.numpy().reshape(-1)[0]), shape)

    def test_gaussian_radiance_is_clamped_and_srgb_decoded(self):
        """Clamp negative Gaussian radiance in both color spaces and decode only sRGB radiance to linear light."""
        # Radiance (clamped to 0, 0.5, SH_C0 * 4 + 0.5) with the first two channels checked exactly.
        bright = SH_C0 * 4.0 + 0.5
        for color_space, expected in (
            (newton.utils.ColorSpace.SRGB, [0.0, 0.21404114, newton.utils.color_srgb_to_linear([bright] * 3)[0]]),
            (newton.utils.ColorSpace.LINEAR, [0.0, 0.5, bright]),
        ):
            with self.subTest(color_space=color_space):
                color, _, _ = self._render_gaussians(color_space, [[0.0, 0.0, -2.0]], [1.0], [[-4.0, 0.0, 4.0]])
                np.testing.assert_allclose(color, expected, atol=1e-4)

    def test_gaussian_color_depends_on_view_direction(self):
        """Evaluate every stored SH band toward the splat's center in the asset's rotated, scaled frame."""
        rng = np.random.default_rng(7)
        coefficients = rng.uniform(-0.2, 0.2, (16, 3)).astype(np.float32)
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.8)
        position = wp.vec3(0.0, 0.0, -2.0)
        toward_splat = wp.normalize(wp.quat_rotate_inv(rotation, position))
        x, y, z = (float(v) for v in toward_splat)
        theta, phi = math.acos(z), math.atan2(y, x)
        c, s = math.cos(theta), math.sin(theta)
        legendre = {
            (0, 0): 1.0,
            (1, 0): c,
            (1, 1): -s,
            (2, 0): (3.0 * c * c - 1.0) / 2.0,
            (2, 1): -3.0 * c * s,
            (2, 2): 3.0 * s * s,
            (3, 0): (5.0 * c**3 - 3.0 * c) / 2.0,
            (3, 1): -1.5 * (5.0 * c * c - 1.0) * s,
            (3, 2): 15.0 * c * s * s,
            (3, 3): -15.0 * s**3,
        }
        basis = []
        for band in range(4):
            for order in range(-band, band + 1):
                m = abs(order)
                norm = math.sqrt((2 * band + 1) / (4 * math.pi) * math.factorial(band - m) / math.factorial(band + m))
                angular = 1.0 if m == 0 else math.sqrt(2.0) * (math.cos if order > 0 else math.sin)(m * phi)
                basis.append(norm * angular * legendre[band, m])

        full_degree = self._gaussian(newton.utils.ColorSpace.LINEAR, [[0.0, 0.0, 5.0]], [1.0], [coefficients.flatten()])
        for degree in range(4):
            for sh_degree in (None, 0):
                with self.subTest(degree=degree, sh_degree=sh_degree):
                    count = (degree + 1) ** 2
                    used = count if sh_degree is None else 1
                    gaussian = self._gaussian(
                        newton.utils.ColorSpace.LINEAR,
                        [[0.0, 0.0, 0.0]],
                        [1.0],
                        [coefficients[:count].flatten()],
                        sh_degree=sh_degree,
                    )
                    builder = newton.ModelBuilder()
                    builder.add_shape_gaussian(
                        body=-1, xform=wp.transform(position, rotation), scale=(0.5, 0.5, 0.5), gaussian=gaussian
                    )
                    builder.add_shape_gaussian(body=-1, gaussian=full_degree)
                    color, _, _ = self._render_pixel(builder)
                    expected = 0.5 + np.asarray(basis[:used]) @ coefficients[:used]
                    np.testing.assert_allclose(color, expected, atol=1e-5)

    def test_gaussian_color_ignores_near_clip(self):
        """Keep the view-dependent color of a visible splat when the near clip plane moves toward it."""
        coefficients = np.random.default_rng(7).uniform(-0.2, 0.2, (1, 48)).astype(np.float32)
        gaussian = self._gaussian(newton.utils.ColorSpace.LINEAR, [[0.3, 0.1, -2.0]], [1.0], coefficients)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_camera(-1, fov=math.radians(45.0), label="pinhole")
        builder.add_shape_gaussian(body=-1, gaussian=gaussian)
        model = builder.finalize(device="cpu")

        def render(near):
            camera = SensorCamera(model, cameras="pinhole", width=1, height=1, clipping_range=(near, 10.0))
            color = camera.allocate_image_color_hdr()
            camera.update(model.state(), hdr_color_image=color)
            return color.numpy().reshape(3)

        unclipped = render(0.0)
        self.assertGreater(unclipped.min(), 0.05)
        np.testing.assert_allclose(render(1.2), unclipped, atol=1e-5)

    def test_gaussian_srgb_overlapping_splats_blend_in_encoded_space(self):
        """Blend overlapping sRGB splats in encoded space and decode the result once."""
        # Two coincident-axis splats with alpha 0.5 each: the near one (0.8) is blended over the far one (0.2).
        sh = [[(0.8 - 0.5) / SH_C0] * 3, [(0.2 - 0.5) / SH_C0] * 3]
        color, _, packed = self._render_gaussians(
            newton.utils.ColorSpace.SRGB,
            [[0.0, 0.0, -2.0], [0.0, 0.0, -3.0]],
            [0.5, 0.5],
            sh,
            clear_data=SensorCamera.ClearData(clear_color=0x00FFFFFF),
        )
        # 3DGS assets are trained by blending display-encoded colors, so the blend happens in sRGB and the
        # result is decoded once: decode(0.8 * 0.5 + 0.2 * 0.25).
        expected = newton.utils.color_srgb_to_linear([0.45] * 3)[0]
        per_splat_decode = (
            newton.utils.color_srgb_to_linear([0.8] * 3)[0] * 0.5
            + newton.utils.color_srgb_to_linear([0.2] * 3)[0] * 0.25
        )
        self.assertGreater(abs(expected - per_splat_decode), 0.05)
        np.testing.assert_allclose(color, [expected] * 3, atol=1e-4)
        np.testing.assert_allclose([(packed >> shift) & 0xFF for shift in (0, 8, 16)], [0.7 * 255.0] * 3, atol=1)

    def test_gaussian_assets_composite_front_to_back(self):
        """Blend Gaussian assets, including instances of one asset, in one depth order and one color space."""
        linear, srgb = newton.utils.ColorSpace.LINEAR, newton.utils.ColorSpace.SRGB
        red = [0.5 / SH_C0, -0.5 / SH_C0, -0.5 / SH_C0]
        blue = [-0.5 / SH_C0, -0.5 / SH_C0, 0.0]
        builder = newton.ModelBuilder()
        builder.add_shape_gaussian(body=-1, gaussian=self._gaussian(linear, [[0.0, 0.0, -2.0]], [0.05], [red]))
        builder.add_shape_gaussian(body=-1, gaussian=self._gaussian(srgb, [[0.0, 0.0, -3.0]], [1.0], [blue]))
        hdr, depth, _ = self._render_pixel(builder)
        np.testing.assert_allclose(hdr, newton.utils.color_srgb_to_linear([0.05, 0.0, 0.95 * 0.5]), atol=1e-4)
        self.assertAlmostEqual(depth, 3.0, places=4)

        white = [0.5 / SH_C0] * 3
        instanced = self._gaussian(linear, [[0.0, 0.0, 0.0]], [0.25], [white])
        builder = newton.ModelBuilder()
        for z in (-2.0, -6.0, -7.0, -8.0):
            builder.add_shape_gaussian(body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, z)), gaussian=instanced)
        pair = self._gaussian(linear, [[0.0, 0.0, -3.0], [0.0, 0.0, -4.0]], [0.25, 0.25], [white, white])
        builder.add_shape_gaussian(body=-1, gaussian=pair)
        hdr, depth, _ = self._render_pixel(builder)
        np.testing.assert_allclose(hdr, [1.0 - 0.75**6] * 3, atol=1e-4)
        self.assertAlmostEqual(depth, 4.0, places=4)

    def test_gaussian_blend_space_is_per_world(self):
        """Blend a world's linear splats in linear light unless that world can see an sRGB asset."""
        white = [[0.5 / SH_C0] * 3]
        linear = self._gaussian(newton.utils.ColorSpace.LINEAR, [[0.0, 0.0, -2.0]], [0.5], white)
        srgb = self._gaussian(newton.utils.ColorSpace.SRGB, [[0.0, 0.0, 5.0]], [0.5], white)
        encoded = newton.utils.color_srgb_to_linear([0.5] * 3)[0]
        no_global = SensorCamera.RenderConfig(enable_global_world=False)
        for srgb_world, config, expected in (
            (1, None, 0.5),
            (0, None, encoded),
            (-1, None, encoded),
            (-1, no_global, 0.5),
        ):
            with self.subTest(srgb_world=srgb_world, config=config):
                builder = newton.ModelBuilder()
                if srgb_world == -1:
                    builder.add_shape_gaussian(body=-1, gaussian=srgb)
                for world in range(2):
                    builder.begin_world()
                    builder.add_shape_gaussian(body=-1, gaussian=linear)
                    if world == srgb_world:
                        builder.add_shape_gaussian(body=-1, gaussian=srgb)
                    builder.end_world()
                hdr, _, _ = self._render_pixel(builder, render_config=config)
                np.testing.assert_allclose(hdr, [expected] * 3, atol=1e-4)

    def test_gaussian_center_sorting_uses_world_distances(self):
        """Sort splats of a rotated, nonuniformly scaled shape by world distance in the center-based modes."""
        linear = newton.utils.ColorSpace.LINEAR
        red = [0.5 / SH_C0, -0.5 / SH_C0, -0.5 / SH_C0]
        blue = [-0.5 / SH_C0, -0.5 / SH_C0, 0.5 / SH_C0]
        direction = np.array([1.0, 0.0, -1.0]) / math.sqrt(2.0)
        rays = wp.array([[[[[0.0] * 3, direction]]]], dtype=wp.vec3f, device="cpu")
        # The blue center lands at (2, 0, -1): 2.121 along the ray, but its depth plane is met at 1.414.
        xform = wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.pi / 2))
        for sorting_mode, expected, surface in (
            (newton.Gaussian.SortingMode.CAMERA_DISTANCE, [0.5, 0.0, 0.25], 1.5 * math.sqrt(2.0)),
            (newton.Gaussian.SortingMode.Z_DEPTH, [0.25, 0.0, 0.5], 1.9),
        ):
            with self.subTest(sorting_mode=sorting_mode):
                builder = newton.ModelBuilder()
                near = self._gaussian(linear, [1.9 * direction], [0.5], [red], 100.0, sorting_mode=sorting_mode)
                far = self._gaussian(linear, [[0.0, -1.0, -0.5]], [0.5], [blue], 100.0, sorting_mode=sorting_mode)
                builder.add_shape_gaussian(body=-1, gaussian=near)
                builder.add_shape_gaussian(body=-1, xform=xform, scale=wp.vec3(1.0, 2.0, 1.0), gaussian=far)
                hdr, depth, _ = self._render_pixel(builder, rays=rays)
                np.testing.assert_allclose(hdr, expected, atol=1e-3)
                self.assertAlmostEqual(depth, surface, places=4)

    def test_gaussian_translucent_splat_blends_over_background(self):
        """Blend a translucent splat over the clear background with every anti-aliasing mode."""
        white = [[0.5 / SH_C0] * 3]
        center_ray = self._rays(1, 1).numpy()
        for anti_aliasing in SensorCamera.AntiAliasing:
            sample_count = 1 if anti_aliasing == SensorCamera.AntiAliasing.NONE else 2
            rays = wp.array(np.repeat(center_ray, sample_count, axis=2), dtype=wp.vec3f, device="cpu")
            config = SensorCamera.RenderConfig(anti_aliasing=anti_aliasing)
            for opacity in (0.3, 0.45, 0.5, 0.55, 0.9):
                with self.subTest(anti_aliasing=anti_aliasing, opacity=opacity):
                    hdr, depth, color = self._render_gaussians(
                        newton.utils.ColorSpace.LINEAR,
                        [[0.0, 0.0, -2.0]],
                        [opacity],
                        white,
                        rays=rays,
                        render_config=config,
                    )
                    np.testing.assert_allclose(hdr, [opacity] * 3, atol=1e-5)
                    self.assertAlmostEqual(depth, 2.0 if opacity > 0.5 else 0.0, places=5)
                    self.assertAlmostEqual(color >> 24, opacity * 255.0, delta=1.0)

    def test_gaussian_partly_covered_pixel_averages_its_samples(self):
        """Average a sample through a translucent splat with a sample that misses it in the multisample modes."""
        rays = self._rays(1, 1).numpy().repeat(2, axis=2)
        rays[0, 0, 1, 1] = (0.0, 0.0, 1.0)
        rays = wp.array(rays, dtype=wp.vec3f, device="cpu")
        clear_data = SensorCamera.ClearData(clear_color=0x00C04080)
        for anti_aliasing in (SensorCamera.AntiAliasing.SSAA, SensorCamera.AntiAliasing.MSAA):
            with self.subTest(anti_aliasing=anti_aliasing):
                hdr, _, color = self._render_gaussians(
                    newton.utils.ColorSpace.LINEAR,
                    [[0.0, 0.0, -2.0]],
                    [0.6],
                    [[0.5 / SH_C0] * 3],
                    rays=rays,
                    render_config=SensorCamera.RenderConfig(anti_aliasing=anti_aliasing),
                    clear_data=clear_data,
                )
                np.testing.assert_allclose(hdr, [0.3] * 3, atol=1e-5)
                np.testing.assert_allclose([(color >> shift) & 0xFF for shift in (0, 8, 16)], [179, 156, 213], atol=1)
                self.assertAlmostEqual(color >> 24, 0.3 * 255.0, delta=1.0)

    def test_gaussian_splats_blend_over_shape(self):
        """Blend translucent splats over the shaded shape behind them and report the nearer surface."""
        ambient = np.array([0.2, 0.2, 0.225])
        quality = SensorCamera.RenderConfig(
            gaussians_mode=SensorCamera.GaussianRenderMode.QUALITY, gaussians_max_num_hits=1
        )
        cutoff = SensorCamera.RenderConfig(gaussians_min_transmittance=0.6)
        for depths, opacity, config, coverage, transmittance, depth in (
            ((2.0,), 0.25, None, 0.25, 0.75, 3.25),
            ((2.0,), 0.75, None, 0.75, 0.25, 2.0),
            ((2.0, 3.0), 0.5, quality, 0.75, 0.25, 3.0),
            ((2.0,), 0.45, cutoff, 0.45, 0.0, 2.0),
        ):
            with self.subTest(depths=depths, opacity=opacity):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, -4.0), q=wp.quat_identity()))
                builder.add_shape_sphere(body, radius=0.75, color=(1.0, 1.0, 1.0))
                gaussian = self._gaussian(
                    newton.utils.ColorSpace.LINEAR,
                    [[0.0, 0.0, -d] for d in depths],
                    [opacity] * len(depths),
                    [[0.5 / SH_C0] * 3] * len(depths),
                )
                builder.add_shape_gaussian(body=-1, gaussian=gaussian)
                hdr, hit_depth, color = self._render_pixel(builder, render_config=config)
                np.testing.assert_allclose(hdr, coverage + transmittance * ambient, atol=1e-4)
                self.assertAlmostEqual(hit_depth, depth, places=4)
                self.assertEqual(color >> 24, 255)

    def test_gaussian_quality_mode_blends_each_splat_once(self):
        """Blend every splat once, front to back, when QUALITY mode gathers the splats over several passes."""
        red = [0.5 / SH_C0, -0.5 / SH_C0, -0.5 / SH_C0]
        blue = [-0.5 / SH_C0, -0.5 / SH_C0, 0.5 / SH_C0]
        white = [0.5 / SH_C0] * 3
        fast = SensorCamera.GaussianRenderMode.FAST
        quality = SensorCamera.GaussianRenderMode.QUALITY
        for depths, sh_coeffs, mode, expected in (
            ((2.0, 3.0), [red, blue], fast, [0.5, 0.0, 0.0]),
            ((2.0, 3.0), [red, blue], quality, [0.5, 0.0, 0.25]),
            ((2.0, 2.0), [white, white], quality, [0.75] * 3),
        ):
            with self.subTest(depths=depths, mode=mode):
                hdr, _, _ = self._render_gaussians(
                    newton.utils.ColorSpace.LINEAR,
                    [[0.0, 0.0, -depth] for depth in depths],
                    [0.5, 0.5],
                    sh_coeffs,
                    render_config=SensorCamera.RenderConfig(gaussians_mode=mode, gaussians_max_num_hits=1),
                )
                np.testing.assert_allclose(hdr, expected, atol=1e-5)


def _optix_variant(test):
    @requires("warp_optix")
    @unittest.skipUnless(wp.is_cuda_available(), "requires CUDA")
    def run(self):
        test(self, device="cuda:0", backend="optix")

    return run


for _name in (
    "test_fully_transparent_shape_does_not_occlude",
    "test_convex_hull_renders_like_its_mesh",
    "test_camera_inside_box_sees_its_walls",
):
    setattr(TestSensorCamera, f"{_name}_optix", _optix_variant(getattr(TestSensorCamera, _name)))


class TestSensorCameraDeformable(unittest.TestCase):
    """Render native visual meshes without USD or a viewer window."""

    @staticmethod
    def _builder():
        builder = newton.ModelBuilder()
        points = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]])
        particles = [builder.add_particle(pos=tuple(p), vel=(0, 0, 0), mass=1, radius=0) for p in points]
        builder.add_deformable_visual_mesh(points, [0, 1, 2, 0, 2, 3], kind="particle", parent=particles)
        return builder

    @staticmethod
    def _camera_arrays(model, view_count=1):
        rays = SensorCamera.compute_camera_rays_pinhole(16, 16, device=model.device, fov=math.radians(45))
        transforms = wp.array(
            [wp.transform(wp.vec3(0, 0, 2), wp.quat_identity())] * view_count,
            dtype=wp.transform,
            device=model.device,
        )
        return rays, transforms

    @staticmethod
    def _mixed_builder(texture=None):
        builder = newton.ModelBuilder()
        # An invisible particle ahead of the cloth, so the camera's particle span starts past index 0.
        builder.add_particle(pos=(0, 0, 5), vel=(0, 0, 0), mass=1, radius=0)
        points = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]])
        for point in points:
            builder.add_particle(pos=wp.vec3(*point), vel=wp.vec3(0), mass=1, radius=0.8)
        builder.add_triangle(1, 2, 3)
        builder.add_triangle(1, 3, 4)
        # A second cloth with no skin, so the default must keep it.
        for point in points:
            builder.add_particle(pos=wp.vec3(*(point + np.array([0, 2, 0]))), vel=wp.vec3(0), mass=1, radius=0.8)
        builder.add_triangle(5, 6, 7)
        builder.add_triangle(5, 7, 8)
        # These large particles would obscure the skin if hiding the cloth exposed them.
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, -0.5), wp.quat_identity()))
        # The skin is wider than the cloth, so pixels past the cloth edge see only the skin.
        builder.add_deformable_visual_mesh(
            points * 1.5 + np.array([0, 0, -0.5]),
            [0, 1, 2, 0, 2, 3],
            kind="body",
            bodies=[body],
            # The second half of the texture, so the padding UVs of simulation vertices, which sample
            # the first texel, cannot stand in for the skin's.
            uvs=[[1.5, 0], [2, 0], [2, 1], [1.5, 1]],
            texture=texture,
        )
        # White, so a texture assigned to it shows its own colors.
        builder.add_shape_sphere(
            -1, xform=wp.transform(wp.vec3(-2, 0, 0), wp.quat_identity()), radius=0.3, color=(1, 1, 1)
        )
        builder.add_particle(pos=(2, 0, 0), vel=(0, 0, 0), mass=1, radius=0.3)
        return builder

    def test_visual_depth_and_world_mapping(self):
        """Render independently moved visual meshes in the requested world order."""
        prototype = self._builder()
        builder = newton.ModelBuilder()
        builder.replicate(prototype, 2)
        for device in get_test_devices():
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                state = model.state()
                camera = SensorCamera(model)
                rays, transforms = self._camera_arrays(model, 3)
                worlds = wp.array([1, 0, 1], dtype=wp.int32, device=device)
                # Request the same outputs as the other geometry tests so they share one compiled kernel.
                depth = camera.allocate_image_depth(3, 16, 16)
                albedo = camera.allocate_image_albedo(3, 16, 16)
                camera.update(state, transforms, rays, world_indices=worlds, depth_image=depth, albedo_image=albedo)
                np.testing.assert_allclose(depth.numpy()[:, 8, 8], [2, 2, 2], atol=0.03)

                moved = state.particle_q.numpy().copy()
                moved[model.particle_world.numpy() == 0, 2] += 0.4
                state.particle_q.assign(moved)
                camera.update(state, transforms, rays, world_indices=worlds, depth_image=depth, albedo_image=albedo)
                np.testing.assert_allclose(depth.numpy()[:, 8, 8], [2, 1.6, 2], atol=0.03)

    def test_simulation_surface_visibility(self):
        """Choose the rendered deformable surfaces without exposing particles or hiding other geometry."""
        for device in get_test_devices():
            model = self._mixed_builder().finalize(device=device)
            state = model.state()
            rays, _ = self._camera_arrays(model)
            # Views: the skinned cloth, the sphere, the standalone particle, the unskinned cloth.
            transforms = wp.array(
                [wp.transform(wp.vec3(x, y, 2), wp.quat_identity()) for x, y in ((0, 0), (-2, 0), (2, 0), (0, 2))],
                dtype=wp.transform,
                device=device,
            )
            worlds = wp.zeros(4, dtype=wp.int32, device=device)
            surfaces = SensorCamera.DeformableSurfaceMode
            for choice in (surfaces.BOTH, surfaces.VISUAL_ONLY, surfaces.SIMULATION_ONLY):
                shown = choice != surfaces.VISUAL_ONLY
                with self.subTest(device=device, deformable_surface_mode=choice.name):
                    camera = SensorCamera(model, deformable_surface_mode=choice)
                    depth = camera.allocate_image_depth(4, 16, 16)
                    albedo = camera.allocate_image_albedo(4, 16, 16)
                    camera.update(state, transforms, rays, world_indices=worlds, depth_image=depth, albedo_image=albedo)
                    np.testing.assert_allclose(
                        depth.numpy()[:, 8, 8], [2 if shown else 2.5, 1.7, 1.7, 2 if shown else 0], atol=0.03
                    )
                    # Past the cloth edge only the skin is hit when it is rendered, so the skin
                    # vertices sit at the right offset behind the simulation vertices; without the
                    # skin that pixel is background. Depth is the ray length: pixel column 13 reaches
                    # the skin plane 2.5 below the camera at 0.6875 times the half field of view.
                    skin_ray = 2.5 * math.hypot(1, 0.6875 * math.tan(math.radians(22.5)))
                    edge = skin_ray if choice != surfaces.SIMULATION_ONLY else 0
                    self.assertAlmostEqual(float(depth.numpy()[0, 8, 13]), edge, delta=0.03)
                    expected = model.tri_color.numpy()[0] * 255 if shown else [255, 255, 255]
                    np.testing.assert_allclose(TestSensorCamera._unpack_rgb(albedo)[0, 8, 8], expected, atol=2)
                    if choice == surfaces.SIMULATION_ONLY:
                        self.assertEqual(camera._render_context._triangle_mesh.points.ptr, state.particle_q.ptr)

                        moved_state = model.state()
                        moved = moved_state.particle_q.numpy().copy()
                        moved[1:9, 2] += 0.3
                        moved_state.particle_q.assign(moved)
                        for current, expected_depth in ((moved_state, 1.7), (state, 2.0)):
                            camera.update(
                                current, transforms, rays, world_indices=worlds, depth_image=depth, albedo_image=albedo
                            )
                            np.testing.assert_allclose(depth.numpy()[[0, 3], 8, 8], expected_depth, atol=0.03)
                            self.assertEqual(camera._render_context._triangle_mesh.points.ptr, current.particle_q.ptr)

    def test_skinning_follows_state_and_capture(self):
        """Render cloth and skins from the state each update or sync uses, and replay captured updates."""
        for device in get_test_devices():
            with self.subTest(device=device):
                model = self._mixed_builder().finalize(device=device)
                state_a, state_b = model.state(), model.state()
                # State A lifts the skin above the cloth; state B lifts every particle instead, so
                # each state shows a different surface at the first view and a moved cloth at the
                # second, and the camera's own buffer must follow whichever state it was given.
                moved = state_a.body_q.numpy().copy()
                moved[:, 2] += 1
                state_a.body_q.assign(moved)
                lifted = state_b.particle_q.numpy().copy()
                lifted[:, 2] += 0.3
                state_b.particle_q.assign(lifted)
                camera = SensorCamera(model)
                rays, _ = self._camera_arrays(model)
                transforms = wp.array(
                    [wp.transform(wp.vec3(0, y, 2), wp.quat_identity()) for y in (0, 2)],
                    dtype=wp.transform,
                    device=device,
                )
                depth = camera.allocate_image_depth(2, 16, 16)
                albedo = camera.allocate_image_albedo(2, 16, 16)
                worlds = wp.zeros(2, dtype=wp.int32, device=device)
                depth_a, depth_b = [1.5, 2], [1.7, 1.7]

                camera.update(state_a, transforms, rays, depth_image=depth, albedo_image=albedo, world_indices=worlds)
                np.testing.assert_allclose(depth.numpy()[:, 8, 8], depth_a, atol=0.03)
                # An explicit sync followed by a render without one shows the synced state.
                camera.sync_deformable_meshes(state_b)
                camera.update(
                    state_a,
                    transforms,
                    rays,
                    depth_image=depth,
                    albedo_image=albedo,
                    world_indices=worlds,
                    sync_deformables=False,
                )
                np.testing.assert_allclose(depth.numpy()[:, 8, 8], depth_b, atol=0.03)

                if device.is_cuda:
                    # Warm skinning and rendering before capturing the full path for each state.
                    graphs = []
                    for state in (state_a, state_b):
                        camera.update(
                            state, transforms, rays, depth_image=depth, albedo_image=albedo, world_indices=worlds
                        )
                        with wp.ScopedCapture(device) as capture:
                            camera.update(
                                state, transforms, rays, depth_image=depth, albedo_image=albedo, world_indices=worlds
                            )
                        graphs.append(capture.graph)
                    for graph, expected in ((graphs[0], depth_a), (graphs[1], depth_b), (graphs[0], depth_a)):
                        wp.capture_launch(graph)
                        np.testing.assert_allclose(depth.numpy()[:, 8, 8], expected, atol=0.03)

    def test_shared_visuals_and_capture(self):
        """Consume supplied buffers as-is and replay updates from alternating states."""
        for device in get_test_devices():
            with self.subTest(device=device):
                model = self._mixed_builder().finalize(device=device)
                state_a, state_b = model.state(), model.state()
                camera = SensorCamera(
                    model,
                    deformable_surface_mode=SensorCamera.DeformableSurfaceMode.VISUAL_ONLY,
                )
                visuals = newton.geometry.DeformableVisuals(model)
                with self.assertRaisesRegex(RuntimeError, "not been updated"):
                    camera.sync_deformable_meshes(state_a, deformable_visuals=visuals)
                visuals.update(state_a)
                moved = state_a.body_q.numpy().copy()
                moved[:, 2] += 1
                state_a.body_q.assign(moved)
                rays, transforms = self._camera_arrays(model)
                depth = camera.allocate_image_depth(1, 16, 16)
                albedo = camera.allocate_image_albedo(1, 16, 16)
                # Pass world indices like the other tests so they all share one compiled kernel.
                worlds = wp.zeros(1, dtype=wp.int32, device=device)
                camera.update(
                    state_a,
                    transforms,
                    rays,
                    depth_image=depth,
                    albedo_image=albedo,
                    world_indices=worlds,
                    deformable_visuals=visuals,
                )
                self.assertAlmostEqual(float(depth.numpy()[0, 8, 8]), 2.5, delta=0.03)

                camera.sync_deformable_meshes(state_a, deformable_visuals=visuals)
                camera.update(
                    state_a,
                    transforms,
                    rays,
                    depth_image=depth,
                    albedo_image=albedo,
                    world_indices=worlds,
                    sync_deformables=False,
                )
                self.assertAlmostEqual(float(depth.numpy()[0, 8, 8]), 2.5, delta=0.03)
                camera.update(state_a, transforms, rays, depth_image=depth, albedo_image=albedo, world_indices=worlds)
                self.assertAlmostEqual(float(depth.numpy()[0, 8, 8]), 1.5, delta=0.03)

                if device.is_cuda:
                    # Warm both evaluation and rendering before capturing the full path.
                    graphs = []
                    for state in (state_a, state_b):
                        visuals.update(state)
                        camera.update(
                            state,
                            transforms,
                            rays,
                            depth_image=depth,
                            albedo_image=albedo,
                            world_indices=worlds,
                            deformable_visuals=visuals,
                        )
                        with wp.ScopedCapture(device) as capture:
                            visuals.update(state)
                            camera.update(
                                state,
                                transforms,
                                rays,
                                depth_image=depth,
                                albedo_image=albedo,
                                world_indices=worlds,
                                deformable_visuals=visuals,
                            )
                        graphs.append(capture.graph)
                    for graph, expected in ((graphs[0], 1.5), (graphs[1], 2.5), (graphs[0], 1.5)):
                        wp.capture_launch(graph)
                        self.assertAlmostEqual(float(depth.numpy()[0, 8, 8]), expected, delta=0.03)

                with self.assertRaisesRegex(ValueError, "requires sync_deformables=True"):
                    camera.update(
                        state_a,
                        transforms,
                        rays,
                        depth_image=depth,
                        albedo_image=albedo,
                        world_indices=worlds,
                        sync_deformables=False,
                        deformable_visuals=visuals,
                    )
                with self.assertRaisesRegex(ValueError, "another model"):
                    other = self._builder().finalize(device=device)
                    camera.sync_deformable_meshes(state_a, deformable_visuals=newton.geometry.DeformableVisuals(other))
                # A camera that leaves the visual meshes out must not silently accept their buffers.
                simulation_only = SensorCamera(
                    model, deformable_surface_mode=SensorCamera.DeformableSurfaceMode.SIMULATION_ONLY
                )
                with self.assertRaisesRegex(ValueError, "SIMULATION_ONLY"):
                    simulation_only.sync_deformable_meshes(state_a, deformable_visuals=visuals)

    def test_distinct_skin_textures(self):
        """Render different skin images separately, including repeated image references."""
        green = np.full((32, 32, 3), (0, 255, 0), dtype=np.uint8)
        blue = np.full_like(green, (0, 0, 255))
        builder = newton.ModelBuilder()
        points = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]])
        for x, image in zip((0, 2, 4), (green, blue, green), strict=True):
            vertices = points + np.array([x, 0, 0])
            parents = [builder.add_particle(pos=tuple(p), vel=(0, 0, 0), mass=1, radius=0) for p in vertices]
            builder.add_deformable_visual_mesh(
                vertices,
                [0, 1, 2, 0, 2, 3],
                kind="particle",
                parent=parents,
                uvs=[[0, 0], [1, 0], [1, 1], [0, 1]],
                texture=image,
            )
        for device in get_test_devices():
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                state = model.state()
                config = SensorCamera.RenderConfig(enable_textures=True)
                camera = SensorCamera(model, default_render_config=config)
                rays, _ = self._camera_arrays(model)
                transforms = wp.array(
                    [wp.transform((x, 0, 2), wp.quat_identity()) for x in (0, 2, 4)],
                    dtype=wp.transform,
                    device=device,
                )
                worlds = wp.zeros(3, dtype=wp.int32, device=device)
                albedo = camera.allocate_image_albedo(3, 16, 16)
                depth = camera.allocate_image_depth(3, 16, 16)
                camera.update(state, transforms, rays, world_indices=worlds, albedo_image=albedo, depth_image=depth)
                np.testing.assert_allclose(
                    TestSensorCamera._unpack_rgb(albedo)[:, 8, 8],
                    [[0, 255, 0], [0, 0, 255], [0, 255, 0]],
                    atol=2,
                )
                expected_depth = depth.numpy().copy()
                untextured = SensorCamera(model, load_textures=False, default_render_config=config)
                untextured.update(state, transforms, rays, world_indices=worlds, albedo_image=albedo, depth_image=depth)
                np.testing.assert_allclose(depth.numpy(), expected_depth)
                colors = TestSensorCamera._unpack_rgb(albedo)[:, 8, 8]
                np.testing.assert_array_equal(colors[0], colors[1])

    def test_textures_and_checkerboard(self):
        """Sample UVs outside the unit square, and keep skin textures while another shape shows its checkerboard."""
        rgb = np.empty((4, 4, 3), dtype=np.uint8)
        rgb[:, :2] = [200, 40, 10]
        rgb[:, 2:] = [10, 200, 40]
        # File paths, RGBA and grayscale images go through the shape texture helpers, which are
        # covered there; one in-memory source covers the skin-specific lookup.
        expected = [10, 200, 40]
        for device in get_test_devices():
            model = self._mixed_builder(rgb).finalize(device=device)
            state = model.state()
            config = SensorCamera.RenderConfig(enable_textures=True)
            camera = SensorCamera(
                model,
                default_render_config=config,
                deformable_surface_mode=SensorCamera.DeformableSurfaceMode.VISUAL_ONLY,
            )
            # Same kernel, both surfaces: the cloth is drawn and the skin shows past its edge.
            with_cloth = SensorCamera(
                model, default_render_config=config, deformable_surface_mode=SensorCamera.DeformableSurfaceMode.BOTH
            )
            rays, _ = self._camera_arrays(model)
            # View 0 looks at the skin, view 1 at the sphere (shape 0) that gets the checkerboard.
            transforms = wp.array(
                [wp.transform(wp.vec3(x, 0, 2), wp.quat_identity()) for x in (0, -2)],
                dtype=wp.transform,
                device=device,
            )
            worlds = wp.zeros(2, dtype=wp.int32, device=device)
            albedo = camera.allocate_image_albedo(2, 16, 16)
            color = camera.allocate_image_color(2, 16, 16)
            camera.set_ambient_light((1, 1, 1))
            # One anti-aliasing mode: every mode shares the texture lookup, and each
            # would compile another render kernel per device.
            with self.subTest(device=device):
                camera.update(state, transforms, rays, world_indices=worlds, albedo_image=albedo, color_image=color)
                np.testing.assert_allclose(TestSensorCamera._unpack_rgb(albedo)[0, 8, 8], expected, atol=2)
                np.testing.assert_allclose(TestSensorCamera._unpack_rgb(color)[0, 8, 8], expected, atol=2)
                np.testing.assert_allclose(TestSensorCamera._unpack_rgb(albedo)[1, 8, 8], (255, 255, 255), atol=2)
                with_cloth.update(state, transforms, rays, world_indices=worlds, albedo_image=albedo, color_image=color)
                # Row 13 lies past the cloth edge and keeps the centre column's texel, so the
                # skin shows its texture even where the cloth is drawn around it.
                np.testing.assert_allclose(TestSensorCamera._unpack_rgb(albedo)[0, 13, 8], expected, atol=2)
                for _ in range(2):
                    camera.assign_checkerboard_material(shape_indices=[0])
                    camera.update(state, transforms, rays, world_indices=worlds, albedo_image=albedo, color_image=color)
                    np.testing.assert_allclose(TestSensorCamera._unpack_rgb(albedo)[0, 8, 8], expected, atol=2)
                    # The white sphere shows a checkerboard gray, not the skin's image.
                    sphere = TestSensorCamera._unpack_rgb(albedo)[1, 8, 8]
                    self.assertTrue(
                        any(np.allclose(sphere, gray, atol=2) for gray in ((128, 128, 128), (191, 191, 191))),
                        sphere,
                    )


if __name__ == "__main__":
    unittest.main()
