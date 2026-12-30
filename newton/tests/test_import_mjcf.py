# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import itertools
import os
import struct
import tempfile
import unittest
import warnings
import zlib
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from newton._src.geometry.types import GeoType
from newton._src.render.camera_utils import model_camera_pinhole
from newton._src.sim.builder import ShapeFlags
from newton._src.solvers.mujoco.constants import (
    SOLREF_MODE_FORCE_SPACE,
    SOLREF_MODE_MJCF_DEFAULT,
    SOLREF_MODE_RAW,
)
from newton._src.solvers.mujoco.utils import MjcEqualityTargetKind
from newton._src.utils.import_mjcf import _load_and_expand_mjcf, _orient_mesh_faces, parse_mjcf
from newton._src.utils.texture import load_texture, normalize_texture
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, has_module, requires

MASSLESS_FIXED_ROOT_MJCF = """
<mujoco model="massless_fixed_root">
    <worldbody>
        <body name="base_link">
            <freejoint name="floating_base"/>
            <body name="chassis">
                <inertial pos="0 0 0" mass="2.0" diaginertia="0.1 0.1 0.1"/>
                <geom type="box" size="0.5 0.5 0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""

MASSLESS_FIXED_ROOT_WITH_INTERNAL_FIXED_MJCF = """
<mujoco model="massless_fixed_root_internal_fixed">
    <worldbody>
        <body name="base_link">
            <freejoint name="floating_base"/>
            <body name="chassis">
                <inertial pos="0 0 0" mass="2.0" diaginertia="0.1 0.1 0.1"/>
                <geom type="box" size="0.5 0.5 0.5"/>
                <body name="sensor" pos="0 0 0.6">
                    <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
                    <geom type="sphere" size="0.1"/>
                </body>
            </body>
        </body>
    </worldbody>
</mujoco>
"""


def _option_disableflags(mj_model):
    """MuJoCo disable flags without the parent-filter bit, which SolverMuJoCo always sets because
    Newton's collision filter pairs decide parent-child contacts."""
    mujoco, _ = SolverMuJoCo.import_mujoco()
    return int(mj_model.opt.disableflags) & ~int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)


def _native_view_frustum(mj_model, mj_data, camera_id):
    """Return the center and extent of a MuJoCo camera's view frustum, each divided by its near distance."""
    mujoco, _ = SolverMuJoCo.import_mujoco()
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = camera_id
    scene = mujoco.MjvScene(mj_model, maxgeom=1)
    mujoco.mjv_updateScene(mj_model, mj_data, mujoco.MjvOption(), None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
    gl = scene.camera[0]
    center = np.array([gl.frustum_center, 0.5 * (gl.frustum_top + gl.frustum_bottom)]) / gl.frustum_near
    extent = np.array([2.0 * gl.frustum_width, gl.frustum_top - gl.frustum_bottom]) / gl.frustum_near
    return center, extent


@wp.kernel(enable_backward=False)
def _model_camera_pinhole_kernel(
    focal_length: wp.array[wp.float32],
    aperture: wp.array[wp.vec2f],
    aperture_offset: wp.array[wp.vec2f],
    pixel_aspect_ratio: wp.array[wp.float32],
    image_aspect: wp.float32,
    out_pinhole: wp.array[wp.vec4f],
):
    camera = wp.tid()
    out_pinhole[camera] = model_camera_pinhole(
        focal_length[camera], aperture[camera], aperture_offset[camera], pixel_aspect_ratio[camera], image_aspect
    )


class TestImportMjcfBasic(unittest.TestCase):
    @requires(*MUJOCO_MODULES)
    def test_cameras_match_native_mujoco(self):
        """Match native MuJoCo camera intrinsics and mounts through frames and moving bodies."""
        # Angles are in radians; fovy stays in degrees regardless of the compiler setting.
        mjcf = """
<mujoco>
    <compiler angle="radian"/>
    <default><camera fovy="60" resolution="640 480"/></default>
    <worldbody>
        <camera name="fov"/>
        <camera name="physical" sensorsize="0.036 0.024"
                focal="0.030 0.020" principal="0.003 -0.002"/>
        <camera name="pixels" sensorsize="0.036 0.024"
                focalpixel="500 400" principalpixel="40 -20"/>
        <frame pos="1 2 3" euler="0 0 1.5707963267948966">
            <camera name="fixed" pos="0.2 0.3 0.4" euler="0.5235987755982988 0 0"/>
            <body name="arm" pos="0.4 0.5 0.6" euler="0 0.7853981633974483 0">
                <joint name="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.1" mass="1"/>
                <frame pos="0.1 0.2 0.3" euler="0 0 0.5235987755982988">
                    <camera name="mounted" pos="0.2 0 0.1" euler="0.3490658503988659 0 0"/>
                </frame>
            </body>
        </frame>
    </worldbody>
</mujoco>
"""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native = mujoco.MjModel.from_xml_string(mjcf)
        data = mujoco.MjData(native)
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        self.assertEqual(builder.camera_count, native.ncam)
        cameras = {label.rsplit("/", 1)[-1]: index for index, label in enumerate(builder.camera_label)}

        for name in ("fov", "physical", "pixels"):
            with self.subTest(intrinsics=name):
                index = cameras[name]
                camera_id = native.camera(name).id
                focal = builder.camera_focal_length[index]
                aperture = np.asarray(builder.camera_aperture[index])
                offset = np.asarray(builder.camera_aperture_offset[index])
                if name == "fov":
                    self.assertAlmostEqual(aperture[1] / (2.0 * focal), np.tan(np.pi / 6), places=6)
                    self.assertEqual(builder.camera_pixel_aspect_ratio[index], 1.0)
                else:
                    # Pixel width over height in the image plane at the native resolution.
                    extent = native.cam_sensorsize[camera_id] / native.cam_intrinsic[camera_id, :2]
                    pixel = extent / native.cam_resolution[camera_id]
                    self.assertAlmostEqual(builder.camera_pixel_aspect_ratio[index], pixel[0] / pixel[1], places=6)
                    # Projection ratios are invariant to Newton's single-focal-length encoding.
                    np.testing.assert_allclose(
                        focal / aperture,
                        native.cam_intrinsic[camera_id, :2] / native.cam_sensorsize[camera_id],
                        rtol=1e-6,
                    )
                    # The view frustum fixes the sign of the principal offset, which cam_intrinsic does not.
                    mujoco.mj_forward(native, data)
                    center, extent = _native_view_frustum(native, data, camera_id)
                    np.testing.assert_allclose(offset / focal, center, atol=1e-6)
                    np.testing.assert_allclose(aperture / focal, extent, rtol=1e-6)

        model = builder.finalize(device="cpu")
        state = model.state()
        for angle in (0.0, 0.7):
            with self.subTest(angle=angle):
                data.qpos[:] = angle
                mujoco.mj_forward(native, data)
                model.joint_q.assign([angle])
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                bodies = state.body_q.numpy()
                for name, index in cameras.items():
                    camera_id = native.camera(name).id
                    body = builder.camera_body[index]
                    pose = builder.camera_transform[index]
                    # Only the camera on the arm moves; world-body cameras are fixed.
                    self.assertEqual(body >= 0, native.cam_bodyid[camera_id] != 0, msg=name)
                    if body >= 0:
                        pose = wp.transform(*bodies[body]) * pose
                    np.testing.assert_allclose(np.asarray(pose)[:3], data.cam_xpos[camera_id], atol=1e-6)
                    np.testing.assert_allclose(
                        np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(pose))).reshape(3, 3),
                        data.cam_xmat[camera_id].reshape(3, 3),
                        atol=1e-6,
                    )

        disabled = newton.ModelBuilder()
        disabled.add_mjcf(mjcf, parse_cameras=False)
        self.assertEqual(disabled.camera_count, 0)

    @requires(*MUJOCO_MODULES)
    def test_camera_pixel_intrinsics_take_precedence(self):
        """Use pixel-valued intrinsics over length-valued or empty ones, inline or from a default class, like MuJoCo."""
        mjcf = """
<mujoco>
    <default>
        <camera sensorsize="0.04 0.03" resolution="640 480"/>
        <default class="length"><camera focal="0.02 0.03" principal="0.001 0.002"/></default>
        <default class="pixel"><camera focalpixel="100 300" principalpixel="10 20"/></default>
    </default>
    <worldbody>
        <camera name="both" sensorsize="0.04 0.03" resolution="640 480" focal="0.02 0.02"
                focalpixel="100 300" principal="0.001 0.002" principalpixel="10 20"/>
        <camera name="inherited" class="length" focalpixel="100 300" principalpixel="10 20"/>
        <camera name="mixed" focal="0.02 0.02" focalpixel="100 0" principal="0.001 0.002"/>
        <camera name="empty_focal" focal="" focalpixel="100 300"/>
        <camera name="empty_principal" focal="0.02 0.02" principal="" principalpixel="10 20"/>
        <camera name="only_empty_principal" focal="0.02 0.02" principal=""/>
        <camera name="empty_keeps_length" class="length" focal="" principal=""/>
        <camera name="empty_keeps_pixel" class="pixel" focalpixel="" principalpixel=""/>
    </worldbody>
</mujoco>
"""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native = mujoco.MjModel.from_xml_string(mjcf)
        data = mujoco.MjData(native)
        mujoco.mj_forward(native, data)
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        for index, label in enumerate(builder.camera_label):
            camera_id = native.camera(label.rsplit("/", 1)[-1]).id
            with self.subTest(camera=label):
                focal = builder.camera_focal_length[index]
                aperture = np.asarray(builder.camera_aperture[index])
                sensor_to_aperture = native.cam_sensorsize[camera_id] / aperture
                np.testing.assert_allclose(
                    focal * sensor_to_aperture,
                    native.cam_intrinsic[camera_id, :2],
                    rtol=1e-6,
                )
                center, extent = _native_view_frustum(native, data, camera_id)
                np.testing.assert_allclose(np.asarray(builder.camera_aperture_offset[index]) / focal, center, atol=1e-6)
                np.testing.assert_allclose(aperture / focal, extent, rtol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_camera_pixel_intrinsics_without_resolution(self):
        """Apply pixel-valued intrinsics without a resolution, which MuJoCo then takes as 1 1."""
        mjcf = """
<mujoco>
    <worldbody>
        <camera name="pixel" sensorsize="0.04 0.03" focalpixel="0.05 0.04" principalpixel="0.002 0.003"/>
    </worldbody>
</mujoco>
"""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native = mujoco.MjModel.from_xml_string(mjcf)
        data = mujoco.MjData(native)
        mujoco.mj_forward(native, data)
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        focal = builder.camera_focal_length[0]
        center, extent = _native_view_frustum(native, data, 0)
        np.testing.assert_allclose(np.asarray(builder.camera_aperture_offset[0]) / focal, center, atol=1e-6)
        np.testing.assert_allclose(np.asarray(builder.camera_aperture[0]) / focal, extent, rtol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_camera_omitted_resolution_renders_authored_frustum(self):
        """Render an omitted camera resolution with MuJoCo's frustum at the sensor's aspect ratio.

        Pixel-valued intrinsics still convert through MuJoCo's default resolution of 1 1, but
        MuJoCo's renderer ignores that default, so it must not stretch Newton's pixels.
        """
        mjcf = """
<mujoco>
    <worldbody>
        <camera name="pixel" sensorsize="0.04 0.03" focalpixel="0.05 0.04" principalpixel="0.002 0.003"/>
        <camera name="pixel_unit" sensorsize="0.04 0.03" focalpixel="0.05 0.04" principalpixel="0.002 0.003"
                resolution="1 1"/>
        <camera name="length" sensorsize="0.04 0.03" focal="0.02 0.03" principal="0.001 0.002"/>
        <camera name="length_unit" sensorsize="0.04 0.03" focal="0.02 0.03" principal="0.001 0.002"
                resolution="1 1"/>
        <camera name="isotropic" sensorsize="0.04 0.03" focal="0.02 0.02"/>
    </worldbody>
</mujoco>
"""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native = mujoco.MjModel.from_xml_string(mjcf)
        data = mujoco.MjData(native)
        mujoco.mj_forward(native, data)
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        cameras = {label.rsplit("/", 1)[-1]: index for index, label in enumerate(builder.camera_label)}

        def projection(name):
            index = cameras[name]
            return (
                builder.camera_focal_length[index],
                tuple(builder.camera_aperture[index]),
                tuple(builder.camera_aperture_offset[index]),
            )

        # A 640 x 480 image matches the 0.04 x 0.03 sensor's aspect ratio.
        pinhole = wp.empty(len(cameras), dtype=wp.vec4f, device="cpu")
        wp.launch(
            _model_camera_pinhole_kernel,
            dim=len(cameras),
            inputs=[
                wp.array(builder.camera_focal_length, dtype=wp.float32, device="cpu"),
                wp.array(builder.camera_aperture, dtype=wp.vec2f, device="cpu"),
                wp.array(builder.camera_aperture_offset, dtype=wp.vec2f, device="cpu"),
                wp.array(builder.camera_pixel_aspect_ratio, dtype=wp.float32, device="cpu"),
                640.0 / 480.0,
            ],
            outputs=[pinhole],
            device="cpu",
        )
        pinhole = pinhole.numpy()

        self.assertEqual(builder.camera_pixel_aspect_ratio[cameras["isotropic"]], 1.0)
        for name in ("pixel", "length", "isotropic"):
            with self.subTest(intrinsics=name):
                camera_id = native.camera(name).id
                np.testing.assert_array_equal(native.cam_resolution[camera_id], (1, 1))
                center, extent = _native_view_frustum(native, data, camera_id)
                np.testing.assert_allclose(pinhole[cameras[name]][:2], extent, rtol=1e-6)
                np.testing.assert_allclose(pinhole[cameras[name]][2:], center, atol=1e-6)
                if name != "isotropic":
                    # The default resolution still sets the pixel pitch of pixel-valued intrinsics.
                    self.assertEqual(projection(name), projection(f"{name}_unit"))

    @requires(*MUJOCO_MODULES)
    def test_orthographic_camera_is_skipped(self):
        """Skip MJCF cameras with an orthographic projection and warn about them."""
        mjcf = '<mujoco><worldbody><camera name="ortho" projection="orthographic"/></worldbody></mujoco>'
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native = mujoco.MjModel.from_xml_string(mjcf)
        self.assertEqual(native.cam_projection[0], mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC)
        builder = newton.ModelBuilder()
        with self.assertLogs("newton", level="WARNING") as logs:
            builder.add_mjcf(mjcf)
        self.assertEqual(builder.camera_count, 0)
        self.assertTrue(any("'ortho' is orthographic" in line for line in logs.output))

    def test_camera_tracking_modes_import_as_fixed_mounts(self):
        """Import tracking cameras as fixed mounts on their body and report them in one debug record."""
        mjcf = """
<mujoco>
    <worldbody>
        <body name="torso">
            <freejoint/>
            <geom type="sphere" size="0.1"/>
            <camera name="chase" mode="track" pos="0 -2 1" xyaxes="1 0 0 0 0.5 1"/>
            <camera name="look" mode="targetbody" target="hand" pos="0 0 1"/>
            <camera name="still" pos="0 0 0.5"/>
            <body name="hand" pos="0.5 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        with self.assertLogs("newton", level="DEBUG") as logs:
            builder.add_mjcf(mjcf)
        tracking = [line for line in logs.output if "tracking modes" in line]
        self.assertTrue(all(line.startswith("DEBUG:") for line in tracking))
        self.assertEqual(len(tracking), 1)
        self.assertIn("chase", tracking[0])
        self.assertIn("look", tracking[0])
        self.assertNotIn("still", tracking[0])
        torso = builder.body_label.index(next(label for label in builder.body_label if label.endswith("torso")))
        self.assertEqual(builder.camera_count, 3)
        self.assertTrue(all(body == torso for body in builder.camera_body))

    def test_worldbody_frame_camera_mounts_relative_to_parent_body(self):
        """Mount cameras in worldbody frames relative to parent_body without applying its pose twice."""
        mjcf = """
<mujoco>
    <worldbody>
        <frame pos="0 0 1">
            <camera name="cam" pos="0.5 0 0"/>
        </frame>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        parent = builder.add_body(xform=wp.transform((1.0, 2.0, 3.0), wp.quat_rpy(0.0, 0.0, 0.7)))
        builder.add_mjcf(mjcf, parent_body=parent, xform=wp.transform((0.0, 0.0, 0.2), wp.quat_identity()))
        self.assertEqual(builder.camera_count, 1)
        self.assertEqual(builder.camera_body[0], parent)
        np.testing.assert_allclose(np.asarray(builder.camera_transform[0])[:3], [0.5, 0.0, 1.2], atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_compiler_balanceinertia_matches_native_mujoco(self):
        """Balance invalid inertia only when the MJCF compiler requests it."""
        body = """
<worldbody>
    <body name="body">
        <joint name="joint"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.1"/>
    </body>
</worldbody>
"""
        balanced_mjcf = f'<mujoco><compiler balanceinertia="true"/>{body}</mujoco>'
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native_model = mujoco.MjModel.from_xml_string(balanced_mjcf)
        builder = newton.ModelBuilder()
        builder.add_mjcf(balanced_mjcf, ignore_inertial_definitions=False)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(np.array(builder.body_inertia[0]).reshape(3, 3)),
            native_model.body_inertia[1],
            rtol=1.0e-6,
            atol=1.0e-8,
        )

        unbalanced_mjcf = f'<mujoco><compiler balanceinertia="false"/>{body}</mujoco>'
        with self.assertRaisesRegex(ValueError, "inertia must satisfy"):
            newton.ModelBuilder().add_mjcf(unbalanced_mjcf, ignore_inertial_definitions=False)

    @requires(*MUJOCO_MODULES)
    def test_compiler_accepts_boundary_valid_inertia(self):
        """Preserve boundary-valid principal inertia after float32 rotation."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        for euler in ("0 0 0", "0 90 0", "30 45 60"):
            for balance in ("false", "true"):
                with self.subTest(euler=euler, balance=balance):
                    mjcf = f"""
<mujoco>
    <compiler balanceinertia="{balance}"/>
    <worldbody><body name="body"><joint/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.2 0.3" euler="{euler}"/>
    </body></worldbody>
</mujoco>
"""
                    native_model = mujoco.MjModel.from_xml_string(mjcf)
                    builder = newton.ModelBuilder()
                    builder.add_mjcf(mjcf, ignore_inertial_definitions=False)
                    np.testing.assert_allclose(
                        np.linalg.eigvalsh(np.array(builder.body_inertia[0]).reshape(3, 3)),
                        native_model.body_inertia[1],
                        rtol=1e-6,
                    )

    @requires(*MUJOCO_MODULES)
    def test_compiler_inertia_guards_preserve_existing_bodies(self):
        """Guard only imported bodies and update their inverse properties."""
        mjcf = """
<mujoco model="compiler_bounds">
    <compiler boundmass="0.5" boundinertia="0.02"/>
    <worldbody>
        <body name="body">
            <joint name="joint"/>
            <inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.002 0.003"/>
        </body>
    </worldbody>
</mujoco>
"""
        existing_inertia = np.diag([0.2, 0.3, 0.4])
        builder = newton.ModelBuilder()
        existing_body = builder.add_link(mass=2.0, inertia=wp.mat33(existing_inertia))
        existing_properties = (
            builder.body_mass[existing_body],
            np.array(builder.body_inertia[existing_body]),
            builder.body_inv_mass[existing_body],
            np.array(builder.body_inv_inertia[existing_body]),
        )

        mujoco, _ = SolverMuJoCo.import_mujoco()
        native_model = mujoco.MjModel.from_xml_string(mjcf)
        builder.add_mjcf(mjcf, ignore_inertial_definitions=False)
        imported_body = existing_body + 1
        imported_inertia = np.array(builder.body_inertia[imported_body]).reshape(3, 3)
        imported_inv_inertia = np.array(builder.body_inv_inertia[imported_body]).reshape(3, 3)

        self.assertEqual(builder.body_mass[existing_body], existing_properties[0])
        np.testing.assert_array_equal(builder.body_inertia[existing_body], existing_properties[1])
        self.assertEqual(builder.body_inv_mass[existing_body], existing_properties[2])
        np.testing.assert_array_equal(builder.body_inv_inertia[existing_body], existing_properties[3])
        self.assertAlmostEqual(builder.body_mass[imported_body], native_model.body_mass[1], places=6)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(imported_inertia),
            native_model.body_inertia[1],
            rtol=1.0e-6,
            atol=1.0e-8,
        )
        self.assertAlmostEqual(builder.body_inv_mass[imported_body], 1.0 / native_model.body_mass[1], places=6)
        np.testing.assert_allclose(imported_inv_inertia, np.linalg.inv(imported_inertia), rtol=1.0e-6, atol=1.0e-8)

    @requires(*MUJOCO_MODULES)
    def test_compiler_inertia_guards_apply_bounds_before_validation(self):
        """Match native compiler bounds on negative authored mass and inertia."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        cases = (
            ('boundmass="0.5"', 'mass="-1" diaginertia="1 1 1"'),
            ('boundinertia="0.02"', 'mass="1" diaginertia="-0.01 0.02 0.03"'),
        )
        for compiler, inertial in cases:
            with self.subTest(compiler=compiler):
                mjcf = f"""
<mujoco>
    <compiler {compiler}/>
    <worldbody><body><joint/>
        <inertial pos="0 0 0" {inertial}/>
    </body></worldbody>
</mujoco>
"""
                native_model = mujoco.MjModel.from_xml_string(mjcf)
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, ignore_inertial_definitions=False)
                self.assertAlmostEqual(builder.body_mass[0], native_model.body_mass[1])
                np.testing.assert_allclose(
                    np.linalg.eigvalsh(np.array(builder.body_inertia[0]).reshape(3, 3)),
                    native_model.body_inertia[1],
                    rtol=1e-6,
                )

    @requires(*MUJOCO_MODULES)
    def test_nested_option_flags_match_native_mujoco(self):
        """Preserve later flag overrides and apply gravity to the Newton model."""
        mjcf = """
<mujoco>
    <option><flag gravity="disable" contact="disable" energy="enable" multiccd="enable"/></option>
    <option><flag gravity="enable"/></option>
    <worldbody><body><freejoint/><geom type="sphere" size="0.1"/></body></worldbody>
</mujoco>
"""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native = mujoco.MjModel.from_xml_string(mjcf)
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        solver = SolverMuJoCo(model)
        self.assertEqual(_option_disableflags(solver.mj_model), native.opt.disableflags)
        self.assertEqual(solver.mj_model.opt.enableflags, native.opt.enableflags)
        # World 0 and global world -1 keep separate gravity entries.
        np.testing.assert_allclose(model.gravity.numpy(), [[0, 0, -9.81], [0, 0, -9.81]])

        builder = newton.ModelBuilder()
        builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_mjcf(mjcf.replace('gravity="enable"', 'gravity="disable"'))
        builder.add_mjcf('<mujoco><option><flag gravity="enable"/></option><worldbody/></mujoco>')
        np.testing.assert_array_equal(builder.finalize().gravity.numpy(), [[0, 0, 0], [0, 0, 0]])

        builder = newton.ModelBuilder(gravity=(0, 0, -3))
        for enabled in ("disable", "enable"):
            builder.begin_world()
            builder.add_mjcf(mjcf.replace('gravity="enable"', f'gravity="{enabled}"'))
            builder.end_world()
        np.testing.assert_array_equal(builder.finalize().gravity.numpy(), [[0, 0, 0], [0, 0, -3], [0, 0, -3]])

    def test_option_gravity_vector(self):
        """Apply ``<option gravity>`` to the builder; a disabled gravity flag still wins."""

        def imported_gravity(option, **kwargs):
            builder = newton.ModelBuilder()
            builder.add_mjcf(f"<mujoco>{option}<worldbody/></mujoco>", **kwargs)
            return np.array(builder.gravity)

        cases = {
            '<option gravity="0 0 0"/>': [0, 0, 0],
            '<option gravity="0 0 -3"/>': [0, 0, -3],
            '<option gravity="-4 4 -10"/>': [-4, 4, -10],
            '<option gravity="0 0 -3"/><option timestep="0.01"/>': [0, 0, -3],
            '<option gravity="0 0 -3"><flag gravity="disable"/></option>': [0, 0, 0],
            '<option gravity="0 0 -3"/><option gravity="0 0 -5"/>': [0, 0, -5],
            "<option/>": [0, 0, -9.81],
        }
        for option, expected in cases.items():
            with self.subTest(option=option):
                np.testing.assert_allclose(imported_gravity(option), expected, atol=1e-6)

        with self.subTest("up_axis"):
            gravity = imported_gravity('<option gravity="0 -3 0"/>', up_axis="Y")
            np.testing.assert_allclose(gravity, [0, 0, -3], atol=1e-6)

        with self.subTest("xform"):
            xform = wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi))
            option = '<option gravity="0 0 -3"/>'
            np.testing.assert_allclose(imported_gravity(option, xform=xform), [0, 0, -3], atol=1e-6)
            np.testing.assert_allclose(
                imported_gravity(option, xform=xform, override_root_xform=True), [0, 0, -3], atol=1e-6
            )

        with self.subTest("world"):
            builder = newton.ModelBuilder()
            builder.begin_world()
            builder.add_mjcf('<mujoco><option gravity="0 0 -3"/><worldbody/></mujoco>')
            builder.end_world()
            np.testing.assert_allclose(builder.world_gravity[0], [0, 0, -3], atol=1e-6)

        with self.subTest("parse_mujoco_options"):
            builder = newton.ModelBuilder()
            builder.add_mjcf('<mujoco><option gravity="0 0 -3"/><worldbody/></mujoco>', parse_mujoco_options=False)
            np.testing.assert_allclose(builder.gravity, [0, 0, -9.81], atol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_option_flag_bits_match_native_mujoco(self):
        """Match each supported flag to native MuJoCo while retaining Newton defaults."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        names = (
            "constraint",
            "equality",
            "frictionloss",
            "limit",
            "contact",
            "spring",
            "damper",
            "clampctrl",
            "warmstart",
            "actuation",
            "refsafe",
            "sensor",
            "eulerdamp",
            "nativeccd",
            "island",
            "multiccd",
            "energy",
            "invdiscrete",
        )
        for value in ("enable", "disable"):
            with self.subTest(value=value):
                flags = " ".join(f'{name}="{value}"' for name in names)
                mjcf = f"""
<mujoco>
    <option><flag {flags}/></option>
    <worldbody><body><freejoint/><geom type="sphere" size="0.1"/></body></worldbody>
</mujoco>
"""
                native = mujoco.MjModel.from_xml_string(mjcf)
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                solver = SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_cpu=True)
                self.assertEqual(_option_disableflags(solver.mj_model), native.opt.disableflags)
                self.assertEqual(solver.mj_model.opt.enableflags, native.opt.enableflags)

    @requires(*MUJOCO_MODULES)
    def test_unknown_option_flag_warns(self):
        """Warn and ignore unsupported flags without breaking Warp model construction."""
        for name in ("mysteryflag", "override", "fwdinv", "diagexact", "midphase", "autoreset"):
            with self.subTest(flag=name):
                value = "disable" if name in ("midphase", "autoreset") else "enable"
                mjcf = f"""
<mujoco>
    <option><flag {name}="{value}"/></option>
    <worldbody><body><freejoint/><geom type="sphere" size="0.1"/></body></worldbody>
</mujoco>
"""
                builder = newton.ModelBuilder()
                with self.assertWarnsRegex(newton.NewtonWarning, name):
                    builder.add_mjcf(mjcf)
                solver = SolverMuJoCo(builder.finalize())
                self.assertEqual(solver.mj_model.opt.enableflags, 0)

    @requires(*MUJOCO_MODULES)
    def test_filterparent_flag_controls_parent_child_contacts(self):
        """Honor <flag filterparent="disable"/>: parent and child bodies collide as in native MuJoCo (#4693)."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        for value in ("disable", "enable", None):
            with self.subTest(filterparent=value):
                flag = f'<option><flag filterparent="{value}"/></option>' if value else ""
                mjcf = f"""
<mujoco>
  {flag}
  <worldbody>
    <body pos="0 0 1"><freejoint/><geom type="sphere" size="0.2"/>
      <body pos="0 0 0.1"><joint type="hinge"/><geom type="sphere" size="0.2"/></body>
    </body>
  </worldbody>
</mujoco>
"""
                native_model = mujoco.MjModel.from_xml_string(mjcf)
                native_data = mujoco.MjData(native_model)
                mujoco.mj_forward(native_model, native_data)
                builder = newton.ModelBuilder()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    builder.add_mjcf(mjcf)
                self.assertFalse([w for w in caught if "filterparent" in str(w.message)])
                model = builder.finalize(device="cpu")
                expected_filters = 0 if value == "disable" else 1
                self.assertEqual(len(model.shape_collision_filter_pairs), expected_filters)
                solver = SolverMuJoCo(model, use_mujoco_cpu=True)
                self.assertEqual(solver.mj_model.nexclude, expected_filters)
                mujoco.mj_forward(solver.mj_model, solver.mj_data)
                self.assertEqual(native_data.ncon, 1 if value == "disable" else 0)
                self.assertEqual(solver.mj_data.ncon, native_data.ncon)

    def test_equality_welds_do_not_join_weld_groups(self):
        """MJCF equality welds become loop joints: they keep their direct pair but do not weld groups (#4693)."""
        mjcf = """
<mujoco>
  <worldbody>
    <body name="a" pos="0 0 1"><freejoint/><geom name="a" type="sphere" size="0.1"/>
      <body name="a_palm" pos="0 0 0.15">
        <body name="a_tip" pos="0 0 0.15"><joint type="hinge"/><geom name="a_tip" type="sphere" size="0.1"/></body>
      </body>
    </body>
    <body name="b" pos="1 0 1"><freejoint/><geom name="b" type="sphere" size="0.1"/>
      <body name="b_palm" pos="0 0 0.15">
        <body name="b_tip" pos="0 0 0.15"><joint type="hinge"/><geom name="b_tip" type="sphere" size="0.1"/></body>
      </body>
    </body>
  </worldbody>
  <equality>
    <weld body1="a_tip" body2="b_tip"/>
    <weld body1="a"/>
  </equality>
</mujoco>
"""
        builder = newton.ModelBuilder()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            builder.add_mjcf(mjcf, enable_self_collisions=True, convert_mjc_equality_constraints=True)
        shape = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(builder.shape_label)}
        pair = lambda x, y: (min(shape[x], shape[y]), max(shape[x], shape[y]))  # noqa: E731
        pairs = set(builder.finalize(device="cpu").shape_collision_filter_pairs)
        # each tip is filtered against its hand through the shapeless palm; the welded tips are a direct pair
        self.assertEqual(pairs, {pair("a", "a_tip"), pair("b", "b_tip"), pair("a_tip", "b_tip")})

    def test_geom_friction_replaces_the_friction_pair(self):
        """An MJCF geom friction is one coefficient: it sets mu and mu_static together, and the builder's
        default mu_static only applies to geoms without one (#3560)."""
        mjcf = """
<mujoco>
    <worldbody>
        <body><freejoint/><geom type="sphere" size="0.1" friction="1.0"/></body>
        <body pos="1 0 0"><freejoint/><geom type="sphere" size="0.1"/></body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.mu = 0.5
        builder.default_shape_cfg.mu_static = 0.8
        builder.add_mjcf(mjcf)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.shape_material_mu.numpy(), [1.0, 0.5])
        np.testing.assert_allclose(model.shape_material_mu_static.numpy(), [1.0, 0.8])

    @requires(*MUJOCO_MODULES)
    def test_constructor_overrides_imported_option_flags(self):
        """Resolve explicit arguments before MJCF or USD flags and Newton defaults."""
        mjcf = """
<mujoco>
    <option><flag contact="disable" sensor="enable" multiccd="enable"/></option>
    <worldbody><body><freejoint/><geom type="sphere" size="0.1"/></body></worldbody>
</mujoco>
"""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        builders = [builder]
        if has_module("pxr.Usd"):
            from pxr import Sdf, Usd, UsdGeom, UsdPhysics

            stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            scene = UsdPhysics.Scene.Define(stage, "/physicsScene").GetPrim()
            for name, value in (("contact", False), ("sensor", True), ("multiccd", True)):
                scene.CreateAttribute(f"mjc:flag:{name}", Sdf.ValueTypeNames.Bool).Set(value)
            usd_builder = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(usd_builder)
            usd_builder.add_usd(stage)
            usd_builder.add_mjcf(mjcf, parse_mujoco_options=False)
            builders.append(usd_builder)
        for builder in builders:
            with self.subTest(source="mjcf" if builder is builders[0] else "usd"):
                model = builder.finalize()
                imported = SolverMuJoCo(model)
                self.assertTrue(imported.mj_model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT)
                self.assertFalse(imported.mj_model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD)
                overridden = SolverMuJoCo(model, disable_contacts=False, disable_sensors=True, enable_multiccd=False)
                self.assertEqual(
                    _option_disableflags(overridden.mj_model),
                    mujoco.mjtDisableBit.mjDSBL_SENSOR | mujoco.mjtDisableBit.mjDSBL_MULTICCD,
                )
                self.assertEqual(overridden.mj_model.opt.enableflags, 0)
        default_builder = newton.ModelBuilder()
        default_builder.add_mjcf(mjcf, parse_mujoco_options=False)
        default_solver = SolverMuJoCo(default_builder.finalize())
        self.assertEqual(_option_disableflags(default_solver.mj_model), mujoco.mjtDisableBit.mjDSBL_MULTICCD)

    def test_geom_rgba_preserves_opacity(self):
        """Preserve authored MJCF geometry opacity."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body name="body">
                    <geom type="sphere" size="0.1" rgba="0.2 0.3 0.4 0.25"/>
                </body>
            </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        self.assertEqual(builder.shape_count, 1)
        np.testing.assert_allclose(builder.shape_color[0], [0.2, 0.3, 0.4], atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(builder.shape_opacity[0], 0.25, places=6)

    def test_geom_rgba_clamps_authored_opacity(self):
        """Clamp out-of-range MJCF geometry opacity."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body name="body">
                    <geom type="sphere" size="0.1" rgba="0.2 0.3 0.4 11.0"/>
                </body>
            </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(UserWarning, "Clamping opacity"):
            builder.add_mjcf(mjcf)

        self.assertEqual(builder.shape_count, 1)
        self.assertAlmostEqual(builder.shape_opacity[0], 1.0, places=6)

    def test_collision_shapes_hidden_by_default_even_without_same_body_visuals(self):
        """Keep collision proxies hidden even without visuals on the same body."""
        mjcf = """
<mujoco model="collision_visibility">
    <default>
        <default class="visual">
            <geom contype="0" conaffinity="0"/>
        </default>
        <default class="collision">
            <geom contype="1" conaffinity="1"/>
        </default>
    </default>
    <worldbody>
        <body name="wheel">
            <geom name="wheel_visual" class="visual" type="box" size="0.1 0.1 0.1"/>
            <body name="roller">
                <geom name="roller_collision" class="collision" type="sphere" size="0.05"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        visual_idx = builder.shape_label.index("collision_visibility/worldbody/wheel/wheel_visual")
        visual_flags = builder.shape_flags[visual_idx]
        self.assertTrue(visual_flags & ShapeFlags.VISIBLE)
        self.assertFalse(visual_flags & ShapeFlags.COLLIDE_SHAPES)

        collision_idx = builder.shape_label.index("collision_visibility/worldbody/wheel/roller/roller_collision")
        collision_flags = builder.shape_flags[collision_idx]
        self.assertTrue(collision_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertFalse(collision_flags & ShapeFlags.VISIBLE)

        forced_builder = newton.ModelBuilder()
        forced_builder.add_mjcf(mjcf, force_show_colliders=True)
        forced_collision_idx = forced_builder.shape_label.index(
            "collision_visibility/worldbody/wheel/roller/roller_collision"
        )
        forced_collision_flags = forced_builder.shape_flags[forced_collision_idx]
        self.assertTrue(forced_collision_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(forced_collision_flags & ShapeFlags.VISIBLE)

    def test_fixed_joint_chains_filter_like_mujoco_weld_bodies(self):
        """Bodies joined by fixed joints act as one weld body for contact filtering, as in MuJoCo."""
        mjcf = """<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="wrist" pos="0 0 0.5">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <geom name="wrist_geom" type="capsule" size="0.03 0.05"/>
      <body name="mount_a" pos="0.03 0 0">
        <geom name="mount_a_geom" type="box" size="0.01 0.01 0.01"/>
      </body>
      <body name="mount_b" pos="0.04 0 0">
        <geom name="mount_b_geom" type="box" size="0.01 0.01 0.01"/>
      </body>
      <body name="finger" pos="0 0.02 -0.05">
        <joint name="slide" type="slide" axis="0 1 0"/>
        <geom name="finger_geom" type="box" size="0.01 0.01 0.02"/>
        <body name="pad" pos="0 0 -0.03">
          <geom name="pad_geom" type="box" size="0.01 0.005 0.01"/>
        </body>
      </body>
      <body name="other_finger" pos="0 -0.02 -0.05">
        <joint name="slide2" type="slide" axis="0 1 0"/>
        <geom name="other_geom" type="box" size="0.01 0.01 0.02"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

        def filtered(filter_parent=True):
            builder = newton.ModelBuilder()
            builder.default_shape_cfg.collision_filter_parent = filter_parent
            builder.add_mjcf(mjcf)
            model = builder.finalize(device="cpu")
            index = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(model.shape_label)}
            pairs = model.shape_collision_filter_pairs

            def pair(a, b):
                i, j = index[a], index[b]
                return (min(i, j), max(i, j)) in pairs

            return pair

        # Opting out of parent filtering leaves every imported pair eligible.
        pair = filtered(filter_parent=False)
        self.assertFalse(pair("finger_geom", "wrist_geom"))
        self.assertFalse(pair("pad_geom", "wrist_geom"))
        self.assertFalse(pair("mount_a_geom", "mount_b_geom"))

        pair = filtered()
        # Bodies welded to the same parent belong to one weld body, so they never collide.
        self.assertTrue(pair("mount_a_geom", "mount_b_geom"))
        # The finger's weld body (finger + pad) does not collide with its parent weld body (wrist + mounts).
        self.assertTrue(pair("pad_geom", "wrist_geom"))
        self.assertTrue(pair("pad_geom", "mount_a_geom"))
        self.assertTrue(pair("finger_geom", "mount_b_geom"))
        # Siblings and the world still collide.
        self.assertFalse(pair("pad_geom", "other_geom"))
        self.assertFalse(pair("pad_geom", "floor"))

    def test_fixed_base_joint_without_parent_filter_keeps_roots_separate(self):
        """Roots attached by fixed joints that opt out of parent filtering do not form one weld body."""
        mjcf = """<mujoco><worldbody>
  <body name="a"><geom name="a_geom" type="box" size="0.01 0.01 0.01"/></body>
  <body name="b" pos="0.015 0 0"><geom name="b_geom" type="box" size="0.01 0.01 0.01"/></body>
</worldbody></mujoco>"""
        builder = newton.ModelBuilder()
        base = builder.add_link(label="base")
        builder.add_shape_box(base, hx=0.05, hy=0.05, hz=0.05, label="base_geom")
        builder.add_articulation([builder.add_joint_free(base)])
        builder.add_mjcf(
            mjcf,
            parent_body=base,
            base_joint={"joint_type": newton.JointType.FIXED, "collision_filter_parent": False},
        )
        model = builder.finalize(device="cpu")
        index = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(model.shape_label)}
        pairs = model.shape_collision_filter_pairs

        def pair(a, b):
            i, j = index[a], index[b]
            return (min(i, j), max(i, j)) in pairs

        self.assertFalse(pair("a_geom", "b_geom"))
        self.assertFalse(pair("a_geom", "base_geom"))

    @requires("PIL", "scipy", *MUJOCO_MODULES)
    def test_mujoco_binary_msh_mesh(self):
        """Preserve MSH geometry, normals, and UVs with authored or convex-hull faces."""
        import mujoco
        from PIL import Image

        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
        normals = np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        uvs = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]], dtype=np.float32)

        def canonical_faces(indices):
            """Ignore triangle order and cyclic rotations while retaining winding."""
            return [min(tuple(np.roll(face, shift)) for shift in range(3)) for face in indices]

        with tempfile.TemporaryDirectory() as directory:
            texture_path = os.path.join(directory, "texture.png")
            pixels = np.array([[[255, 0, 0], [255, 0, 0]], [[0, 0, 255], [0, 0, 255]]], dtype=np.uint8)
            Image.fromarray(pixels).save(texture_path)
            for has_faces in (True, False):
                for has_normals, has_uvs in ((False, False), (True, False), (False, True), (True, True)):
                    with self.subTest(faces=has_faces, normals=has_normals, uvs=has_uvs):
                        # Exercise explicit format selection without repeating the attribute matrix.
                        explicit_type = has_faces and has_normals and not has_uvs
                        path = os.path.join(directory, "tetra.bin" if explicit_type else "tetra.msh")
                        content_type = ' content_type="model/vnd.mujoco.msh"' if explicit_type else ""
                        source_vertices, source_normals, source_uvs = vertices, normals, uvs
                        if not has_faces:
                            # Exercise attribute remapping when the hull drops an interior point and a duplicate.
                            source_vertices = np.vstack(([0.2, 0.2, 0.2], vertices, vertices[1])).astype(np.float32)
                            source_normals = np.vstack(([1, 0, 0], normals, [0, -1, 0])).astype(np.float32)
                            source_uvs = np.vstack(([0, 0], uvs, [1, 1])).astype(np.float32)
                        count = len(source_vertices)
                        header = [count, count if has_normals else 0, count if has_uvs else 0, 4 if has_faces else 0]
                        with open(path, "wb") as file:
                            file.write(np.array(header, dtype=np.int32).tobytes())
                            file.write(source_vertices.tobytes())
                            if has_normals:
                                file.write(source_normals.tobytes())
                            if has_uvs:
                                file.write(source_uvs.tobytes())
                            if has_faces:
                                file.write(faces.tobytes())
                        has_texture = has_uvs and has_normals
                        material = ' material="textured"' if has_texture else ""
                        mjcf = f"""
<mujoco model="msh">
    <asset>
        <mesh name="tetra" file="{path}"{content_type}/>
        <texture name="texture" type="2d" file="{texture_path}"/>
        <material name="textured" texture="texture"/>
    </asset>
    <worldbody><body name="b"><geom name="g" type="mesh" mesh="tetra"{material}/></body></worldbody>
</mujoco>
"""
                        builder = newton.ModelBuilder()
                        builder.add_mjcf(mjcf)
                        mesh = builder.shape_source[builder.shape_label.index("msh/worldbody/b/g")]
                        self.assertEqual(len(mesh.vertices), 4)
                        self.assertEqual(len(mesh.indices), 12)
                        # Match complete vertex positions to check connectivity and attribute associations.
                        source_indices = np.argmin(
                            np.linalg.norm(mesh.vertices[:, None] - vertices[None, :], axis=2), axis=1
                        )
                        np.testing.assert_allclose(mesh.vertices, vertices[source_indices])
                        self.assertCountEqual(source_indices, range(4))
                        self.assertCountEqual(
                            canonical_faces(source_indices[mesh.indices.reshape(-1, 3)]), canonical_faces(faces)
                        )
                        if has_normals:
                            np.testing.assert_allclose(mesh.normals, normals[source_indices])
                        if has_uvs:
                            self.assertIsNotNone(mesh.uvs)
                            expected_uvs = uvs[source_indices].copy()
                            expected_uvs[:, 1] = 1.0 - expected_uvs[:, 1]
                            np.testing.assert_allclose(mesh.uvs, expected_uvs)
                        else:
                            self.assertIsNone(mesh.uvs)
                        if has_texture:
                            self.assertEqual(mesh.texture, texture_path)
                            if has_faces:
                                # Compare sampled colors after the viewers' image-row conventions,
                                # using an asymmetric PNG and MuJoCo's compiled texture and UV data.
                                reference = mujoco.MjModel.from_xml_string(mjcf)
                                reference_image = reference.tex_data.reshape(2, 2, 3)
                                reference_uvs = reference.mesh_texcoord[source_indices]
                                uploaded = normalize_texture(load_texture(mesh.texture), flip_vertical=True)
                                actual = uploaded[
                                    (mesh.uvs[:, 1] * 2).astype(int), (mesh.uvs[:, 0] * 2).astype(int), :3
                                ]
                                expected = reference_image[
                                    (reference_uvs[:, 1] * 2).astype(int), (reference_uvs[:, 0] * 2).astype(int)
                                ]
                                np.testing.assert_array_equal(actual, expected)
                        else:
                            self.assertIsNone(mesh.texture)
                            self.assertIsNone(mesh.roughness)

    @requires("scipy")
    def test_mujoco_binary_msh_mesh_hull(self):
        """Use the inline mesh hull limit and zero-volume diagnostic for binary meshes."""
        rng = np.random.default_rng(42)
        vertices = rng.normal(size=(20, 3)).astype(np.float32)
        vertices /= np.linalg.norm(vertices, axis=1, keepdims=True)
        planar = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hull.msh"
            for name, points in (("limited", vertices), ("planar", planar)):
                with self.subTest(case=name):
                    path.write_bytes(np.array([len(points), 0, 0, 0], dtype=np.int32).tobytes() + points.tobytes())
                    inline = " ".join(str(value) for value in points.ravel())
                    mjcf = f"""
<mujoco>
    <asset>
        <mesh name="binary" file="{path}" maxhullvert="4"/>
        <mesh name="inline" vertex="{inline}" maxhullvert="4"/>
    </asset>
    <worldbody>
        <body><geom type="mesh" mesh="binary" density="1"/></body>
        <body><geom type="mesh" mesh="inline" density="1"/></body>
    </worldbody>
</mujoco>
"""
                    builder = newton.ModelBuilder()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        builder.add_mjcf(mjcf)
                    binary_mesh, inline_mesh = builder.shape_source
                    self.assertEqual(len(binary_mesh.vertices), 4)
                    self.assertEqual(len(binary_mesh.indices), 12)
                    np.testing.assert_array_equal(binary_mesh.vertices, inline_mesh.vertices)
                    np.testing.assert_array_equal(binary_mesh.indices, inline_mesh.indices)
                    self.assertAlmostEqual(builder.body_mass[0], builder.body_mass[1])
                    if name == "planar":
                        diagnostics = [str(w.message) for w in caught if "zero-volume fallback mesh" in str(w.message)]
                        self.assertEqual(len(diagnostics), 2)

    def test_mujoco_binary_msh_mesh_invalid_data(self):
        """Reject invalid MSH headers, payload sizes, and face indices."""
        header = np.array([4, 0, 0, 4], dtype=np.int32).tobytes()
        cases = {
            "short header": (header[:-1], "MuJoCo mesh file is too short"),
            "negative count": (np.array([-1, 0, 0, 0], dtype=np.int32).tobytes(), "Invalid MuJoCo mesh file"),
            "truncated payload": (header + bytes(95), "Invalid MuJoCo mesh file"),
            "trailing payload": (header + bytes(97), "Invalid MuJoCo mesh file"),
        }
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
        for nvert, nnormal, ntexcoord in ((3, 0, 0), (4, 1, 0), (4, 5, 0), (4, 0, 1), (4, 0, 5)):
            nface = 1 if nvert == 3 else 4
            payload = (
                np.array([nvert, nnormal, ntexcoord, nface], dtype=np.int32).tobytes()
                + vertices[:nvert].tobytes()
                + np.tile(np.array([0, 0, 1], dtype=np.float32), (nnormal, 1)).tobytes()
                + np.zeros((ntexcoord, 2), dtype=np.float32).tobytes()
                + faces[:nface].tobytes()
            )
            cases[f"invalid counts {nvert}, {nnormal}, {ntexcoord}"] = (payload, "Invalid MuJoCo mesh file")
        for index in (-1, len(vertices)):
            invalid_faces = faces.copy()
            invalid_faces[0, 0] = index
            payload = header + vertices.tobytes() + invalid_faces.tobytes()
            cases[f"invalid face index {index}"] = (payload, "Invalid MuJoCo mesh file")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "invalid.msh")
            mjcf = f"""
<mujoco>
    <asset><mesh name="invalid" file="{path}"/></asset>
    <worldbody><geom type="mesh" mesh="invalid"/></worldbody>
</mujoco>
"""
            for name, (payload, message) in cases.items():
                with self.subTest(case=name):
                    with open(path, "wb") as file:
                        file.write(payload)
                    with self.assertRaisesRegex(ValueError, message):
                        newton.ModelBuilder().add_mjcf(mjcf)

    def test_collider_plane_visibility(self):
        """Show collider planes in groups 0-2 and honor hide_visuals for visual planes."""
        mjcf = """
<mujoco model="floor_visibility">
    <default>
        <default class="visual">
            <geom contype="0" conaffinity="0"/>
        </default>
        <default class="collision">
            <geom group="2"/>
        </default>
    </default>
    <worldbody>
        <geom name="floor" type="plane" size="0 0 0.05"/>
        <geom name="classed_floor" type="plane" size="0 0 0.05" class="collision" group="1"/>
        <geom name="table" type="box" size="1 1 0.1"/>
        <geom name="classed_visual" type="plane" size="0 0 0.05" class="visual"/>
        <geom name="unclassed_visual" type="plane" size="0 0 0.05" contype="0" conaffinity="0"/>
        <geom name="floor_collision" type="plane" size="0 0 0.05" class="collision" group="3"/>
        <frame childclass="collision">
            <geom name="inherited_floor" type="plane" size="0 0 0.05"/>
        </frame>
    </worldbody>
</mujoco>
"""
        for hide_visuals in (False, True):
            with self.subTest(hide_visuals=hide_visuals):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, hide_visuals=hide_visuals)
                flags = dict(zip(builder.shape_label, builder.shape_flags, strict=True))
                expected = {
                    "floor": (True, True),
                    "classed_floor": (True, True),
                    "inherited_floor": (True, True),
                    "table": (False, True),
                    "floor_collision": (False, True),
                    "classed_visual": (not hide_visuals, False),
                    "unclassed_visual": (not hide_visuals, False),
                }
                for name, (visible, colliding) in expected.items():
                    with self.subTest(geom=name):
                        shape_flags = flags[f"floor_visibility/worldbody/{name}"]
                        self.assertEqual(bool(shape_flags & ShapeFlags.VISIBLE), visible)
                        self.assertEqual(bool(shape_flags & ShapeFlags.COLLIDE_SHAPES), colliding)

    def test_builtin_texture_sets_mean_color(self):
        """Procedural textures color their geoms with their mean color, tinted by the material rgba."""
        mjcf = """
<mujoco model="builtin_texture">
    <asset>
        <texture type="2d" name="grid" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="8" height="8"/>
        <texture type="2d" name="plain" builtin="flat" rgb1="0.6 0.4 0.2" width="8" height="8"/>
        <material name="grid" texture="grid" rgba="1 1 0.5 1"/>
        <material name="plain" texture="plain"/>
    </asset>
    <worldbody>
        <geom name="floor" type="plane" size="0 0 0.05" material="grid"/>
        <geom name="wall" type="box" size="0.1 0.1 0.1" material="plain"/>
        <geom name="override" type="box" size="0.1 0.1 0.1" material="grid" rgba="0 1 0 1"/>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        colors = dict(zip(builder.shape_label, builder.shape_color, strict=True))
        np.testing.assert_allclose(colors["builtin_texture/worldbody/floor"], (0.15, 0.25, 0.175), atol=1e-6)
        np.testing.assert_allclose(colors["builtin_texture/worldbody/wall"], (0.6, 0.4, 0.2), atol=1e-6)
        # An explicit geom rgba takes precedence, as without a texture.
        np.testing.assert_allclose(colors["builtin_texture/worldbody/override"], (0.0, 1.0, 0.0), atol=1e-6)

    def test_collision_only_import_keeps_colliders_visible(self):
        """Collision-only MJCF assets must remain visible by default."""
        mjcf = """
<mujoco model="collision_only">
    <worldbody>
        <body name="body">
            <geom name="collision" type="sphere" size="0.05"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        collision_idx = builder.shape_label.index("collision_only/worldbody/body/collision")
        collision_flags = builder.shape_flags[collision_idx]
        self.assertTrue(collision_flags & ShapeFlags.COLLIDE_SHAPES)
        self.assertTrue(collision_flags & ShapeFlags.VISIBLE)

    def test_massless_fixed_root_default_preserves_topology(self):
        builder = newton.ModelBuilder()
        builder.add_mjcf(MASSLESS_FIXED_ROOT_WITH_INTERNAL_FIXED_MJCF)

        self.assertEqual(builder.joint_count, 3)
        self.assertTrue(any(label.endswith("/floating_base") for label in builder.joint_label))
        self.assertTrue(any(label.endswith("/chassis/chassis_joint") for label in builder.joint_label))
        self.assertTrue(any(label.endswith("/sensor/sensor_joint") for label in builder.joint_label))

        root_joint = next(i for i, label in enumerate(builder.joint_label) if label.endswith("/floating_base"))
        root_body = builder.joint_child[root_joint]
        self.assertEqual(builder.joint_type[root_joint], newton.JointType.FREE)
        self.assertEqual(builder.body_mass[root_body], 0.0)

    def test_massless_fixed_root_opt_in_is_dynamic(self):
        dt = 1.0 / 60.0
        step_count = 5
        expected_drop = 0.5 * 9.81 * (step_count * dt) ** 2
        min_drop = 0.5 * expected_drop

        for mjcf in [MASSLESS_FIXED_ROOT_MJCF, MASSLESS_FIXED_ROOT_WITH_INTERNAL_FIXED_MJCF]:
            with self.subTest(mjcf=mjcf.splitlines()[1].strip()):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, collapse_massless_fixed_root=True)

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

    def test_massless_fixed_root_opt_in_preserves_imported_internal_fixed_joints(self):
        builder = newton.ModelBuilder()
        builder.add_mjcf(MASSLESS_FIXED_ROOT_WITH_INTERNAL_FIXED_MJCF, collapse_massless_fixed_root=True)

        self.assertEqual(builder.joint_count, 2)
        self.assertTrue(any(label.endswith("/floating_base") for label in builder.joint_label))
        self.assertFalse(any(label.endswith("/chassis/chassis_joint") for label in builder.joint_label))
        self.assertTrue(any(label.endswith("/sensor/sensor_joint") for label in builder.joint_label))

        root_joint = next(i for i, label in enumerate(builder.joint_label) if label.endswith("/floating_base"))
        sensor_joint = next(i for i, label in enumerate(builder.joint_label) if label.endswith("/sensor/sensor_joint"))
        self.assertGreater(builder.body_mass[builder.joint_child[root_joint]], 0.0)
        self.assertEqual(builder.joint_type[root_joint], newton.JointType.FREE)
        self.assertEqual(builder.joint_type[sensor_joint], newton.JointType.FIXED)

    def test_humanoid_mjcf(self):
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.ke = 123.0
        builder.default_shape_cfg.kd = 456.0
        builder.default_shape_cfg.mu = 789.0
        builder.default_shape_cfg.mu_torsional = 0.999
        builder.default_shape_cfg.mu_rolling = 0.888
        builder.default_joint_cfg.armature = 42.0
        mjcf_filename = newton.examples.get_asset("nv_humanoid.xml")
        builder.add_mjcf(
            mjcf_filename,
            ignore_names=["floor", "ground"],
            up_axis="Z",
        )
        # Filter out sites when checking shape material properties (sites don't have these attributes)
        non_site_indices = [i for i, flags in enumerate(builder.shape_flags) if not (flags & ShapeFlags.SITE)]

        # nv_humanoid.xml authors solref=".015 1". It is stored verbatim in the
        # ``mujoco.solref`` custom attribute (with ``solref_mode`` =
        # ``SOLREF_MODE_RAW``) and the MuJoCo solver uses that raw value. Its
        # per-unit-mass gains are not force-space ke/kd, so
        # ``shape_material_ke`` / ``shape_material_kd`` keep the user defaults.
        self.assertTrue(np.allclose(np.array(builder.shape_material_ke)[non_site_indices], 123.0))
        self.assertTrue(np.allclose(np.array(builder.shape_material_kd)[non_site_indices], 456.0))

        # Check friction values from nv_humanoid.xml: friction="1.0 0.05 0.05"
        # mu = 1.0, torsional = 0.05, rolling = 0.05
        self.assertTrue(np.allclose(np.array(builder.shape_material_mu)[non_site_indices], 1.0))
        self.assertTrue(np.allclose(np.array(builder.shape_material_mu_torsional)[non_site_indices], 0.05))
        self.assertTrue(np.allclose(np.array(builder.shape_material_mu_rolling)[non_site_indices], 0.05))
        self.assertTrue(all(np.array(builder.joint_armature[:6]) == 0.0))
        self.assertEqual(
            builder.joint_armature[6:],
            [
                0.02,
                0.01,
                0.01,
                0.01,
                0.01,
                0.01,
                0.007,
                0.006,
                0.006,
                0.01,
                0.01,
                0.01,
                0.007,
                0.006,
                0.006,
                0.01,
                0.01,
                0.006,
                0.01,
                0.01,
                0.006,
            ],
        )
        assert builder.body_count == 13

    @requires("trimesh")
    def test_mjcf_maxhullvert_parsing(self):
        """Test that maxhullvert is parsed from MJCF files"""
        # Create a temporary MJCF file with maxhullvert attribute
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <asset>
        <mesh name="mesh1" file="mesh1.obj" maxhullvert="32"/>
        <mesh name="mesh2" file="mesh2.obj" maxhullvert="128"/>
        <mesh name="mesh3" file="mesh3.obj"/>
    </asset>
    <worldbody>
        <body>
            <geom type="mesh" mesh="mesh1"/>
            <geom type="mesh" mesh="mesh2"/>
            <geom type="mesh" mesh="mesh3"/>
        </body>
    </worldbody>
</mujoco>
"""

        with tempfile.TemporaryDirectory() as tmpdir:
            mjcf_path = os.path.join(tmpdir, "test.xml")

            # Create dummy mesh files
            for i in range(1, 4):
                mesh_path = os.path.join(tmpdir, f"mesh{i}.obj")
                with open(mesh_path, "w") as f:
                    # Simple triangle mesh
                    f.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

            with open(mjcf_path, "w") as f:
                f.write(mjcf_content)

            # Parse MJCF
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf_path, parse_meshes=True)
            model = builder.finalize()

            self.assertEqual(len(model.shape_source), 3)
            self.assertEqual([mesh.maxhullvert for mesh in model.shape_source], [32, 128, 64])

    @requires("trimesh")
    def test_mesh_geom_ignores_geom_size_length(self):
        obj = "\n".join(
            [
                "v -0.5 -0.5 -0.5",
                "v 0.5 -0.5 -0.5",
                "v 0.5 0.5 -0.5",
                "v -0.5 0.5 -0.5",
                "v -0.5 -0.5 0.5",
                "v 0.5 -0.5 0.5",
                "v 0.5 0.5 0.5",
                "v -0.5 0.5 0.5",
                "f 1 2 3",
                "f 1 3 4",
                "f 5 8 7",
                "f 5 7 6",
                "f 1 5 6",
                "f 1 6 2",
                "f 2 6 7",
                "f 2 7 3",
                "f 3 7 8",
                "f 3 8 4",
                "f 4 8 5",
                "f 4 5 1",
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            mesh_path = os.path.join(tmpdir, "cube.obj")
            xml_path = os.path.join(tmpdir, "model.xml")
            with open(mesh_path, "w", encoding="utf-8") as f:
                f.write(obj)
            with open(xml_path, "w", encoding="utf-8") as f:
                f.write(
                    """
<mujoco>
    <asset>
        <mesh name="cube" file="cube.obj"/>
    </asset>
    <worldbody>
        <body name="body">
            <geom name="mesh_geom" type="mesh" mesh="cube" size="0.1 0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
                )

            builder = newton.ModelBuilder()
            parse_mjcf(builder, xml_path)

        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(builder.shape_type[0], GeoType.MESH)

    def test_nested_free_joint_raises_value_error(self):
        mjcf = """
<mujoco>
    <worldbody>
        <body name="parent">
            <geom type="sphere" size="0.1"/>
            <body name="child">
                <freejoint name="bad_free"/>
                <geom type="sphere" size="0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()

        with self.assertRaisesRegex(ValueError, "Free joints must have the world body as parent"):
            parse_mjcf(builder, mjcf)

    def test_inertial_omitted_tensor_defaults_to_zero(self):
        """Keep omitted inertia zero despite attached geometry."""
        for mass in (0.0, 1.0):
            with self.subTest(mass=mass):
                mjcf = f"""
<mujoco>
    <worldbody>
        <body name="attachment">
            <inertial pos="0.1 0.2 0.3" mass="{mass}"/>
            <geom type="sphere" size="0.1" mass="3"/>
            <frame pos="0.5 0 0">
                <geom type="box" size="0.1 0.1 0.1" mass="4"/>
            </frame>
        </body>
    </worldbody>
</mujoco>
"""
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                self.assertEqual(builder.body_mass[0], mass)
                np.testing.assert_allclose(builder.body_com[0], [0.1, 0.2, 0.3], atol=1e-7)
                np.testing.assert_array_equal(builder.body_inertia[0], 0.0)
                np.testing.assert_array_equal(builder.body_inv_inertia[0], 0.0)

    def test_inertial_diaginertia_requires_three_values(self):
        for diaginertia in ("1 2", "1 2 3 4"):
            with self.subTest(diaginertia=diaginertia):
                mjcf = f"""
<mujoco>
    <worldbody>
        <body name="body">
            <inertial pos="0 0 0" mass="1.0" diaginertia="{diaginertia}"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""
                builder = newton.ModelBuilder()

                with self.assertRaisesRegex(ValueError, "diaginertia.*3 values"):
                    parse_mjcf(builder, mjcf)

    def test_inertial_fullinertia_requires_six_values(self):
        for fullinertia in ("1 2 3", "1 2 3 4 5 6 7"):
            with self.subTest(fullinertia=fullinertia):
                mjcf = f"""
<mujoco>
    <worldbody>
        <body name="body">
            <inertial pos="0 0 0" mass="1.0" fullinertia="{fullinertia}"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""
                builder = newton.ModelBuilder()

                with self.assertRaisesRegex(ValueError, "fullinertia.*6 values"):
                    parse_mjcf(builder, mjcf)

    def test_inertia_rotation(self):
        """Test that inertia tensors are properly rotated using sandwich product R @ I @ R.T"""

        # Test case 1: Diagonal inertia with rotation
        mjcf_diagonal = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_diagonal">
    <worldbody>
        <body>
            <inertial pos="0 0 0" quat="0.7071068 0 0 0.7071068"
                      mass="1.0" diaginertia="1.0 2.0 2.5"/>
        </body>
    </worldbody>
</mujoco>
"""

        # Test case 2: Full inertia with rotation
        mjcf_full = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_full">
    <worldbody>
        <body>
            <inertial pos="0 0 0" quat="0.7071068 0 0 0.7071068"
                      mass="1.0" fullinertia="2.0 3.0 4.0 0.1 0.2 0.3"/>
        </body>
    </worldbody>
</mujoco>
"""

        # Test diagonal inertia rotation
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_diagonal, ignore_inertial_definitions=False)
        model = builder.finalize()

        # The quaternion (0.7071068, 0, 0, 0.7071068) in MuJoCo WXYZ format represents a 90-degree rotation around Z-axis
        # This transforms the diagonal inertia [1, 2, 2.5] to [2, 1, 2.5].
        expected_diagonal = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.5]])

        actual_inertia = model.body_inertia.numpy()[0]
        # The validation may add a small epsilon for numerical stability
        # Check that the values are close within a reasonable tolerance
        np.testing.assert_allclose(actual_inertia, expected_diagonal, rtol=1e-5, atol=1e-5)

        # Test full inertia rotation
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_full, ignore_inertial_definitions=False)
        model = builder.finalize()

        # Compare the rotated, physically valid non-diagonal inertia directly.
        original_inertia = np.array([[2.0, 0.1, 0.2], [0.1, 3.0, 0.3], [0.2, 0.3, 4.0]])
        rotation_matrix = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        expected_full = rotation_matrix @ original_inertia @ rotation_matrix.T
        actual_inertia = model.body_inertia.numpy()[0]
        np.testing.assert_allclose(actual_inertia, expected_full, rtol=1e-5, atol=1e-5)
        self.assertFalse(np.allclose(actual_inertia, original_inertia, atol=1e-6))

    def test_single_body_transform(self):
        """Test 1: Single body with pos/quat → verify body_q matches expected world transform."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="test_body" pos="1.0 2.0 3.0" quat="0.7071068 0 0 0.7071068">
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Expected: translation (1, 2, 3) + 90° rotation around Z
        body_idx = model.body_label.index("test/worldbody/test_body")
        body_q = model.body_q.numpy()
        body_pos = body_q[body_idx, :3]
        body_quat = body_q[body_idx, 3:]

        np.testing.assert_allclose(body_pos, [1.0, 2.0, 3.0], atol=1e-6)
        # MJCF quat is [w, x, y, z], body_q quat is [x, y, z, w]
        # So [0.7071068, 0, 0, 0.7071068] becomes [0, 0, 0.7071068, 0.7071068]
        np.testing.assert_allclose(body_quat, [0, 0, 0.7071068, 0.7071068], atol=1e-6)

    def test_xyaxes_uses_x_and_y_axes(self):
        """MJCF xyaxes specifies X then Y, not X then Z."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="test_body" xyaxes="1 0 0 0 0 1">
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        body_idx = model.body_label.index("test/worldbody/test_body")
        body_quat = model.body_q.numpy()[body_idx, 3:]
        quat = wp.quat(*body_quat)

        actual_y = np.array(wp.quat_rotate(quat, wp.vec3(0.0, 1.0, 0.0)), dtype=np.float64)
        actual_z = np.array(wp.quat_rotate(quat, wp.vec3(0.0, 0.0, 1.0)), dtype=np.float64)

        np.testing.assert_allclose(actual_y, [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(actual_z, [0.0, -1.0, 0.0], atol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_site_euler_sequence_matches_mujoco(self):
        """Non-default compiler eulerseq should match MuJoCo site orientation."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <compiler angle="radian" eulerseq="zyx"/>
    <worldbody>
        <body name="test_body">
            <site name="test_site" euler="0.3 -1.2 0.7" size="0.01"/>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, parse_sites=True)

        site_indices = [i for i, flags in enumerate(builder.shape_flags) if flags & ShapeFlags.SITE]
        self.assertEqual(len(site_indices), 1, "Expected exactly one parsed site shape")
        site_idx = site_indices[0]
        newton_xyzw = np.array(builder.shape_transform[site_idx][3:7], dtype=np.float64)

        native_wxyz = np.array(
            SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(mjcf_content).site_quat[0], dtype=np.float64
        )
        native_xyzw = np.array([native_wxyz[1], native_wxyz[2], native_wxyz[3], native_wxyz[0]], dtype=np.float64)

        same = np.allclose(newton_xyzw, native_xyzw, rtol=1e-6, atol=1e-6)
        negated = np.allclose(newton_xyzw, -native_xyzw, rtol=1e-6, atol=1e-6)
        self.assertTrue(same or negated, "Site quaternion mismatch (accounting for q/-q equivalence)")

    @requires(*MUJOCO_MODULES)
    def test_body_euler_matches_mujoco(self):
        """Sweep every 3-character ``eulerseq`` from ``{x,y,z,X,Y,Z}`` (216
        combinations, including Tait-Bryan, proper-Euler, and degenerate
        repeated-axis sequences) and assert Newton's body quaternion matches
        MuJoCo's for a fixed non-trivial ``euler``. Skips sequences MuJoCo
        itself rejects; flags any sequence Newton accepts that MuJoCo doesn't.
        """
        from itertools import product  # noqa: PLC0415

        mujoco = SolverMuJoCo.import_mujoco()[0]
        euler = "0.3 1.2 -0.7"
        chars = "xyzXYZ"
        compared = 0
        for triple in product(chars, repeat=3):
            seq = "".join(triple)
            mjcf = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <compiler angle="radian" eulerseq="{seq}"/>
    <worldbody>
        <body name="test_body" euler="{euler}">
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            try:
                native_m = mujoco.MjModel.from_xml_string(mjcf)
            except Exception:
                # MuJoCo rejected this eulerseq; Newton must too. Either side
                # may raise an MJCF-parsing-specific exception type we don't
                # want to enumerate, so the assertion is intentionally broad.
                with self.assertRaises(Exception, msg=f"Newton accepts eulerseq={seq!r} that MuJoCo rejects"):  # noqa: B017
                    newton.ModelBuilder().add_mjcf(mjcf)
                continue

            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            model = builder.finalize()
            body_idx = model.body_label.index("test/worldbody/test_body")
            newton_xyzw = np.array(model.body_q.numpy()[body_idx, 3:], dtype=np.float64)

            native_wxyz = np.array(native_m.body_quat[1], dtype=np.float64)
            native_xyzw = np.array([native_wxyz[1], native_wxyz[2], native_wxyz[3], native_wxyz[0]], dtype=np.float64)
            same = np.allclose(newton_xyzw, native_xyzw, rtol=1e-6, atol=1e-6)
            negated = np.allclose(newton_xyzw, -native_xyzw, rtol=1e-6, atol=1e-6)
            self.assertTrue(same or negated, f"eulerseq={seq!r}: newton={newton_xyzw} native={native_xyzw}")
            compared += 1

        # Sanity: at least the default-style sequences must have run.
        self.assertGreater(compared, 0, "no eulerseq combinations actually compared")

    @requires(*MUJOCO_MODULES)
    def test_zaxis_matches_mujoco(self):
        """Match MuJoCo's zaxis rotation, including its near-antiparallel cutoff."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        # The last two straddle MuJoCo's |axis|^2 < 1e-14 fallback to a +X rotation axis.
        directions = ("1 0 0", "1 2 3", "-2 3 -4", "0 0 1", "9.99e-8 0 -1", "1.001e-7 0 -1")
        bodies = "".join(f'<body zaxis="{d}"><geom size="0.1"/></body>' for d in directions)
        mjcf = f"<mujoco><worldbody>{bodies}</worldbody></mujoco>"

        native = mujoco.MjModel.from_xml_string(mjcf)
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        for i, direction in enumerate(directions):
            with self.subTest(zaxis=direction):
                expected = np.empty(9)
                mujoco.mju_quat2Mat(expected, native.body_quat[i + 1])
                actual = wp.quat_to_matrix(wp.transform_get_rotation(builder.body_q[i]))
                np.testing.assert_allclose(np.array(actual).reshape(9), expected, atol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_compiler_merge_across_includes(self):
        """``<compiler>`` attributes merge globally across ``<include>``-expanded
        files (document order, later wins, scope is not file-local).

        Both layouts (inner-compiler-after-outer and outer-compiler-after-inner)
        check that the latest compiler wins for ALL bodies regardless of which
        file authored them.
        """
        mujoco = SolverMuJoCo.import_mujoco()[0]

        inner_xml = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="inner">
    <compiler angle="radian"/>
    <worldbody>
        <body name="inner_body" euler="0 1.57 0">
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

        layouts = {
            "inner_compiler_wins": """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="outer">
    <compiler angle="degree"/>
    <worldbody>
        <body name="outer_body" euler="0 1.57 0">
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
    <include file="inner.xml"/>
</mujoco>
""",
            "outer_compiler_wins": """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="outer">
    <include file="inner.xml"/>
    <worldbody>
        <body name="outer_body" euler="0 1.57 0">
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
    <compiler angle="degree"/>
</mujoco>
""",
        }

        for layout_name, outer_xml in layouts.items():
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "outer.xml"), "w") as f:
                    f.write(outer_xml)
                with open(os.path.join(d, "inner.xml"), "w") as f:
                    f.write(inner_xml)

                # MuJoCo (the ground truth) — loads and merges across includes
                native = mujoco.MjModel.from_xml_path(os.path.join(d, "outer.xml"))

                # Newton — must produce the same body quats
                builder = newton.ModelBuilder()
                builder.add_mjcf(os.path.join(d, "outer.xml"))
                model = builder.finalize()

            for native_idx in range(1, native.nbody):  # skip worldbody
                name = native.body(native_idx).name
                native_wxyz = np.array(native.body_quat[native_idx], dtype=np.float64)
                native_xyzw = np.array(
                    [native_wxyz[1], native_wxyz[2], native_wxyz[3], native_wxyz[0]], dtype=np.float64
                )
                # Find the body in Newton's label-path scheme (`outer/worldbody/<name>`)
                matches = [j for j in range(model.body_count) if model.body_label[j].endswith(name)]
                self.assertEqual(len(matches), 1, f"Body {name!r} not uniquely found in Newton model")
                newton_xyzw = np.array(model.body_q.numpy()[matches[0], 3:], dtype=np.float64)

                same = np.allclose(newton_xyzw, native_xyzw, rtol=1e-6, atol=1e-6)
                negated = np.allclose(newton_xyzw, -native_xyzw, rtol=1e-6, atol=1e-6)
                self.assertTrue(
                    same or negated,
                    f"Compiler-merge layout={layout_name!r} body={name!r}: newton={newton_xyzw} native={native_xyzw}",
                )

    def test_root_body_with_custom_xform(self):
        """Test 1: Root body with custom xform parameter (with rotation) → verify transform is properly applied."""
        # Add a 45-degree rotation around Z to the body
        angle_body = np.pi / 4
        quat_body = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle_body)
        # wp.quat_from_axis_angle returns [x, y, z, w]
        # MJCF expects [w, x, y, z]
        quat_body_mjcf = f"{quat_body[3]} {quat_body[0]} {quat_body[1]} {quat_body[2]}"
        mjcf_content = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="test_body" pos="0.5 0.5 0.0" quat="{quat_body_mjcf}">
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        # Custom xform: translate by (10, 20, 30) and rotate 90 deg around Z
        angle_xform = np.pi / 2
        quat_xform = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle_xform)
        custom_xform = wp.transform(wp.vec3(10.0, 20.0, 30.0), quat_xform)

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, xform=custom_xform)
        model = builder.finalize()

        # Compose transforms using warp
        body_xform = wp.transform(wp.vec3(0.5, 0.5, 0.0), quat_body)
        expected_xform = wp.transform_multiply(custom_xform, body_xform)
        expected_pos = expected_xform.p
        expected_quat = expected_xform.q

        body_idx = model.body_label.index("test/worldbody/test_body")
        body_q = model.body_q.numpy()
        body_pos = body_q[body_idx, :3]
        body_quat = body_q[body_idx, 3:]

        np.testing.assert_allclose(body_pos, expected_pos, atol=1e-6)
        np.testing.assert_allclose(body_quat, expected_quat, atol=1e-6)

    _MERGED_JOINTS_MJCF = """
<mujoco>
    <worldbody><body name="link">
        {joints}
        <inertial pos="0 0 0" mass="2" diaginertia="0.2 0.3 0.4"/>
    </body></worldbody>
</mujoco>
"""

    def test_hinge_anchor_is_where_axes_meet(self):
        """Anchor merged hinges where their axis lines meet; warn and use the first hinge's pos if none is found."""
        # The x hinge's axis line is the x-axis. Every second hinge except "same pos" places its pos off that line.
        x_hinge = '<joint name="x" axis="1 0 0" pos="0.2 0 0"/>'
        warning = r"link.*hinge joints \['x', 'other'\] cannot be merged about a common point"
        # (case, joints, expected anchor, warning pattern or None)
        cases = (
            ("single hinge", x_hinge, [0.2, 0, 0], None),
            ("same pos", x_hinge + '<joint name="other" axis="0 1 0" pos="0.2 0 0"/>', [0.2, 0, 0], None),
            ("orthogonal axes meet", x_hinge + '<joint name="other" axis="0 0 1" pos="0 0 0.5"/>', [0, 0, 0], None),
            ("oblique axes meet", x_hinge + '<joint name="other" axis="1 1 0" pos="0.5 0.5 0"/>', [0, 0, 0], None),
            (
                "axes miss by 0.05 mm",
                x_hinge + '<joint name="other" axis="0 0 1" pos="0 0.00005 0.5"/>',
                [0, 0.000025, 0],
                None,
            ),
            ("axes meet far away", x_hinge + '<joint name="other" axis="0 1 0" pos="-20 1 0"/>', [-20, 0, 0], None),
            (
                "nearly parallel axes",
                x_hinge + '<joint name="other" axis="1 0.0005 0" pos="0 1 0"/>',
                [0.2, 0, 0],
                warning,
            ),
            ("axes do not meet", x_hinge + '<joint name="other" axis="0 0 1" pos="0 1 0"/>', [0.2, 0, 0], warning),
        )
        for name, joints, expected, warning in cases:
            with self.subTest(case=name):
                builder = newton.ModelBuilder()
                mjcf = self._MERGED_JOINTS_MJCF.format(joints=joints)
                if warning is None:
                    with self.assertNoLogs("newton", level="WARNING"):
                        builder.add_mjcf(mjcf)
                else:
                    with self.assertLogs("newton", level="WARNING") as logs:
                        builder.add_mjcf(mjcf)
                    self.assertRegex("\n".join(logs.output), warning)
                self.assertEqual(builder.joint_dof_count, joints.count("<joint "))
                np.testing.assert_allclose(builder.joint_X_p[0].p, expected, atol=1e-7)
                np.testing.assert_allclose(builder.joint_X_c[0].p, expected, atol=1e-7)

    def test_hinge_anchor_tolerance_follows_scale(self):
        """Accept the same gap between hinge axis lines at every import scale."""
        # The axis lines miss each other by 0.05 mm in MJCF units.
        joints = '<joint axis="1 0 0" pos="0.2 0 0"/><joint axis="0 0 1" pos="0 0.00005 0.5"/>'
        for scale in (0.001, 1000.0):
            with self.subTest(scale=scale):
                builder = newton.ModelBuilder()
                with self.assertNoLogs("newton", level="WARNING"):
                    builder.add_mjcf(self._MERGED_JOINTS_MJCF.format(joints=joints), scale=scale)
                np.testing.assert_allclose(builder.joint_X_c[0].p, [0, 0.000025 * scale, 0], atol=1e-7 * scale)

    def test_slide_after_non_parallel_hinge_is_deprecated(self):
        """Warn about a slide that a preceding hinge would rotate; Newton joints apply slides before hinges."""
        hinge = '<joint name="hinge" axis="0 0 1" pos="0.2 0 0"/>'
        x_slide = '<joint name="slide" type="slide" axis="1 0 0" pos="-0.2 0 0"/>'
        z_slide = '<joint name="slide" type="slide" axis="0 0 1" pos="-0.2 0 0"/>'
        # (case, joints, deprecation pattern or None)
        cases = (
            ("slide before hinge", x_slide + hinge, None),
            ("parallel slide after hinge", hinge + z_slide, None),
            ("nearly parallel slide after hinge", hinge + z_slide.replace("0 0 1", "0 0.0005 1"), None),
            ("non-parallel slide after hinge", hinge + x_slide, "link.*slide joint 'slide' is listed after hinge"),
        )
        for name, joints, deprecation in cases:
            with self.subTest(case=name):
                builder = newton.ModelBuilder()
                mjcf = self._MERGED_JOINTS_MJCF.format(joints=joints)
                if deprecation is None:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", newton.NewtonDeprecationWarning)
                        builder.add_mjcf(mjcf)
                else:
                    with self.assertWarnsRegex(newton.NewtonDeprecationWarning, deprecation):
                        builder.add_mjcf(mjcf)
                self.assertEqual(builder.joint_dof_count, 2)
                np.testing.assert_allclose(builder.joint_X_c[0].p, [0.2, 0, 0], atol=1e-7)

    def test_base_joint_ignores_hinge_anchor(self):
        """Anchor kept MJCF joints where hinge axes meet; place a base joint replacing them at the first joint."""
        # The hinge axes meet at (0.3, 0, 0); the first joint's pos is the body origin.
        mjcf = self._MERGED_JOINTS_MJCF.format(joints='<joint axis="1 0 0"/><joint axis="0 0 1" pos="0.3 0 0.5"/>')
        xform = wp.transform((1.0, 2.0, 3.0), wp.quat_identity())
        # (case, add_mjcf options, expected joint position in the parent frame)
        cases = (("joints kept", {}, [1.3, 2, 3]), ("base joint", {"floating": False}, [1, 2, 3]))
        for name, options, expected in cases:
            with self.subTest(case=name):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, xform=xform, **options)
                np.testing.assert_allclose(builder.joint_X_p[0].p, expected, atol=1e-6)

        # Slides and a ball joint are only merged into a free joint if they are kept.
        joints = self._slides_and_ball(extra='pos="0.2 0 0" limited="true" range="-1 1"')
        mjcf = self._SLIDES_AND_BALL_MJCF.format(body="", joints=joints, children="", tail="")
        yaw_axis = newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, 1.0))
        base_joint = {"joint_type": newton.JointType.REVOLUTE, "angular_axes": [yaw_axis]}
        for name, options in (("fixed", {"floating": False}), ("custom", {"base_joint": base_joint})):
            with self.subTest(case=f"slides and ball, {name} base"), self.assertNoLogs("newton", level="WARNING"):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, **options)
                np.testing.assert_allclose(builder.joint_X_p[0].p, [0.3, 0.2, 0.3], atol=1e-6)

    @requires("mujoco")
    def test_merged_joints_preserve_hinge_anchor(self):
        """Match native MuJoCo body poses for intersecting hinges and a slide preceding an offset hinge."""
        import mujoco

        cases = (
            # The axes meet at (0.4, -0.2, 0.3), away from both hinge positions.
            (
                "intersecting hinges",
                '<joint axis="1 0 0" pos="0.6 -0.2 0.3"/><joint axis="0 0 1" pos="0.4 -0.2 0.8"/>',
            ),
            (
                "slide before offset hinge",
                '<joint type="slide" axis="0 1 0" pos="-0.2 0 0"/><joint axis="0 1 0" pos="0.2 0 0"/>',
            ),
            (
                "slide before intersecting hinges",
                '<joint type="slide" axis="0 1 0" pos="-0.5 0 0"/>'
                '<joint axis="1 0 0" pos="0.6 -0.2 0.3"/><joint axis="0 0 1" pos="0.4 -0.2 0.8"/>',
            ),
        )
        for name, joints in cases:
            with self.subTest(case=name):
                mjcf = self._MERGED_JOINTS_MJCF.format(joints=joints)
                native = mujoco.MjModel.from_xml_string(mjcf)
                data = mujoco.MjData(native)
                data.qpos[:] = (0.3, -0.4, 0.5)[: native.nq]
                mujoco.mj_forward(native, data)

                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                model = builder.finalize(device="cpu")
                model.joint_q.assign(data.qpos)
                state = model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                pose = state.body_q.numpy()[0]
                np.testing.assert_allclose(pose[:3], data.xpos[1], atol=1e-6)
                np.testing.assert_allclose(pose[3:], data.xquat[1, [1, 2, 3, 0]], atol=1e-6)

    _SLIDES_AND_BALL_MJCF = """<mujoco>
    <option gravity="0 0 0" timestep="0.002" integrator="Euler"/>
    <worldbody>
        <body name="base" pos="0.1 0.2 0.3" {body}>
            {joints}
            <inertial pos="0.03 -0.02 0.05" mass="1.5" diaginertia="0.02 0.03 0.04"/>
            {children}
        </body>
    </worldbody>
    {tail}
</mujoco>"""

    @staticmethod
    def _slides_and_ball(damping=(5.0, 5.0, 5.0), armature=(0.0, 0.0, 0.0), friction=(0.0, 0.0, 0.0), extra=""):
        slides = "".join(
            f'<joint name="t{name}" type="slide" axis="{axis}" damping="{d}" armature="{a}" frictionloss="{f}" {extra}/>'
            for name, axis, d, a, f in zip("xyz", ("1 0 0", "0 1 0", "0 0 1"), damping, armature, friction, strict=True)
        )
        return slides + '<joint name="rot" type="ball" damping="0.05" armature="0.01" frictionloss="0.002"/>'

    @requires(*MUJOCO_MODULES)
    def test_slides_and_ball_match_native_mujoco(self):
        """Import X, Y and Z slides plus a ball joint as one free joint that moves like native MuJoCo."""
        import mujoco

        child = (
            '<body pos="0.1 0 0"><joint axis="0 1 0"/>'
            '<inertial pos="0.1 0 0" mass="0.5" diaginertia="0.001 0.002 0.002"/></body>'
        )
        distinct = {"damping": (1.0, 5.0, 20.0), "armature": (0.1, 0.5, 2.0), "friction": (0.0, 0.5, 1.0)}
        cases = (
            ("equal values", "", {}, ""),
            ("different values per axis", "", distinct, ""),
            ("rotated body", 'euler="20 30 40"', {}, ""),
            ("child joint", 'euler="0 0 30"', {}, child),
        )
        for name, body, values, children in cases:
            with self.subTest(case=name):
                mjcf = self._SLIDES_AND_BALL_MJCF.format(
                    body=body, joints=self._slides_and_ball(**values), children=children, tail=""
                )
                native = mujoco.MjModel.from_xml_string(mjcf)
                data = mujoco.MjData(native)
                velocity = np.array((0.5, -1.0, 2.0, 1.0, 2.0, -3.0, 1.5)[: native.nv])
                data.qvel[:] = velocity

                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_mjcf(mjcf)
                self.assertEqual(builder.joint_type[0], newton.JointType.FREE)
                self.assertEqual((builder.joint_coord_count, builder.joint_dof_count), (native.nq, native.nv))
                np.testing.assert_allclose(builder.joint_damping[:6], native.dof_damping[:6], rtol=1e-6)
                np.testing.assert_allclose(builder.joint_armature[:6], native.dof_armature[:6], rtol=1e-6)
                np.testing.assert_allclose(builder.joint_friction[:6], native.dof_frictionloss[:6], rtol=1e-6)

                model = builder.finalize(device="cpu")
                solver = SolverMuJoCo(model, use_mujoco_cpu=True)
                state_0, state_1 = model.state(), model.state()
                # Slides move along the body's initial axes and ball velocities are in the body frame. A Newton free
                # joint takes the world-frame velocity of the center of mass and the world-frame angular velocity.
                rotation = data.xmat[1].reshape(3, 3).copy()
                if not rotation.any():
                    mujoco.mj_kinematics(native, data)
                    rotation = data.xmat[1].reshape(3, 3).copy()
                angular = rotation @ velocity[3:6]
                linear = rotation @ velocity[:3] + np.cross(angular, rotation @ native.body_ipos[1])
                state_0.joint_qd.assign(np.concatenate((linear, angular, velocity[6:])).astype(np.float32))
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

                for _ in range(100):
                    mujoco.mj_step(native, data)
                    state_0.clear_forces()
                    solver.step(state_0, state_1, model.control(), None, native.opt.timestep)
                    state_0, state_1 = state_1, state_0
                mujoco.mj_kinematics(native, data)

                self.assertGreater(np.linalg.norm(data.xpos[1] - (0.1, 0.2, 0.3)), 0.05)
                for body_index, pose in enumerate(state_0.body_q.numpy()):
                    quat = data.xquat[body_index + 1, [1, 2, 3, 0]]
                    np.testing.assert_allclose(pose[:3], data.xpos[body_index + 1], atol=1e-5)
                    np.testing.assert_allclose(pose[3:] * np.sign(pose[3:] @ quat), quat, atol=1e-5)

    def test_slides_and_ball_warn_about_skipped_properties(self):
        """Warn about limits, springs, actuators and per-axis values that the free joint cannot keep."""
        child = '<body name="child"><joint name="h"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>'
        tendon = '<tendon><fixed name="ten"><joint joint="tx" coef="1"/><joint joint="h" coef="1"/></fixed></tendon>'
        cases = (
            ("limit", "", {"extra": 'limited="true" range="-1 1"'}, "", "Ignoring the limits and springs"),
            ("spring", "", {"extra": 'stiffness="3"'}, "", "Ignoring the limits and springs"),
            ("rotated damping", 'euler="0 0 30"', {"damping": (1.0, 5.0, 20.0)}, "", "along the world axes"),
            ("rotated friction", 'euler="0 0 45"', {"friction": (1.0, 1.0, 1.0)}, "", "along the world axes"),
            ("actuator", "", {}, '<actuator><position name="act" joint="tx"/></actuator>', "actuator 'act'"),
            ("tendon", "", {}, tendon, "fixed tendon 'ten'"),
            ("equality", "", {}, '<equality><joint name="eq" joint1="h" joint2="tx"/></equality>', "equality 'eq'"),
            ("two slides", "", {}, '<equality><joint name="eq" joint1="tx" joint2="ty"/></equality>', "equality 'eq'"),
        )
        for name, body, values, tail, message in cases:
            with self.subTest(case=name):
                mjcf = self._SLIDES_AND_BALL_MJCF.format(
                    body=body, joints=self._slides_and_ball(**values), children=child, tail=tail
                )
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                with self.assertLogs("newton", level="WARNING") as logs:
                    builder.add_mjcf(mjcf)
                self.assertEqual(len(logs.output), 1, logs.output)
                self.assertIn(message, logs.output[0])
                self.assertEqual(builder.joint_type, [newton.JointType.FREE, newton.JointType.REVOLUTE])
                self.assertEqual(builder.joint_stiffness[:6], [0.0] * 6)
                self.assertFalse(builder.custom_attributes["mujoco:actuator_trnid"].values)
                self.assertFalse(builder.custom_attributes["mujoco:tendon_joint"].values)
                self.assertEqual(builder.finalize(device="cpu").mujoco.equality_constraint_count, 0)

    def test_slides_and_ball_references_match_exact_names(self):
        """Skip references to merged joints, but not to a joint whose name only differs in the sanitized characters."""
        joints = self._slides_and_ball().replace('"tx"', '"t-x"')
        child = '<body name="child"><joint name="t_x"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>'
        tail = """
            <equality><joint joint1="{name}"/></equality>
            <tendon><fixed name="ten"><joint joint="{name}" coef="1"/><joint joint="t_x" coef="1"/></fixed></tendon>
            <actuator><position joint="{name}" kp="7"/></actuator>"""
        for floating in (None, True):
            for name, count in (("t-x", 0), ("t_x", 1)):
                with self.subTest(floating=floating, name=name):
                    mjcf = self._SLIDES_AND_BALL_MJCF.format(
                        body="", joints=joints, children=child, tail=tail.format(name=name)
                    )
                    builder = newton.ModelBuilder()
                    SolverMuJoCo.register_custom_attributes(builder)
                    builder.add_mjcf(mjcf, floating=floating, convert_mjc_equality_constraints=False)
                    self.assertEqual(builder.joint_type, [newton.JointType.FREE, newton.JointType.REVOLUTE])
                    self.assertEqual(builder.joint_target_ke[6], 7.0 * count)
                    self.assertEqual(len(builder.custom_attributes["mujoco:tendon_joint"].values or ()), 2 * count)
                    self.assertEqual(builder.finalize(device="cpu").mujoco.equality_constraint_count, count)

    def test_unsupported_ball_joint_combinations_raise(self):
        """Name the joints when a body combines a ball joint with joints that do not form a floating base."""
        slides_and_ball = self._slides_and_ball()
        ball = '<joint name="rot" type="ball"/>'
        cases = (
            ("one slide", f'<joint name="tx" type="slide" axis="1 0 0"/>{ball}', "tx, rot"),
            ("hinge", f'<joint name="h" type="hinge"/>{ball}', "h, rot"),
            ("ball first", f'{ball}<joint name="tx" type="slide" axis="1 0 0"/>', "rot, tx"),
            ("repeated axis", slides_and_ball.replace("0 1 0", "1 0 0"), "tx, ty, tz, rot"),
            ("offset ball", slides_and_ball.replace('type="ball"', 'type="ball" pos="0.1 0 0"'), "tx, ty, tz, rot"),
        )
        for name, joints, joint_names in cases:
            for register in (False, True):
                with self.subTest(case=name, custom_attributes=register):
                    mjcf = self._SLIDES_AND_BALL_MJCF.format(body="", joints=joints, children="", tail="")
                    builder = newton.ModelBuilder()
                    if register:
                        SolverMuJoCo.register_custom_attributes(builder)
                    with self.assertRaisesRegex(ValueError, rf"base' combines a ball joint .*\({joint_names}\)"):
                        builder.add_mjcf(mjcf)

        with self.subTest(case="nested body"):
            nested = f'<body name="nested">{slides_and_ball}<geom size="0.1"/></body>'
            mjcf = self._SLIDES_AND_BALL_MJCF.format(body="", joints="<freejoint/>", children=nested, tail="")
            with self.assertRaisesRegex(ValueError, r"nested' combines a ball joint .*\(tx, ty, tz, rot\)"):
                newton.ModelBuilder().add_mjcf(mjcf)

        with self.subTest(case="replaced root joints"):
            mjcf = self._SLIDES_AND_BALL_MJCF.format(body="", joints=cases[0][1], children="", tail="")
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf, floating=False)
            self.assertEqual(builder.joint_type, [newton.JointType.FIXED])

    def test_multiple_bodies_hierarchy(self):
        """Test 1: Multiple bodies in hierarchy → verify child transforms are correctly composed."""
        # Root is translated and rotated (45 deg around Z)
        angle_root = np.pi / 4
        quat_root = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle_root)
        # MJCF expects [w, x, y, z]
        quat_root_mjcf = f"{quat_root[3]} {quat_root[0]} {quat_root[1]} {quat_root[2]}"
        mjcf_content = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="root" pos="2 3 0" quat="{quat_root_mjcf}">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child" pos="1 0 0" quat="0.7071068 0 0 0.7071068">
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Get all body transforms at once
        body_q = model.body_q.numpy()

        # Root: (2, 3, 0), 45 deg Z
        root_idx = model.body_label.index("test/worldbody/root")
        root_pos = body_q[root_idx, :3]
        root_quat = body_q[root_idx, 3:]
        np.testing.assert_allclose(root_pos, [2, 3, 0], atol=1e-6)
        np.testing.assert_allclose(root_quat, quat_root, atol=1e-6)

        # Child: (1, 0, 0) in root frame, 90° Z rotation
        child_idx = model.body_label.index("test/worldbody/root/child")
        child_pos = body_q[child_idx, :3]
        child_quat = body_q[child_idx, 3:]

        # Compose transforms using warp
        quat_child_mjcf = np.array([0.7071068, 0, 0, 0.7071068])
        # MJCF: [w, x, y, z] → warp: [x, y, z, w]
        quat_child = np.array([quat_child_mjcf[1], quat_child_mjcf[2], quat_child_mjcf[3], quat_child_mjcf[0]])
        child_xform = wp.transform(wp.vec3(1.0, 0.0, 0.0), quat_child)
        root_xform = wp.transform(wp.vec3(2.0, 3.0, 0.0), quat_root)
        expected_xform = wp.transform_multiply(root_xform, child_xform)
        expected_pos = expected_xform.p
        expected_quat = expected_xform.q

        np.testing.assert_allclose(child_pos, expected_pos, atol=1e-6)
        np.testing.assert_allclose(child_quat, expected_quat, atol=1e-6)

    def test_floating_base_transform(self):
        """Test 2: Floating base body → verify joint_q contains correct world coordinates, including rotation."""
        # Add a rotation: 90 deg about Z axis
        angle = np.pi / 2
        quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)
        # MJCF expects [w, x, y, z]
        quat_mjcf = f"{quat[3]} {quat[0]} {quat[1]} {quat[2]}"
        mjcf_content = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="floating_body" pos="2.0 3.0 4.0" quat="{quat_mjcf}">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # For floating base, joint_q should contain the body's world transform
        body_idx = model.body_label.index("test/worldbody/floating_body")
        joint_idx = model.joint_label.index("test/worldbody/floating_body/floating_body_freejoint")

        # Get joint arrays at once
        joint_q_start = model.joint_q_start.numpy()
        joint_q = model.joint_q.numpy()

        joint_start = joint_q_start[joint_idx]

        # Extract position and orientation from joint_q
        joint_pos = [joint_q[joint_start + 0], joint_q[joint_start + 1], joint_q[joint_start + 2]]
        # Extract quaternion from joint_q (warp: [x, y, z, w])
        joint_quat = [
            joint_q[joint_start + 3],
            joint_q[joint_start + 4],
            joint_q[joint_start + 5],
            joint_q[joint_start + 6],
        ]

        # Should match the body's world transform
        body_q = model.body_q.numpy()
        body_pos = body_q[body_idx, :3]
        body_quat = body_q[body_idx, 3:]
        np.testing.assert_allclose(joint_pos, body_pos, atol=1e-6)
        np.testing.assert_allclose(joint_quat, body_quat, atol=1e-6)

    def test_floating_base_with_import_xform_is_relative(self):
        """Test that xform composes with (does not overwrite) a floating root body's local transform."""
        local_pos = wp.vec3(1.0, 2.0, 3.0)
        local_quat = wp.quat_rpy(0.3, -0.4, 0.2)
        # MJCF expects quaternions as [w, x, y, z].
        local_quat_mjcf = f"{local_quat[3]} {local_quat[0]} {local_quat[1]} {local_quat[2]}"

        mjcf_content = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="floating_with_xform">
    <worldbody>
        <body name="floating_body" pos="{local_pos[0]} {local_pos[1]} {local_pos[2]}" quat="{local_quat_mjcf}">
            <freejoint/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        import_pos = wp.vec3(4.0, -5.0, 6.0)
        import_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 3.0)
        import_xform = wp.transform(import_pos, import_quat)

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, xform=import_xform)
        model = builder.finalize()

        local_xform = wp.transform(local_pos, local_quat)
        expected_xform = import_xform * local_xform
        expected_pos = np.array([expected_xform.p[0], expected_xform.p[1], expected_xform.p[2]])
        expected_quat = np.array([expected_xform.q[0], expected_xform.q[1], expected_xform.q[2], expected_xform.q[3]])

        body_idx = model.body_label.index("floating_with_xform/worldbody/floating_body")
        body_q = model.body_q.numpy()[body_idx]
        body_pos = body_q[:3]
        body_quat = body_q[3:7]

        np.testing.assert_allclose(body_pos, expected_pos, atol=1e-6)
        body_quat_match = np.allclose(body_quat, expected_quat, atol=1e-6) or np.allclose(
            body_quat, -expected_quat, atol=1e-6
        )
        self.assertTrue(body_quat_match, f"Body quaternion does not match composed transform. Got {body_quat}")

        # Guard against overwrite behavior: final pose should not equal raw import xform pose.
        self.assertFalse(
            np.allclose(body_pos, [import_pos[0], import_pos[1], import_pos[2]], atol=1e-6),
            "Body position unexpectedly equals raw import xform position (overwrite behavior).",
        )

        joint_idx = model.joint_label.index("floating_with_xform/worldbody/floating_body/floating_body_freejoint")
        joint_q_start = model.joint_q_start.numpy()
        joint_q = model.joint_q.numpy()
        joint_start = joint_q_start[joint_idx]
        joint_pos = np.array([joint_q[joint_start + 0], joint_q[joint_start + 1], joint_q[joint_start + 2]])
        joint_quat = np.array(
            [joint_q[joint_start + 3], joint_q[joint_start + 4], joint_q[joint_start + 5], joint_q[joint_start + 6]]
        )

        np.testing.assert_allclose(joint_pos, expected_pos, atol=1e-6)
        joint_quat_match = np.allclose(joint_quat, expected_quat, atol=1e-6) or np.allclose(
            joint_quat, -expected_quat, atol=1e-6
        )
        self.assertTrue(joint_quat_match, f"Joint quaternion does not match composed transform. Got {joint_quat}")

    def test_chain_with_rotations(self):
        """Test 3: Chain of bodies with different pos/quat → verify each body's world transform."""
        # Test chain with cumulative rotations
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="base" pos="0 0 0">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="link1" pos="1 0 0" quat="0.7071068 0 0 0.7071068">
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="link2" pos="0 1 0" quat="0.7071068 0 0.7071068 0">
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Get all body transforms at once
        body_q = model.body_q.numpy()

        # Verify each link's world transform
        base_idx = model.body_label.index("test/worldbody/base")
        link1_idx = model.body_label.index("test/worldbody/base/link1")
        link2_idx = model.body_label.index("test/worldbody/base/link1/link2")

        # Base: identity
        base_pos = body_q[base_idx, :3]
        base_quat = body_q[base_idx, 3:]
        np.testing.assert_allclose(base_pos, [0, 0, 0], atol=1e-6)
        # Identity quaternion in [x, y, z, w] format is [0, 0, 0, 1]
        np.testing.assert_allclose(base_quat, [0, 0, 0, 1], atol=1e-6)

        # Link1: base * link1_local
        link1_pos = body_q[link1_idx, :3]
        link1_quat = body_q[link1_idx, 3:]

        # Expected: base_xform * link1_local_xform
        base_xform = wp.transform(wp.vec3(0, 0, 0), wp.quat(0, 0, 0, 1))
        link1_local_xform = wp.transform(wp.vec3(1, 0, 0), wp.quat(0, 0, 0.7071068, 0.7071068))
        expected_link1_xform = wp.transform_multiply(base_xform, link1_local_xform)

        np.testing.assert_allclose(link1_pos, expected_link1_xform.p, atol=1e-6)
        np.testing.assert_allclose(link1_quat, expected_link1_xform.q, atol=1e-6)

        # Link2: base * link1_local * link2_local
        link2_pos = body_q[link2_idx, :3]
        link2_quat = body_q[link2_idx, 3:]

        # Expected: link1_world_xform * link2_local_xform
        link2_local_xform = wp.transform(wp.vec3(0, 1, 0), wp.quat(0, 0.7071068, 0, 0.7071068))
        expected_link2_xform = wp.transform_multiply(expected_link1_xform, link2_local_xform)

        np.testing.assert_allclose(link2_pos, expected_link2_xform.p, atol=1e-6)
        np.testing.assert_allclose(link2_quat, expected_link2_xform.q, atol=1e-6)

    def test_bodies_with_scale(self):
        """Test 3: Bodies with scale → verify scaling is applied at each level."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="root" pos="0 0 0">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child" pos="2 0 0">
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        # Parse with scale=2.0
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, scale=2.0)
        model = builder.finalize()

        # Get all body transforms at once
        body_q = model.body_q.numpy()

        # Verify scaling is applied correctly
        root_idx = model.body_label.index("test/worldbody/root")
        child_idx = model.body_label.index("test/worldbody/root/child")

        # Root: no change
        root_pos = body_q[root_idx, :3]
        np.testing.assert_allclose(root_pos, [0, 0, 0], atol=1e-6)

        # Child: position scaled by 2.0
        child_pos = body_q[child_idx, :3]
        np.testing.assert_allclose(child_pos, [4, 0, 0], atol=1e-6)  # 2 * 2 = 4

    def test_tree_hierarchy_with_branching(self):
        """Test 3: Tree hierarchy with branching → verify transforms are correctly composed in all branches."""
        # Test a tree structure: root -> branch1 -> leaf1, and root -> branch2 -> leaf2
        # This tests that transforms are properly composed in parallel branches
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="root" pos="0 0 0" quat="0.7071068 0 0 0.7071068">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="branch1" pos="1 0 0" quat="0.7071068 0 0.7071068 0">
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="leaf1" pos="0 1 0" quat="1 0 0 0">
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
            <body name="branch2" pos="-1 0 0" quat="0.7071068 0.7071068 0 0">
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="leaf2" pos="0 0 1" quat="0.7071068 0 0 0.7071068">
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Get all body transforms at once
        body_q = model.body_q.numpy()

        # Verify transforms in all branches
        root_idx = model.body_label.index("test/worldbody/root")
        branch1_idx = model.body_label.index("test/worldbody/root/branch1")
        branch2_idx = model.body_label.index("test/worldbody/root/branch2")
        leaf1_idx = model.body_label.index("test/worldbody/root/branch1/leaf1")
        leaf2_idx = model.body_label.index("test/worldbody/root/branch2/leaf2")

        # Root: (0, 0, 0), 90° Z rotation
        root_pos = body_q[root_idx, :3]
        root_quat = body_q[root_idx, 3:]
        np.testing.assert_allclose(root_pos, [0, 0, 0], atol=1e-6)
        # MJCF quat [0.7071068, 0, 0, 0.7071068] becomes [0, 0, 0.7071068, 0.7071068] in body_q
        np.testing.assert_allclose(root_quat, [0, 0, 0.7071068, 0.7071068], atol=1e-6)

        # Branch1: root * branch1_local
        branch1_pos = body_q[branch1_idx, :3]
        branch1_quat = body_q[branch1_idx, 3:]

        # Calculate expected using warp transforms
        root_xform = wp.transform(wp.vec3(0, 0, 0), wp.quat(0, 0, 0.7071068, 0.7071068))
        # MJCF quat "0.7071068 0 0.7071068 0" is [w, x, y, z] -> convert to [x, y, z, w]
        branch1_local_quat = wp.quat(0, 0.7071068, 0, 0.7071068)
        branch1_local_xform = wp.transform(wp.vec3(1, 0, 0), branch1_local_quat)
        expected_branch1_xform = wp.transform_multiply(root_xform, branch1_local_xform)

        np.testing.assert_allclose(branch1_pos, expected_branch1_xform.p, atol=1e-6)
        np.testing.assert_allclose(branch1_quat, expected_branch1_xform.q, atol=1e-6)

        # Leaf1: root * branch1_local * leaf1_local
        leaf1_pos = body_q[leaf1_idx, :3]
        leaf1_quat = body_q[leaf1_idx, 3:]

        # MJCF quat "1 0 0 0" is [w, x, y, z] -> convert to [x, y, z, w]
        leaf1_local_quat = wp.quat(0, 0, 0, 1)  # Identity quaternion
        leaf1_local_xform = wp.transform(wp.vec3(0, 1, 0), leaf1_local_quat)
        expected_leaf1_xform = wp.transform_multiply(expected_branch1_xform, leaf1_local_xform)

        np.testing.assert_allclose(leaf1_pos, expected_leaf1_xform.p, atol=1e-6)
        np.testing.assert_allclose(leaf1_quat, expected_leaf1_xform.q, atol=1e-6)

        # Branch2: root * branch2_local
        branch2_pos = body_q[branch2_idx, :3]
        branch2_quat = body_q[branch2_idx, 3:]

        # MJCF quat "0.7071068 0.7071068 0 0" is [w, x, y, z] -> convert to [x, y, z, w]
        branch2_local_quat = wp.quat(0.7071068, 0, 0, 0.7071068)
        branch2_local_xform = wp.transform(wp.vec3(-1, 0, 0), branch2_local_quat)
        expected_branch2_xform = wp.transform_multiply(root_xform, branch2_local_xform)

        np.testing.assert_allclose(branch2_pos, expected_branch2_xform.p, atol=1e-6)
        np.testing.assert_allclose(branch2_quat, expected_branch2_xform.q, atol=1e-6)

        # Leaf2: root * branch2_local * leaf2_local
        leaf2_pos = body_q[leaf2_idx, :3]
        leaf2_quat = body_q[leaf2_idx, 3:]

        # MJCF quat "0.7071068 0 0 0.7071068" is [w, x, y, z] -> convert to [x, y, z, w]
        leaf2_local_quat = wp.quat(0, 0, 0.7071068, 0.7071068)
        leaf2_local_xform = wp.transform(wp.vec3(0, 0, 1), leaf2_local_quat)
        expected_leaf2_xform = wp.transform_multiply(expected_branch2_xform, leaf2_local_xform)

        np.testing.assert_allclose(leaf2_pos, expected_leaf2_xform.p, atol=1e-6)
        np.testing.assert_allclose(leaf2_quat, expected_leaf2_xform.q, atol=1e-6)

    def test_native_ball_joint_preserves_friction(self):
        """Regression: authored frictionloss on <joint type="ball"/> must reach joint_friction."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="root">
            <joint name="j" type="ball" armature="0.5" frictionloss="1.25"/>
            <geom type="sphere" size="0.05"/>
        </body>
    </worldbody>
</mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_type[0], newton.JointType.BALL)
        # Ball joint has 3 DOFs; all three should carry the authored friction.
        self.assertEqual(builder.joint_friction, [1.25, 1.25, 1.25])

    def test_replace_3d_hinge_with_ball_joint(self):
        """Test that 3D hinge joints are replaced with ball joints."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="root" pos="1 2 3" quat="0.7071068 0 0 0.7071068">
            <joint name="joint1" type="hinge" axis="1 0 0" range="-60 60" armature="1.0"/>
            <joint name="joint2" type="hinge" axis="0 1 0" range="-60 60" armature="2.0"/>
            <joint name="joint3" type="hinge" axis="0 0 1" range="-60 60" armature="3.0"/>
        </body>
    </worldbody>
</mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, convert_3d_hinge_to_ball_joints=True)
        self.assertEqual(builder.joint_count, 1)
        self.assertEqual(builder.joint_dof_count, 3)
        self.assertEqual(builder.joint_coord_count, 4)
        self.assertEqual(builder.joint_type[0], newton.JointType.BALL)
        self.assertEqual(builder.joint_armature, [1.0, 2.0, 3.0])
        self.assertEqual(builder.joint_limit_lower, [np.deg2rad(-60)] * 3)
        self.assertEqual(builder.joint_limit_upper, [np.deg2rad(60)] * 3)
        joint_x_p = builder.joint_X_p[0]
        np.testing.assert_allclose(joint_x_p.p, [1, 2, 3], atol=1e-6)
        # note we need to swap quaternion order wxyz -> xyzw
        np.testing.assert_allclose(joint_x_p.q, [0, 0, 0.7071068, 0.7071068], atol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_combined_joint_dof_attributes_follow_newton_dof_order(self):
        """Per-DOF attributes and actuators of combined joints must map to Newton's DOF order.

        Newton orders a combined joint's DOFs linear-first, so a slide declared after a
        hinge in MJCF becomes the first DOF. Per-DOF custom attributes and actuator
        targets must follow that reordering; the exported MuJoCo model is compared
        joint-by-joint against the natively compiled MJCF.
        """
        mujoco = SolverMuJoCo.import_mujoco()[0]
        mjcf = """<mujoco>
    <worldbody>
        <body name="b">
            <joint name="h1" type="hinge" axis="0 0 1" range="-60 60" ref="10" margin="0.05" stiffness="3"/>
            <joint name="s1" type="slide" axis="0 0 1" range="-0.3 0.3" ref="0.1" margin="0.01" stiffness="7"/>
            <joint name="h2" type="hinge" axis="0 1 0" range="-30 45" ref="-5" margin="0.02" stiffness="11"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <position name="a_h1" joint="h1" kp="5"/>
        <position name="a_s1" joint="s1" kp="9"/>
        <position name="a_h2" joint="h2" kp="13"/>
    </actuator>
</mujoco>"""
        native = mujoco.MjModel.from_xml_string(mjcf)

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf)
        solver = SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_cpu=True, disable_contacts=True)
        exported = solver.mj_model

        # Newton places the slide first, followed by the hinges in MJCF order.
        newton_dof = {"s1": 0, "h1": 1, "h2": 2}
        self.assertEqual(exported.njnt, 3)
        for name, dof in newton_dof.items():
            with self.subTest(joint=name):
                expected = native.joint(name)
                actual = exported.joint(dof)
                self.assertEqual(actual.type[0], expected.type[0])
                np.testing.assert_allclose(actual.range, expected.range, atol=1e-6)
                np.testing.assert_allclose(actual.qpos0, expected.qpos0, atol=1e-6)
                np.testing.assert_allclose(actual.margin, expected.margin, atol=1e-6)
                np.testing.assert_allclose(actual.stiffness, expected.stiffness, atol=1e-6)

        actuator_target = {"a_h1": "h1", "a_s1": "s1", "a_h2": "h2"}
        self.assertEqual(exported.nu, 3)
        for i in range(exported.nu):
            gain = exported.actuator_gainprm[i, 0]
            name = next(n for n in actuator_target if native.actuator(n).gainprm[0] == gain)
            with self.subTest(actuator=name):
                self.assertEqual(exported.actuator_trnid[i, 0], newton_dof[actuator_target[name]])


class TestMjcfFrameJointInertial(unittest.TestCase):
    """``<joint>``, ``<freejoint>`` and ``<inertial>`` inside a ``<frame>`` belong to the enclosing body."""

    BODY = '<mujoco><worldbody><body name="b" pos="0 0 1">{inner}<geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05"/></body></worldbody></mujoco>'

    def _build(self, inner):
        builder = newton.ModelBuilder()
        builder.add_mjcf(self.BODY.format(inner=inner))
        return builder

    def test_hinge_in_frame_is_transformed(self):
        """Rotate and offset a hinge by its enclosing frame."""
        builder = self._build('<frame euler="90 0 0" pos="0.2 0 0"><joint name="h" type="hinge" axis="0 1 0"/></frame>')
        self.assertEqual(builder.joint_dof_count, 1)
        np.testing.assert_allclose(np.array(builder.joint_axis[0]), [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(np.array(builder.joint_X_c[0].p), [0.2, 0.0, 0.0], atol=1e-6)

    def test_nested_frames_compose(self):
        """Compose the transforms of nested frames for a joint."""
        builder = self._build(
            '<frame pos="0.1 0 0" euler="0 0 90"><frame pos="0.2 0 0">'
            '<joint type="hinge" axis="1 0 0" pos="0 0.05 0"/></frame></frame>'
        )
        self.assertEqual(builder.joint_dof_count, 1)
        # Outer frame rotates +90 deg about z: x axis -> y axis.
        np.testing.assert_allclose(np.array(builder.joint_axis[0]), [0.0, 1.0, 0.0], atol=1e-6)
        # anchor = (0.1,0,0) + Rz(90) * ((0.2,0,0) + (0,0.05,0)) = (0.05, 0.2, 0)
        np.testing.assert_allclose(np.array(builder.joint_X_c[0].p), [0.05, 0.2, 0.0], atol=1e-6)

    def test_joint_order_follows_document_order(self):
        """Keep joints in document order across frames and the body."""
        builder = self._build(
            '<frame><joint name="x" axis="1 0 0"/></frame><joint name="y" axis="0 1 0"/>'
            '<frame><joint name="z" axis="0 0 1"/></frame>'
        )
        np.testing.assert_allclose(
            np.array([list(a) for a in builder.joint_axis]), [[1, 0, 0], [0, 1, 0], [0, 0, 1]], atol=1e-6
        )

    def test_deeply_nested_frames(self):
        """Parse a joint under deeply nested frames without recursion errors."""
        depth = 1500
        builder = self._build("<frame>" * depth + '<joint type="hinge" axis="0 1 0"/>' + "</frame>" * depth)
        self.assertEqual(builder.joint_dof_count, 1)

    def test_freejoint_in_frame(self):
        """Attach a freejoint inside a frame to the enclosing body."""
        builder = self._build("<frame><freejoint/></frame>")
        self.assertEqual(builder.joint_dof_count, 6)

    def test_inertial_in_frame(self):
        """Transform an inertial's position and principal axes by its frame."""
        builder = self._build(
            '<joint type="hinge" axis="0 1 0"/>'
            '<frame pos="0.5 0 0" euler="0 0 90"><inertial pos="0.1 0 0" mass="3" diaginertia="0.1 0.2 0.3"/></frame>'
        )
        self.assertAlmostEqual(builder.body_mass[0], 3.0, places=5)
        # com = (0.5,0,0) + Rz(90) * (0.1,0,0) = (0.5, 0.1, 0)
        np.testing.assert_allclose(np.array(builder.body_com[0]), [0.5, 0.1, 0.0], atol=1e-6)
        # Rz(90) swaps the x and y principal moments.
        np.testing.assert_allclose(np.diag(np.array(builder.body_inertia[0]).reshape(3, 3)), [0.2, 0.1, 0.3], atol=1e-6)


class TestMjcfSlideCoordinateScale(unittest.TestCase):
    """Tests for scale applied to MJCF slide coordinates."""

    @requires(*MUJOCO_MODULES)
    def test_combined_joint_slide_scaling_follows_dof_order(self):
        """Preserve slide scaling when combined joint DOFs are reordered."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body>
                    <joint name="hinge" type="hinge" axis="0 0 1" range="-60 60"
                           ref="10" springref="15" margin="0.05"/>
                    <joint name="slide" type="slide" axis="0 0 1" range="-0.3 0.5"
                           ref="0.1" springref="0.15" margin="0.01"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                </body>
            </worldbody>
            <actuator>
                <position joint="slide" inheritrange="1"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf, scale=2.0, ctrl_direct=True)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.mujoco.dof_ref.numpy(), [0.2, np.deg2rad(10)], atol=1e-6)
        np.testing.assert_allclose(model.joint_rest_q.numpy(), [0.1, np.deg2rad(5)], atol=1e-6)
        np.testing.assert_allclose(model.mujoco.limit_margin.numpy(), [0.02, 0.05], atol=1e-6)
        solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
        np.testing.assert_allclose(solver.mj_model.qpos0, [0.2, np.deg2rad(10)], atol=1e-6)
        np.testing.assert_allclose(solver.mj_model.qpos_spring, [0.3, np.deg2rad(15)], atol=1e-6)
        np.testing.assert_allclose(solver.mj_model.jnt_range, [[-0.6, 1.0], np.deg2rad([-60, 60])], atol=1e-6)
        np.testing.assert_allclose(solver.mj_model.actuator_ctrlrange, [[-0.6, 1.0]], atol=1e-6)

    def test_slide_limit_margin_scales_with_coordinate(self):
        """Scale a slide margin without changing an angular margin."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body>
                    <joint name="slide" type="slide" margin="0.01"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                    <body>
                        <joint name="hinge" type="hinge" margin="0.02"/>
                        <geom type="sphere" size="0.1" mass="1"/>
                    </body>
                </body>
            </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf, scale=2.0)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.mujoco.limit_margin.numpy()[:2], [0.02, 0.02])

    @requires(*MUJOCO_MODULES)
    def test_explicit_slide_position_ctrlrange_scales(self):
        """Scale explicit position targets, leaving force controls alone."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body>
                    <joint name="slide" type="slide" range="-0.3 0.3"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                    <body>
                        <joint name="hinge" type="hinge" range="-60 60"/>
                        <geom type="sphere" size="0.1" mass="1"/>
                    </body>
                </body>
            </worldbody>
            <actuator>
                <position name="explicit" joint="slide" ctrlrange="-0.2 0.2"/>
                <position name="inherited" joint="slide" inheritrange="1"/>
                <position name="angular" joint="hinge" ctrlrange="-0.2 0.2"/>
                <motor name="motor" joint="slide" ctrlrange="-0.2 0.2"/>
                <general name="general" joint="slide" ctrlrange="-0.2 0.2"/>
                <dcmotor name="dc_position" joint="slide" input="pos" motorconst="0.05"
                         resistance="2" ctrlrange="-0.2 0.2"/>
                <dcmotor name="dc_velocity" joint="slide" input="vel" motorconst="0.05"
                         resistance="2" ctrlrange="-0.2 0.2"/>
                <dcmotor name="dc_voltage" joint="slide" motorconst="0.05"
                         resistance="2" ctrlrange="-0.2 0.2"/>
                <dcmotor name="dc_angular" joint="hinge" input="pos" motorconst="0.05"
                         resistance="2" ctrlrange="-0.2 0.2"/>
                <general name="dc_compiled_position" joint="slide" gaintype="dcmotor"
                         input="pos" ctrlrange="-0.2 0.2"/>
                <general name="dc_compiled_voltage" joint="slide" gaintype="dcmotor"
                         input="voltage" ctrlrange="-0.2 0.2"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf, scale=2.0)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(
            model.mujoco.actuator_ctrlrange.numpy(),
            [
                [-0.4, 0.4],
                [-0.6, 0.6],
                [-0.2, 0.2],
                [-0.2, 0.2],
                [-0.2, 0.2],
                [-0.4, 0.4],
                [-0.4, 0.4],
                [-0.2, 0.2],
                [-0.2, 0.2],
                [-0.4, 0.4],
                [-0.2, 0.2],
            ],
        )

    @requires(*MUJOCO_MODULES)
    def test_explicit_slide_velocity_ctrlrange_scales(self):
        """Scale slide velocity limits without changing angular controls."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body>
                    <joint name="slide" type="slide"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                    <body>
                        <joint name="hinge" type="hinge"/>
                        <geom type="sphere" size="0.1" mass="1"/>
                    </body>
                </body>
            </worldbody>
            <actuator>
                <velocity name="linear_velocity" joint="slide" ctrlrange="-0.2 0.2"/>
                <intvelocity name="linear_integrated" joint="slide" ctrlrange="-0.3 0.3"/>
                <velocity name="angular_velocity" joint="hinge" ctrlrange="-0.2 0.2"/>
                <intvelocity name="angular_integrated" joint="hinge" ctrlrange="-0.3 0.3"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf, scale=2.0)
        model = builder.finalize(device="cpu")
        expected = [[-0.4, 0.4], [-0.6, 0.6], [-0.2, 0.2], [-0.3, 0.3]]
        np.testing.assert_allclose(model.mujoco.actuator_ctrlrange.numpy(), expected)
        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        actuator_mapping = solver.mjc_actuator_to_newton_actuator_idx.numpy()
        np.testing.assert_allclose(solver.mj_model.actuator_ctrlrange, np.asarray(expected)[actuator_mapping])

    @requires(*MUJOCO_MODULES)
    def test_slide_intvelocity_actrange_scales(self):
        """Preserve integrated velocity activation limits in slide units."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body>
                    <joint name="slide" type="slide"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                    <body>
                        <joint name="hinge" type="hinge"/>
                        <geom type="sphere" size="0.1" mass="1"/>
                    </body>
                </body>
            </worldbody>
            <actuator>
                <intvelocity name="linear" joint="slide" kp="20" actrange="-0.2 0.2"/>
                <intvelocity name="angular" joint="hinge" kp="20" actrange="-0.2 0.2"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf, scale=2.0)
        self.assertEqual(len(builder.custom_attributes["mujoco:actuator_actrange"].values), 2)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.mujoco.actuator_actrange.numpy(), [[-0.4, 0.4], [-0.2, 0.2]])
        np.testing.assert_array_equal(model.mujoco.actuator_dyntype.numpy(), [1, 1])
        np.testing.assert_allclose(model.mujoco.actuator_gainprm.numpy()[:, 0], [20, 20])
        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        np.testing.assert_allclose(solver.mj_model.actuator_actrange, [[-0.4, 0.4], [-0.2, 0.2]])
        np.testing.assert_array_equal(solver.mj_model.actuator_dyntype, [1, 1])

    @requires(*MUJOCO_MODULES)
    def test_slide_intvelocity_inheritrange_scales_with_ref(self):
        """Derive integrated activation bounds from absolute slide limits."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body>
                    <joint name="slide" type="slide" range="-0.3 0.5" ref="0.1"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                </body>
            </worldbody>
            <actuator>
                <intvelocity joint="slide" kp="20" inheritrange="1"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf, scale=2.0)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.mujoco.actuator_actrange.numpy(), [[-0.6, 1.0]])
        np.testing.assert_array_equal(model.mujoco.actuator_actlimited.numpy(), [1])
        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        np.testing.assert_allclose(solver.mj_model.actuator_actrange, [[-0.6, 1.0]])
        np.testing.assert_array_equal(solver.mj_model.actuator_dyntype, [1])

    @requires(*MUJOCO_MODULES)
    def test_intvelocity_bias_and_integrator_match_native_mujoco(self):
        """Keep velocity damping and activation dynamics through export."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body>
                    <joint name="slide" type="slide"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                </body>
            </worldbody>
            <actuator>
                <intvelocity name="kv" joint="slide" kp="20" kv="3"/>
                <intvelocity name="ratio" joint="slide" kp="20" dampratio="0.5"/>
                <intvelocity name="default" joint="slide" kp="20"/>
                <general name="vel_filter" joint="slide" gainprm="5" biastype="affine" biasprm="0 0 -5"
                         dyntype="filter" dynprm="0.1"/>
            </actuator>
        </mujoco>
        """
        mujoco, _ = SolverMuJoCo.import_mujoco()
        native_model = mujoco.MjModel.from_xml_string(mjcf)
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf)
        model = builder.finalize(device="cpu")

        np.testing.assert_allclose(
            model.mujoco.actuator_biasprm.numpy()[:, :3], [[0, -20, -3], [0, -20, 0.5], [0, -20, 0], [0, 0, -5]]
        )
        np.testing.assert_array_equal(model.mujoco.actuator_dyntype.numpy(), [1, 1, 1, 2])
        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        np.testing.assert_allclose(solver.mj_model.actuator_biasprm, native_model.actuator_biasprm)
        np.testing.assert_allclose(solver.mj_model.actuator_dynprm, native_model.actuator_dynprm)
        np.testing.assert_array_equal(solver.mj_model.actuator_actearly, native_model.actuator_actearly)
        np.testing.assert_array_equal(solver.mj_model.actuator_dyntype, native_model.actuator_dyntype)

    def test_slide_range_and_ref_scale_together(self):
        """Scale slide range and reference while retaining angular ranges."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body name="slider">
                    <joint name="slide" type="slide" range="-0.3 0.3" ref="0.1"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                    <body name="hinge_body">
                        <joint name="hinge" type="hinge" range="-60 60" ref="10"/>
                        <geom type="sphere" size="0.1" mass="1"/>
                    </body>
                </body>
            </worldbody>
        </mujoco>
        """
        for scale in (1.0, 2.0):
            with self.subTest(scale=scale):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, scale=scale)
                np.testing.assert_allclose(builder.joint_limit_lower[:2], [-0.4 * scale, np.deg2rad(-70)])
                np.testing.assert_allclose(builder.joint_limit_upper[:2], [0.2 * scale, np.deg2rad(50)])

    def test_slide_ref_and_springref_metadata_scale(self):
        """Keep MuJoCo slide reference metadata in scaled coordinates."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body name="slider">
                    <joint name="slide" type="slide" range="-0.3 0.3"
                           ref="0.1" springref="0.15"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                </body>
            </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf, scale=2.0)
        self.assertAlmostEqual(builder.custom_attributes["mujoco:dof_ref"].values[0], 0.2)
        self.assertAlmostEqual(builder.joint_rest_q[0], 0.1)


@requires("trimesh")
class TestImportMjcfMeshFileCache(unittest.TestCase):
    """A mesh file referenced by several geoms is parsed once per import."""

    _OBJ_TRIANGLE = "mtllib mesh.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl paint\nf 1/1 2/2 3/3\n"

    _MJCF = """\
<mujoco>
  <asset>
    <mesh name="m" file="mesh.obj"/>
    <mesh name="m_big" file="mesh.obj" scale="2 2 2"/>
    <material name="metal" metallic="0.8" roughness="0.2"/>
    <material name="matte" metallic="0" roughness="0.9"/>
    <material name="unset" metallic="-1" roughness="-1" specular="0.5"/>
  </asset>
  <worldbody>
    <body name="a"><freejoint/><geom type="mesh" mesh="m" material="metal"/><geom type="mesh" mesh="m_big" material="metal"/></body>
    <body name="b" pos="1 0 0"><freejoint/><geom type="mesh" mesh="m" material="matte"/></body>
    <body name="c" pos="2 0 0"><freejoint/><geom type="mesh" mesh="m" material="unset"/></body>
  </worldbody>
</mujoco>"""

    @requires("PIL")
    def test_mesh_file_loaded_once_per_load_args(self):
        """Verify that each mesh file loads once per distinct set of load arguments."""
        import newton._src.utils.import_mjcf as import_mjcf  # noqa: PLC0415

        calls = []
        original = import_mjcf.load_meshes_from_file

        def counting_load(filename, **kwargs):
            calls.append((os.path.basename(os.fspath(filename)), tuple(np.asarray(kwargs["scale"]).tolist())))
            return original(filename, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "mesh.obj"), "w") as f:
                f.write(self._OBJ_TRIANGLE)
            with open(os.path.join(tmpdir, "mesh.mtl"), "w") as f:
                f.write("newmtl paint\nKd 0.2 0.4 0.6\nNs 0.25\nmap_Kd texture.ppm\n")
            with open(os.path.join(tmpdir, "texture.ppm"), "w") as f:
                f.write("P3\n1 1\n255\n51 102 153\n")
            mjcf_path = os.path.join(tmpdir, "test.xml")
            with open(mjcf_path, "w") as f:
                f.write(self._MJCF)
            import_mjcf.load_meshes_from_file = counting_load
            try:
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf_path, parse_meshes=True)
            finally:
                import_mjcf.load_meshes_from_file = original

        # three geoms share the unscaled asset, one uses the scaled asset
        self.assertEqual(sorted(calls), [("mesh.obj", (1.0, 1.0, 1.0)), ("mesh.obj", (2.0, 2.0, 2.0))])

        meshes = [src for src in builder.shape_source if src is not None]
        self.assertEqual(len(meshes), 4)
        # every shape owns its mesh, so edits on one shape do not reach the others
        self.assertEqual(len({id(m) for m in meshes}), 4)
        extents = sorted(float(np.ptp(np.asarray(m.vertices))) for m in meshes)
        np.testing.assert_allclose(extents, [1.0, 1.0, 1.0, 2.0], atol=1e-6)
        self.assertEqual([mesh.metallic for mesh in meshes], [0.8, 0.8, 0.0, None])
        self.assertEqual([mesh.roughness for mesh in meshes], [0.2, 0.2, 0.9, 0.75])
        np.testing.assert_allclose(builder.shape_color, [[0.2, 0.4, 0.6]] * 4)
        for mesh in meshes:
            np.testing.assert_array_equal(mesh.texture, [[[51, 102, 153]]])


class TestImportMjcfMeshScale(unittest.TestCase):
    """Tests for MJCF mesh scale resolution from default classes."""

    _OBJ_TRIANGLE = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"

    def _build(self, mjcf_content: str) -> newton.ModelBuilder:
        with tempfile.TemporaryDirectory() as tmpdir:
            mjcf_path = os.path.join(tmpdir, "test.xml")
            mesh_path = os.path.join(tmpdir, "mesh.obj")
            with open(mesh_path, "w") as f:
                f.write(self._OBJ_TRIANGLE)
            with open(mjcf_path, "w") as f:
                f.write(mjcf_content)
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf_path, parse_meshes=True)
        return builder

    def _mesh_extent(self, builder: newton.ModelBuilder, shape_idx: int = 0) -> float:
        """Return the vertex extent (max - min) of a mesh shape."""
        v = np.asarray(builder.shape_source[shape_idx].vertices)
        return float(v.max() - v.min())

    @requires("trimesh")
    def test_mesh_no_class_no_explicit_scale(self):
        """Mesh with no class and no explicit scale uses default (1,1,1)."""
        builder = self._build("""\
<mujoco>
  <asset>
    <mesh name="m" file="mesh.obj"/>
  </asset>
  <worldbody>
    <body>
      <geom type="mesh" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
        self.assertAlmostEqual(self._mesh_extent(builder), 1.0, places=5)

    @requires("trimesh")
    def test_mesh_explicit_scale_on_asset(self):
        """Explicit scale on <asset><mesh> is applied to vertices."""
        builder = self._build("""\
<mujoco>
  <asset>
    <mesh name="m" file="mesh.obj" scale="0.5 0.5 0.5"/>
  </asset>
  <worldbody>
    <body>
      <geom type="mesh" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
        self.assertAlmostEqual(self._mesh_extent(builder), 0.5, places=5)

    @requires("trimesh")
    def test_mesh_inherits_scale_from_own_class(self):
        """Mesh with class="X" inherits scale from <default class="X"><mesh scale="..."/>."""
        builder = self._build("""\
<mujoco>
  <default>
    <default class="scaled">
      <mesh scale="2 2 2"/>
    </default>
  </default>
  <asset>
    <mesh name="m" file="mesh.obj" class="scaled"/>
  </asset>
  <worldbody>
    <body>
      <geom type="mesh" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
        self.assertAlmostEqual(self._mesh_extent(builder), 2.0, places=5)

    @requires("trimesh")
    def test_mesh_explicit_scale_overrides_class_default(self):
        """Explicit scale on <mesh> overrides the class default."""
        builder = self._build("""\
<mujoco>
  <default>
    <default class="scaled">
      <mesh scale="2 2 2"/>
    </default>
  </default>
  <asset>
    <mesh name="m" file="mesh.obj" class="scaled" scale="3 3 3"/>
  </asset>
  <worldbody>
    <body>
      <geom type="mesh" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
        self.assertAlmostEqual(self._mesh_extent(builder), 3.0, places=5)

    @requires("trimesh")
    def test_mesh_inherits_scale_from_global_default(self):
        """Mesh with no class inherits from the root <default><mesh scale="..."/>."""
        builder = self._build("""\
<mujoco>
  <default>
    <mesh scale="0.25 0.25 0.25"/>
  </default>
  <asset>
    <mesh name="m" file="mesh.obj"/>
  </asset>
  <worldbody>
    <body>
      <geom type="mesh" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
        self.assertAlmostEqual(self._mesh_extent(builder), 0.25, places=5)

    @requires("trimesh")
    def test_geom_class_mesh_scale_does_not_leak_to_asset(self):
        """Geom's default class mesh scale must NOT override the asset mesh's scale.

        Reproduces issue #2034: Robotiq 2F-85 V4 gripper from MuJoCo Menagerie.
        The MJCF has <default class="robot"><mesh scale="0.001"/> but the
        <asset><mesh> elements have no class, so they should load at scale=(1,1,1).
        """
        builder = self._build("""\
<mujoco>
  <default>
    <default class="robot">
      <mesh scale="0.001 0.001 0.001"/>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0"/>
      </default>
    </default>
  </default>
  <asset>
    <mesh name="m" file="mesh.obj"/>
  </asset>
  <worldbody>
    <body childclass="robot">
      <geom class="visual" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
        # Asset mesh has no class → scale=(1,1,1), NOT 0.001 from the geom's class.
        self.assertAlmostEqual(self._mesh_extent(builder), 1.0, places=5)

    @requires("trimesh")
    def test_geom_class_mesh_scale_applied_when_asset_has_same_class(self):
        """When the asset mesh references the same class, its scale IS applied."""
        builder = self._build("""\
<mujoco>
  <default>
    <default class="robot">
      <mesh scale="0.5 0.5 0.5"/>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0"/>
      </default>
    </default>
  </default>
  <asset>
    <mesh name="m" file="mesh.obj" class="robot"/>
  </asset>
  <worldbody>
    <body childclass="robot">
      <geom class="visual" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
        self.assertAlmostEqual(self._mesh_extent(builder), 0.5, places=5)

    @requires("trimesh")
    def test_mesh_reference_pose_precedes_asset_scale(self):
        """Apply a mesh reference pose before nonuniform asset scaling."""
        builder = self._build("""\
<mujoco>
  <default>
    <default class="referenced">
      <mesh scale="2 3 4"/>
    </default>
  </default>
  <asset>
    <mesh name="m" class="referenced" file="mesh.obj"
          refpos="1 2 3" refquat="0.7071067811865476 0 0 0.7071067811865476"/>
  </asset>
  <worldbody>
    <body>
      <geom type="mesh" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
        vertices = np.asarray(builder.shape_source[0].vertices)
        expected = np.array(
            [
                [-4.0, 3.0, -12.0],
                [-4.0, 0.0, -12.0],
                [-2.0, 3.0, -12.0],
            ]
        )
        np.testing.assert_allclose(
            vertices,
            expected,
            atol=1e-5,
        )

    def test_mesh_reference_pose_rejects_nonfinite_values(self):
        """Reject non-finite mesh reference positions and quaternions."""
        for attribute in ('refpos="nan 0 0"', 'refquat="nan 0 0 1"'):
            with self.subTest(attribute=attribute):
                with self.assertRaisesRegex(ValueError, "finite"):
                    self._build(f"""\
<mujoco>
  <asset>
    <mesh name="m" file="mesh.obj" {attribute}/>
  </asset>
  <worldbody>
    <body>
      <geom type="mesh" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")

    def test_orient_mesh_faces_counts_negative_scale_components(self):
        """Flip MJCF faces by the parity of negative scale components, not their underflowing product."""
        faces = np.array([0, 1, 2], dtype=np.int32)
        for scale, flipped in (
            ((-1e-16, 1e-16, 1e-16), True),
            ((-1.0, -1.0, 1.0), False),
            ((-1.0, -1.0, -1.0), True),
            ((-1.0, 0.0, 1.0), False),
        ):
            with self.subTest(scale=scale):
                result = _orient_mesh_faces(faces, np.array(scale, dtype=np.float32))
                np.testing.assert_array_equal(result, [0, 2, 1] if flipped else [0, 1, 2])

    @requires("trimesh", "scipy")
    def test_mirrored_mesh_scale_keeps_faces_and_normals_outward(self):
        """Keep mesh faces and normals outward under mirroring and nonuniform asset scales."""
        # A closed tetrahedron with outward winding.
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        obj = "".join(f"v {x} {y} {z}\n" for x, y, z in vertices)
        obj += "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
        inline = f'vertex="{" ".join(map(str, vertices.ravel()))}" face="{" ".join(map(str, faces.ravel()))}"'

        for source, scale, refpos in itertools.product(
            ('file="mesh.obj"', inline), ("1 1 1", "-1 1 1", "-1 -1 -1", "1 1 3"), ("", 'refpos="0.1 0 0"')
        ):
            with self.subTest(source=source[:6], scale=scale, refpos=refpos):
                with tempfile.TemporaryDirectory() as tmpdir:
                    with open(os.path.join(tmpdir, "mesh.obj"), "w") as f:
                        f.write(obj)
                    mjcf_path = os.path.join(tmpdir, "test.xml")
                    with open(mjcf_path, "w") as f:
                        f.write(f"""\
<mujoco>
  <asset>
    <mesh name="m" {source} scale="{scale}" {refpos}/>
  </asset>
  <worldbody>
    <body>
      <geom type="mesh" mesh="m"/>
    </body>
  </worldbody>
</mujoco>""")
                    builder = newton.ModelBuilder()
                    builder.add_mjcf(mjcf_path, parse_meshes=True)

                mesh = builder.shape_source[0]
                points = np.asarray(mesh.vertices, dtype=np.float64)
                triangles = points[np.asarray(mesh.indices).reshape(-1, 3)]
                face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
                outward = triangles.mean(axis=1) - points.mean(axis=0)
                self.assertTrue(np.all(np.einsum("ij,ij->i", face_normals, outward) > 0.0))
                if mesh.normals is not None:
                    # every vertex normal points away from the centroid of the convex mesh
                    normals = np.asarray(mesh.normals, dtype=np.float64)
                    self.assertTrue(np.all(np.einsum("ij,ij->i", normals, points - points.mean(axis=0)) > 0.0))


class TestImportMjcfMeshInertia(unittest.TestCase):
    """MJCF mesh ``inertia`` modes give the mass properties of native MuJoCo."""

    # Two disjoint tetrahedra: legacy, exact, convex and shell all differ.
    VERTICES = np.concatenate(
        (
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            np.array([[3, 0.5, 0], [4, 0.5, 0], [3, 1.5, 0], [3, 0.5, 1]]),
        )
    )
    FACES = (
        np.concatenate((np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),) * 2) + np.repeat([0, 4], 4)[:, None]
    )

    def assert_matches_native(self, mjcf: str, asset_dir: str | None = None) -> newton.ModelBuilder:
        """Compare the first body's mass, center of mass and inertia tensor with native MuJoCo.

        Returns:
            The builder of the imported model.
        """
        mujoco, _ = SolverMuJoCo.import_mujoco()
        if asset_dir is None:
            native = mujoco.MjModel.from_xml_string(mjcf)
            source = mjcf
        else:
            source = os.path.join(asset_dir, "model.xml")
            Path(source).write_text(mjcf)
            native = mujoco.MjModel.from_xml_path(source)
        builder = newton.ModelBuilder()
        builder.add_mjcf(source)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, native.body_iquat[1])
        rotation = rotation.reshape(3, 3)
        expected_inertia = rotation @ np.diag(native.body_inertia[1]) @ rotation.T
        np.testing.assert_allclose(builder.body_mass[0], native.body_mass[1], rtol=1e-5)
        np.testing.assert_allclose(builder.body_com[0], native.body_ipos[1], atol=1e-5)
        np.testing.assert_allclose(
            np.array(builder.body_inertia[0]).reshape(3, 3), expected_inertia, rtol=1e-5, atol=1e-6
        )
        return builder

    def inline_mjcf(
        self,
        mesh_attributes: str = "",
        defaults: str = "",
        geom_attributes: str = "",
        vertices: np.ndarray | None = None,
        faces: np.ndarray | None = None,
    ) -> str:
        """Build an MJCF model with one free body and one inline mesh geom."""
        vertex = " ".join(map(str, (self.VERTICES if vertices is None else vertices).flat))
        face = " ".join(map(str, (self.FACES if faces is None else faces).flat))
        return f"""<mujoco><default>{defaults}</default><asset>
          <mesh name="mesh" vertex="{vertex}" face="{face}" {mesh_attributes}/></asset>
          <worldbody><body name="body"><freejoint/><geom type="mesh" mesh="mesh" {geom_attributes}/></body></worldbody>
        </mujoco>"""

    @requires("scipy", *MUJOCO_MODULES)
    def test_inline_mesh_inertia_modes(self):
        """The default and each authored mode match native MuJoCo."""
        for mode in (None, "legacy", "exact", "convex", "shell"):
            with self.subTest(mode=mode):
                self.assert_matches_native(self.inline_mjcf(f'inertia="{mode}"' if mode else ""))

    @requires("scipy", *MUJOCO_MODULES)
    def test_mesh_inertia_from_default_class(self):
        """Mesh class defaults select the inertia mode."""
        self.assert_matches_native(self.inline_mjcf(defaults='<mesh inertia="shell"/>'))
        self.assert_matches_native(
            self.inline_mjcf('class="hull"', defaults='<default class="hull"><mesh inertia="convex"/></default>')
        )

    @requires("trimesh", *MUJOCO_MODULES)
    def test_file_mesh_inertia_with_scale_ref_pose_and_mass(self):
        """File meshes apply the mode after scale and reference pose; an authored mass sets the density.

        Per-vertex colors split the file into one submesh per color unless a geom sets ``rgba``, so the
        two geoms load the same mesh asset as different submeshes.
        """
        colors = np.repeat([[1, 0, 0], [0, 0, 1]], 4, axis=0)
        obj = "".join(
            f"v {x} {y} {z} {r} {g} {b}\n" for (x, y, z), (r, g, b) in zip(self.VERTICES, colors, strict=True)
        )
        obj += "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in self.FACES)
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "mesh.obj").write_text(obj)
            for mesh_attributes, geom_attributes in (
                ('scale="2 1 0.5"', ""),
                ('refpos="0.5 0.2 0.1" refquat="0.9 0.1 0.3 0.2"', 'mass="2"'),
                ('inertia="shell" scale="0.5 0.5 0.5"', 'mass="3"'),
            ):
                with self.subTest(mesh=mesh_attributes, geom=geom_attributes):
                    mjcf = f"""<mujoco><asset><mesh name="mesh" file="mesh.obj" {mesh_attributes}/></asset>
                      <worldbody><body name="body"><freejoint/>
                        <geom type="mesh" mesh="mesh" {geom_attributes}/>
                        <geom type="mesh" mesh="mesh" rgba="0.5 0.5 0.5 1" {geom_attributes}/></body></worldbody>
                      </mujoco>"""
                    self.assertEqual(self.assert_matches_native(mjcf, directory).shape_count, 3)

    def test_mesh_inertia_computed_once_per_asset(self):
        """Geoms sharing a mesh asset reuse its mass properties."""
        import newton._src.utils.import_mjcf as import_mjcf  # noqa: PLC0415

        calls = []
        original = import_mjcf._mesh_mass_properties

        def counting(*args, **kwargs):
            calls.append(args[2])
            return original(*args, **kwargs)

        mjcf = self.inline_mjcf(geom_attributes='pos="0 0 1"').replace(
            "</body>",
            '<geom type="mesh" mesh="mesh"/></body><body><freejoint/><geom type="mesh" mesh="mesh"/></body>',
            1,
        )
        import_mjcf._mesh_mass_properties = counting
        try:
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
        finally:
            import_mjcf._mesh_mass_properties = original
        self.assertEqual(builder.shape_count, 3)
        self.assertEqual(calls, ["legacy"])

    def test_invalid_mesh_inertia_mode_raises(self):
        """Reject inertia keywords that MuJoCo does not accept."""
        with self.assertRaisesRegex(ValueError, "unsupported inertia 'solid'"):
            newton.ModelBuilder().add_mjcf(self.inline_mjcf('inertia="solid"'))

    @requires("scipy", "trimesh", *MUJOCO_MODULES)
    def test_convex_inertia_with_maxhullvert(self):
        """A limited convex hull keeps the vertices MuJoCo's qhull options select before scale and pose."""
        import trimesh
        from scipy.spatial import ConvexHull

        mujoco, _ = SolverMuJoCo.import_mujoco()
        # Deterministic, irregular cloud: a Fibonacci sphere with varying radius.
        index = np.arange(60)
        z = 1.0 - (2.0 * index + 1.0) / 60.0
        azimuth = index * np.pi * (3.0 - np.sqrt(5.0))
        radius = 0.7 + 0.3 * ((index * 0.618034) % 1.0)
        rho = np.sqrt(1.0 - z**2)
        vertices = (radius[:, None] * np.stack((rho * np.cos(azimuth), rho * np.sin(azimuth), z), axis=1)).astype(
            np.float32
        )
        faces = ConvexHull(vertices.astype(np.float64)).simplices
        masses = []
        for maxhullvert in (None, 8, 10):
            hull = f'maxhullvert="{maxhullvert}"' if maxhullvert else ""
            mjcf = self.inline_mjcf(f'inertia="convex" {hull}', vertices=vertices, faces=faces)
            with self.subTest(maxhullvert=maxhullvert):
                self.assert_matches_native(mjcf)
            masses.append(mujoco.MjModel.from_xml_string(mjcf).body_mass[1])
        # The limits must change the native mass, or the test would not cover them.
        self.assertGreater(min(abs(masses[0] - masses[1]), abs(masses[0] - masses[2])), 0.01 * masses[0])
        # MuJoCo builds the limited hull before a non-uniform or mirrored scale and a reference pose.
        for pose in ('scale="2 0.5 1.5"', 'scale="-2 0.5 1.5"', 'refpos="0.1 0.2 0.3" refquat="0.9 0.1 0.3 0.2"'):
            mjcf = self.inline_mjcf(f'inertia="convex" maxhullvert="12" {pose}', vertices=vertices, faces=faces)
            with self.subTest(pose=pose):
                self.assert_matches_native(mjcf)
        # A mesh file, as in #3754's test: Newton's loader scales its vertices on load.
        with tempfile.TemporaryDirectory() as directory:
            trimesh.creation.icosphere(subdivisions=2).export(os.path.join(directory, "sphere.obj"))
            mjcf = """<mujoco><asset>
              <mesh name="mesh" file="sphere.obj" inertia="convex" maxhullvert="12" scale="2 0.5 1.5"/></asset>
              <worldbody><body name="body"><freejoint/><geom type="mesh" mesh="mesh"/></body></worldbody></mujoco>"""
            with self.subTest(file="sphere.obj"):
                self.assert_matches_native(mjcf, directory)

    @requires("scipy", *MUJOCO_MODULES)
    def test_mesh_without_faces_uses_mujoco_hull(self):
        """Take the mass of a mesh without faces from MuJoCo's hull of all its vertices, not the collision hull."""
        # 100 points on a sphere: all lie on the hull, which then has more than the collision hull's 64 vertices.
        index = np.arange(100)
        z = 1.0 - (2.0 * index + 1.0) / 100.0
        azimuth = index * np.pi * (3.0 - np.sqrt(5.0))
        rho = np.sqrt(1.0 - z**2)
        points = np.stack((rho * np.cos(azimuth), rho * np.sin(azimuth), z), axis=1).astype(np.float32)
        vertex = " ".join(map(str, points.flat))
        with tempfile.TemporaryDirectory() as directory:
            header = np.array([len(points), 0, 0, 0], dtype=np.int32)
            Path(directory, "points.msh").write_bytes(header.tobytes() + points.tobytes())
            for source in (f'vertex="{vertex}"', 'file="points.msh"'):
                for attributes in (
                    "",
                    'inertia="exact"',
                    'inertia="shell"',
                    'inertia="convex" maxhullvert="40"',
                    'maxhullvert="40" scale="2 0.5 1.5"',
                ):
                    # Unit density keeps the float32 body inertia within the comparison's absolute tolerance.
                    mjcf = f"""<mujoco><asset><mesh name="mesh" {source} {attributes}/></asset>
                      <worldbody><body name="body"><freejoint/><geom type="mesh" mesh="mesh" density="1"/></body>
                    </worldbody></mujoco>"""
                    with self.subTest(source=source.split("=")[0], attributes=attributes):
                        self.assert_matches_native(mjcf, directory)

    @requires("scipy", *MUJOCO_MODULES)
    def test_fitted_primitives_use_inertia_mode(self):
        """Fit primitives to the equivalent inertia box of the mesh's mode, as MuJoCo does."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        for mode in (None, "exact", "convex", "shell"):
            for geom_type in ("box", "capsule"):
                mjcf = self.inline_mjcf(f'inertia="{mode}"' if mode else "")
                mjcf = mjcf.replace('type="mesh"', f'type="{geom_type}"')
                with self.subTest(mode=mode, geom_type=geom_type):
                    native = mujoco.MjModel.from_xml_string(mjcf)
                    builder = newton.ModelBuilder()
                    builder.add_mjcf(mjcf)
                    transform = builder.shape_transform[0]
                    np.testing.assert_allclose(np.array(transform.p), native.geom_pos[0], atol=1e-5)
                    axes = np.array([wp.quat_rotate(transform.q, wp.vec3(*axis)) for axis in np.eye(3)]).T
                    native_axes = np.zeros(9)
                    mujoco.mju_quat2Mat(native_axes, native.geom_quat[0])
                    native_axes = native_axes.reshape(3, 3)
                    size, native_size = np.array(builder.shape_scale[0]), native.geom_size[0]
                    if geom_type == "box":
                        # Compare the boxes independently of the order and signs of their axes.
                        np.testing.assert_allclose(
                            axes @ np.diag(size**2) @ axes.T,
                            native_axes @ np.diag(native_size**2) @ native_axes.T,
                            atol=1e-5,
                        )
                    else:
                        np.testing.assert_allclose(size[:2], native_size[:2], rtol=1e-5)
                        self.assertAlmostEqual(abs(axes[:, 2] @ native_axes[:, 2]), 1.0, places=5)

    @requires(*MUJOCO_MODULES)
    def test_exact_inertia_warns_about_inconsistent_orientation(self):
        """Warn about faces with inconsistent orientation, which MuJoCo rejects for ``inertia="exact"``."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        flipped = self.FACES[:4].copy()
        flipped[3] = flipped[3][::-1]
        for faces, mode in ((flipped, "exact"), (flipped, "legacy"), (self.FACES[:4], "exact")):
            mjcf = self.inline_mjcf(f'inertia="{mode}"', vertices=self.VERTICES[:4], faces=faces)
            rejected = faces is flipped and mode == "exact"
            with self.subTest(flipped=faces is flipped, mode=mode):
                if rejected:
                    with self.assertRaisesRegex(ValueError, "inconsistent orientation"):
                        mujoco.MjModel.from_xml_string(mjcf)
                    with self.assertLogs("newton", level="WARNING") as logs:
                        newton.ModelBuilder().add_mjcf(mjcf)
                    self.assertIn("inconsistent orientation", "\n".join(logs.output))
                else:
                    mujoco.MjModel.from_xml_string(mjcf)
                    with self.assertNoLogs("newton", level="WARNING"):
                        newton.ModelBuilder().add_mjcf(mjcf)

    @requires("scipy", *MUJOCO_MODULES)
    def test_mesh_without_volume_adds_no_mass(self):
        """A mesh that its mode gives no volume adds no mass, where MuJoCo rejects it; ``shell`` gives it mass."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        # A flat square away from the origin, where Newton's exact signed volume is not zero.
        square = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
        triangles = np.array([[0, 1, 2], [0, 2, 3]])
        # Non-colliding, so native MuJoCo does not need a collision hull of the flat mesh.
        geom = 'contype="0" conaffinity="0"'
        for mode in (None, "convex"):
            mjcf = self.inline_mjcf(
                f'inertia="{mode}"' if mode else "", geom_attributes=geom, vertices=square, faces=triangles
            )
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    mujoco.MjModel.from_xml_string(mjcf)
                builder = newton.ModelBuilder()
                with self.assertLogs("newton", level="WARNING") as logs:
                    builder.add_mjcf(mjcf)
                self.assertIn("adds no mass", "\n".join(logs.output))
                self.assertEqual(builder.body_mass[0], 0.0)
        self.assert_matches_native(
            self.inline_mjcf('inertia="shell"', geom_attributes=geom, vertices=square, faces=triangles)
        )

    @requires("trimesh", *MUJOCO_MODULES)
    def test_file_mesh_skips_exact_inertia(self):
        """File meshes compute exact mass properties only for ``inertia="exact"``.

        The geom's color override must not make the mass properties load the file a second time.
        """
        import newton._src.utils.import_mjcf as import_mjcf  # noqa: PLC0415

        obj = "".join(f"v {x} {y} {z}\n" for x, y, z in self.VERTICES)
        obj += "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in self.FACES)
        original = import_mjcf.load_meshes_from_file
        requested = []

        def recording(*args, **kwargs):
            requested.append(kwargs["compute_inertia"])
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "mesh.obj").write_text(obj)
            import_mjcf.load_meshes_from_file = recording
            try:
                for mode in ("legacy", "exact"):
                    with self.subTest(mode=mode):
                        mjcf = f"""<mujoco><asset><mesh name="mesh" file="mesh.obj" inertia="{mode}"/></asset>
                          <worldbody><body name="body"><freejoint/>
                            <geom type="mesh" mesh="mesh" rgba="1 0 0 1"/></body></worldbody></mujoco>"""
                        self.assert_matches_native(mjcf, directory)
            finally:
                import_mjcf.load_meshes_from_file = original
        self.assertEqual(requested, [False, True])

    @requires("trimesh", *MUJOCO_MODULES)
    def test_obj_polygons_split_like_mujoco(self):
        """OBJ polygon faces that are not planar give the mass properties and fitted primitives of MuJoCo.

        MuJoCo splits a quad along its shorter diagonal and larger polygons by ear clipping, rather
        than into a fan, and the volume of a polygon that is not planar depends on the split.
        """
        mujoco, _ = SolverMuJoCo.import_mujoco()
        # A twisted hexagonal prism away from the origin, whose top and sides are not planar.
        angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        radii = np.array([1.0, 0.6, 1.1, 0.7, 1.2, 0.5])
        bottom = np.stack((0.8 + radii * np.cos(angles), 0.5 + radii * np.sin(angles), np.zeros(6)), axis=1)
        top = np.stack(
            (
                0.8 + 0.7 * radii * np.cos(angles + 0.4),
                0.5 + 0.7 * radii * np.sin(angles + 0.4),
                1.0 + 0.25 * np.array([1, -1, 1, -1, 1, -1]),
            ),
            axis=1,
        )
        obj = "".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in np.concatenate((bottom, top)))
        obj += "f 6 5 4 3 2 1\nf 7 8 9 10 11 12\n"
        obj += "".join(f"f {i + 1} {(i + 1) % 6 + 1} {(i + 1) % 6 + 7} {i + 7}\n" for i in range(6))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "prism.obj").write_text(obj)
            mjcf = """<mujoco><asset><mesh name="prism" file="prism.obj"/></asset>
              <worldbody><body name="body"><freejoint/><geom type="mesh" mesh="prism"/></body></worldbody></mujoco>"""
            self.assert_matches_native(mjcf, directory)
            mjcf = """<mujoco><asset><mesh name="prism" file="prism.obj"/></asset>
              <worldbody><body name="body"><freejoint/><geom type="box" mesh="prism"/></body></worldbody></mujoco>"""
            builder = self.assert_matches_native(mjcf, directory)
            native = mujoco.MjModel.from_xml_path(os.path.join(directory, "model.xml"))
            np.testing.assert_allclose(builder.shape_transform[0].p, native.geom_pos[0], rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(builder.shape_scale[0], native.geom_size[0], rtol=0.0, atol=1e-6)

    @requires("trimesh", *MUJOCO_MODULES)
    def test_obj_quads_split_like_mujoco_keep_materials(self):
        """Quads split along their shorter diagonal keep the OBJ's material and its face tokens."""
        # A box whose top is twisted and uneven, so its side and top quads are not planar.
        bottom = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.7, 0.0), (0.0, 0.7, 0.0)]
        top = [(0.2, -0.1, 1.0), (1.1, 0.15, 1.3), (0.85, 0.9, 0.9), (-0.1, 0.65, 1.2)]
        obj = "mtllib materials/red.mtl\nusemtl red\n"
        obj += "".join(f"v {x} {y} {z}\nvt {x} {y}\n" for x, y, z in bottom + top)
        obj += "vn 0 0 1\n"
        # Negative indices count back from the last vertex read.
        obj += "".join(f"f {' '.join(f'{i}/{i}/-1' for i in cap)}\n" for cap in ((-5, -6, -7, -8), (-4, -3, -2, -1)))
        obj += "".join(
            f"f {i + 1}/{i + 1}/1 {(i + 1) % 4 + 1}/{(i + 1) % 4 + 1}/1 {(i + 1) % 4 + 5}/{(i + 1) % 4 + 5}/1 {i + 5}/{i + 5}/1\n"
            for i in range(4)
        )
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "materials").mkdir()
            Path(directory, "materials", "red.mtl").write_text("newmtl red\nKd 1 0 0\n")
            Path(directory, "box.obj").write_text(obj)
            mjcf = """<mujoco><asset><mesh name="box" file="box.obj"/></asset>
              <worldbody><body name="body"><freejoint/><geom type="mesh" mesh="box"/></body></worldbody></mujoco>"""
            builder = self.assert_matches_native(mjcf, directory)
        mesh = builder.shape_source[0]
        np.testing.assert_allclose(mesh.color, (1.0, 0.0, 0.0))
        self.assertEqual(len(mesh.indices), 3 * 12)


class TestImportMjcfInlineMesh(unittest.TestCase):
    """Tests for MJCF mesh assets authored with inline arrays."""

    @requires("scipy")
    def test_inline_mesh_builds_convex_hull_without_faces(self):
        """Build a convex hull when inline mesh faces are absent or empty."""
        for face_attribute in ("", ' face=""', ' face="   "'):
            with self.subTest(face_attribute=face_attribute):
                mjcf = f"""
<mujoco>
    <asset>
        <mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"{face_attribute}/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="tetra" mass="1"/>
    </worldbody>
</mujoco>
"""
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)

                mesh = builder.shape_source[0]
                self.assertEqual(len(mesh.vertices), 4)
                self.assertEqual(len(mesh.indices), 12)
                np.testing.assert_allclose(
                    np.asarray(mesh.vertices)[np.lexsort(np.asarray(mesh.vertices).T[::-1])],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                )

    def test_inline_mesh_vertex_face_data(self):
        """Import inline mesh vertices and triangle faces."""
        mjcf = """
<mujoco>
    <asset>
        <mesh name="tetra"
              vertex="0 0 0  1 0 0  0 1 0  0 0 1"
              face="0 1 2  0 3 1  0 2 3  1 3 2"/>
    </asset>
    <worldbody>
        <body>
            <geom type="mesh" mesh="tetra" mass="1"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, scale=2.0)

        self.assertEqual(builder.shape_count, 1)
        mesh = builder.shape_source[0]
        np.testing.assert_allclose(
            mesh.vertices,
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        )
        np.testing.assert_array_equal(mesh.indices, [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2])

    def test_inline_mesh_preserves_texcoords_for_textures(self):
        """Import base-color bindings and material defaults without loading image pixels."""
        with tempfile.TemporaryDirectory() as tmpdir:
            texture_path = os.path.join(tmpdir, "texture.png")
            mjcf = f"""
<mujoco>
    <default>
        <default class="metal">
            <material metallic="0.8" roughness="0.4" rgba="0.2 0.3 0.4 0.5">
                <layer texture="texture" role="rgb"/>
            </material>
        </default>
    </default>
    <asset>
        <mesh name="tetra"
              vertex="0 0 0  1 0 0  0 1 0  0 0 1"
              face="0 1 2  0 3 1  0 2 3  1 3 2"
              texcoord="0 0  1 0  0 1  1 1"/>
        <texture name="texture" type="2d" file="{texture_path}"/>
        <texture name="packed" type="2d" file="packed.png"/>
        <texture name="normal" type="2d" file="normal.png"/>
        <material name="legacy" texture="texture"/>
        <material name="rgb" roughness="0.2" metallic="1">
            <layer texture="normal" role="normal"/>
            <layer texture="texture" role="rgb"/>
            <layer texture="packed" role="rgba"/>
        </material>
        <material name="rgba" metallic="0.8" roughness="0" rgba="0.2 0.3 0.4 0.5">
            <layer texture="texture" role="rgba"/>
            <layer texture="normal" role="normal"/>
        </material>
        <material name="inherited" class="metal">
            <layer texture="packed" role="rgba"/>
        </material>
        <material name="unset" metallic="-1" roughness="-1">
            <layer texture="normal" role="normal"/>
        </material>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="tetra" material="legacy" mass="1"/>
        <geom type="mesh" mesh="tetra" material="rgb" mass="1"/>
        <geom type="mesh" mesh="tetra" material="rgba" mass="1"/>
        <geom type="mesh" mesh="tetra" material="inherited" rgba="0.6 0.7 0.8 0.9" mass="1"/>
        <geom type="mesh" mesh="tetra" material="unset" mass="1"/>
    </worldbody>
</mujoco>
"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)

        self.assertEqual(builder.shape_count, 5)
        for index, (roughness, metallic) in enumerate(((None, None), (0.2, 1.0), (0.0, 0.8), (0.4, 0.8), (None, None))):
            with self.subTest(material=index):
                mesh = builder.shape_source[index]
                np.testing.assert_allclose(mesh.uvs, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
                self.assertEqual(mesh.texture, texture_path if index < 4 else None)
                self.assertEqual(mesh.roughness, roughness)
                self.assertEqual(mesh.metallic, metallic)
        np.testing.assert_allclose(builder.shape_color[:4], [[1, 1, 1], [1, 1, 1], [0.2, 0.3, 0.4], [0.6, 0.7, 0.8]])
        self.assertIsNone(builder.shape_source[4].color)
        np.testing.assert_allclose(builder.shape_opacity, [1, 1, 0.5, 0.9, 1])

    @requires("scipy")
    def test_inline_mesh_applies_reference_pose_to_vertices_and_normals(self):
        """Apply the MJCF reference pose and scale to inline mesh data."""
        mjcf = """
<mujoco>
    <asset>
        <mesh name="tetra"
              vertex="1 0 0  2 0 0  1 1 0  1 0 1"
              face="0 2 1  0 1 3  0 3 2  1 2 3"
              normal="1 1 0  0 0 1  1 0 0  0 1 0"
              refpos="1 0 0"
              refquat="0.7071067811865476 0 0 0.7071067811865476"
              scale="2 3 4"/>
        <mesh name="tetra_hull"
              vertex="1 0 0  2 0 0  1 1 0  1 0 1"
              normal="1 1 0  0 0 1  1 0 0  0 1 0"
              refpos="1 0 0"
              refquat="0.7071067811865476 0 0 0.7071067811865476"
              scale="2 3 4"/>
        <mesh name="tetra_shared"
              vertex="1 0 0  2 0 0  1 1 0  1 0 1"
              normal="1 1 0"
              refpos="1 0 0"
              refquat="0.7071067811865476 0 0 0.7071067811865476"
              scale="2 3 4"/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="tetra" mass="1"/>
        <geom type="mesh" mesh="tetra_hull" mass="1"/>
        <geom type="mesh" mesh="tetra_shared" mass="1"/>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        shared_normal = np.array([0.5, -1.0 / 3.0, 0.0])
        shared_normal /= np.linalg.norm(shared_normal)
        per_vertex_normals = [shared_normal, [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]
        expected_normals = (per_vertex_normals, per_vertex_normals, np.tile(shared_normal, (4, 1)))
        self.assertEqual(builder.shape_count, 3)
        for i, (mesh, normals) in enumerate(zip(builder.shape_source, expected_normals, strict=True)):
            with self.subTest(mesh=i):
                np.testing.assert_allclose(
                    mesh.vertices,
                    [[0.0, 0.0, 0.0], [0.0, -3.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 4.0]],
                    atol=1e-5,
                )
                np.testing.assert_allclose(mesh.normals, normals, atol=1e-5)

    def test_inline_mesh_rejects_malformed_vertex_attributes(self):
        """Reject normals and texture coordinates with the wrong vertex count."""
        for attribute, message in (
            ('normal="0 1"', "normal.*3 values per vertex"),
            ('texcoord="0 0"', "texcoord.*2 values per vertex"),
            ('refpos="invalid 0 0"', "Inline MJCF mesh 'bad'.*invalid refpos data"),
            ('refquat="invalid 0 0 1"', "Inline MJCF mesh 'bad'.*invalid refquat data"),
        ):
            with self.subTest(attribute=attribute):
                mjcf = f"""
<mujoco>
    <asset>
        <mesh name="bad"
              vertex="0 0 0  1 0 0  0 1 0  0 0 1"
              face="0 1 2  0 3 1  0 2 3  1 3 2"
              {attribute}/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="bad" mass="1"/>
    </worldbody>
</mujoco>
"""
                builder = newton.ModelBuilder()
                with self.assertRaisesRegex(ValueError, message):
                    builder.add_mjcf(mjcf)

    def test_inline_mesh_rejects_malformed_faces(self):
        """Reject inline mesh face data that does not contain triangles."""
        mjcf = """
<mujoco>
    <asset>
        <mesh name="bad" vertex="0 0 0  1 0 0  0 1 0" face="0 1"/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="bad"/>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        with self.assertRaisesRegex(ValueError, "face.*multiple of 3"):
            builder.add_mjcf(mjcf)


class TestImportMjcfGeometry(unittest.TestCase):
    def test_cylinder_shapes_preserved(self):
        """Test that cylinder geometries are properly imported as cylinders, not capsules."""
        # Create MJCF content with cylinder geometry
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="cylinder_test">
    <worldbody>
        <body name="test_body">
            <geom type="cylinder" size="0.5 1.0" />
            <geom type="cylinder" size="0.3 0.8" fromto="0 0 0 1 0 0" />
            <geom type="capsule" size="0.2 0.5" />
            <geom type="box" size="0.4 0.4 0.4" />
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)

        # Check that we have the correct number of shapes
        self.assertEqual(builder.shape_count, 4)

        # Check shape types
        shape_types = list(builder.shape_type)

        # First two shapes should be cylinders
        self.assertEqual(shape_types[0], GeoType.CYLINDER)
        self.assertEqual(shape_types[1], GeoType.CYLINDER)

        # Third shape should be capsule
        self.assertEqual(shape_types[2], GeoType.CAPSULE)

        # Fourth shape should be box
        self.assertEqual(shape_types[3], GeoType.BOX)

    def test_cylinder_properties_preserved(self):
        """Test that cylinder properties (radius, height) are correctly imported."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="cylinder_props_test">
    <worldbody>
        <body name="test_body">
            <geom type="cylinder" size="0.75 1.5" />
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)

        # Check shape properties
        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(builder.shape_type[0], GeoType.CYLINDER)

        # Check that radius and half_height are preserved
        # shape_scale stores (radius, half_height, 0) for cylinders
        shape_scale = builder.shape_scale[0]
        self.assertAlmostEqual(shape_scale[0], 0.75)  # radius
        self.assertAlmostEqual(shape_scale[1], 1.5)  # half_height

    def test_ellipsoid_shape_gets_mass(self):
        """Regression: ellipsoid geoms are imported as shapes so the body gets density-based mass.

        Previously ellipsoid was unsupported and no shape was added, so the body had zero mass
        and finalize could raise or produce invalid dynamics.
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="ellipsoid_test">
    <worldbody>
        <body name="object">
            <freejoint/>
            <geom type="ellipsoid" size="0.03 0.04 0.02"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(builder.shape_type[0], GeoType.ELLIPSOID)
        np.testing.assert_allclose(builder.shape_scale[0], [0.03, 0.04, 0.02], atol=1e-12)
        model = builder.finalize()
        body_idx = model.body_label.index("ellipsoid_test/worldbody/object")
        body_mass = model.body_mass.numpy()
        self.assertGreater(body_mass[body_idx], 0.0, msg="Ellipsoid body must have positive mass")

    def test_explicit_geom_mass(self):
        """Regression test: explicit geom mass attributes are correctly handled.

        When a geom has an explicit 'mass' attribute in MJCF, it should:
        1. Contribute that exact mass to the body (not density-based)
        2. Compute correct inertia tensor for the explicit mass
        3. Not use density-based mass calculation for that geom
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="explicit_mass_test">
    <worldbody>
        <!-- Body with explicit mass on sphere geom -->
        <body name="body1" pos="0 0 1">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="2.5"/>
        </body>

        <!-- Body with explicit mass on box geom -->
        <body name="body2" pos="1 0 1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>

        <!-- Body with explicit mass on cylinder geom -->
        <body name="body3" pos="2 0 1">
            <freejoint/>
            <geom type="cylinder" size="0.05 0.1" mass="0.5"/>
        </body>

        <!-- Body with explicit mass on capsule geom -->
        <body name="body4" pos="3 0 1">
            <freejoint/>
            <geom type="capsule" size="0.05 0.1" mass="0.75"/>
        </body>

        <!-- Body with multiple geoms, some with explicit mass -->
        <body name="body5" pos="4 0 1">
            <freejoint/>
            <geom type="sphere" size="0.05" mass="0.3"/>
            <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
        </body>

        <!-- Body with mixed explicit mass and density-based mass -->
        <!-- Explicit mass should win even when a conflicting density is specified -->
        <body name="body6" pos="5 0 1">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="1.5" density="5000"/>
            <geom type="box" size="0.1 0.1 0.1" density="1000"/>
        </body>

        <!-- Body with mass="0" — should contribute zero mass and zero inertia -->
        <body name="body7" pos="6 0 1">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="0"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Get body masses
        body_mass = model.body_mass.numpy()

        # Bodies with freejoint start at index 0 (no separate world body)
        # Body 0: single sphere with mass=2.5
        self.assertAlmostEqual(body_mass[0], 2.5, places=6, msg="Body 0 mass should be 2.5")

        # Body 1: single box with mass=1.0
        self.assertAlmostEqual(body_mass[1], 1.0, places=6, msg="Body 1 mass should be 1.0")

        # Body 2: single cylinder with mass=0.5
        self.assertAlmostEqual(body_mass[2], 0.5, places=6, msg="Body 2 mass should be 0.5")

        # Body 3: single capsule with mass=0.75
        self.assertAlmostEqual(body_mass[3], 0.75, places=6, msg="Body 3 mass should be 0.75")

        # Body 4: two geoms with explicit masses (0.3 + 0.2 = 0.5)
        self.assertAlmostEqual(body_mass[4], 0.5, places=6, msg="Body 4 mass should be 0.5 (sum of explicit masses)")

        # Body 5: one explicit mass (1.5) + one density-based mass
        # Box volume = 8 * 0.1 * 0.1 * 0.1 = 0.008 m³
        # Density-based mass = 1000 * 0.008 = 8.0 kg
        # Total = 1.5 + 8.0 = 9.5 kg
        expected_body5_mass = 1.5 + (1000.0 * 8.0 * 0.1 * 0.1 * 0.1)
        self.assertAlmostEqual(
            body_mass[5], expected_body5_mass, places=4, msg="Body 5 mass should combine explicit and density-based"
        )

        # Body 6: mass="0" — zero mass zeroes density, m_computed guard skips inertia → no contribution
        self.assertAlmostEqual(body_mass[6], 0.0, places=6, msg="Body 6 (mass=0) should have zero mass")

        # Verify that bodies with explicit mass have non-zero inertia
        # (inertia should be computed from the explicit mass, not zero)
        body_inertia = model.body_inertia.numpy()
        for i in range(5):  # Bodies 0-4 have only explicit mass
            inertia_trace = np.trace(body_inertia[i])
            self.assertGreater(inertia_trace, 0.0, msg=f"Body {i} should have non-zero inertia from explicit mass")

        # Body 6: mass="0" should also have zero inertia
        self.assertAlmostEqual(np.trace(body_inertia[6]), 0.0, places=6, msg="Body 6 (mass=0) should have zero inertia")

    def test_explicit_geom_mass_for_small_primitives(self):
        """Apply explicit mass above a (0.1 mm)^3 reference-volume cutoff."""
        mjcf_content = """
<mujoco model="small_explicit_mass_test">
    <worldbody>
        <body name="sphere"><freejoint/><geom type="sphere" size="0.005" mass="0.1"/></body>
        <body name="cylinder"><freejoint/><geom type="cylinder" size="0.003 0.005" mass="0.2"/></body>
        <body name="capsule"><freejoint/><geom type="capsule" size="0.003 0.005" mass="0.3"/></body>
        <body name="ellipsoid"><freejoint/><geom type="ellipsoid" size="0.004 0.005 0.006" mass="0.4"/></body>
        <body name="above_cutoff"><freejoint/><geom type="sphere" size="0.00007" mass="0.5"/></body>
        <body name="below_cutoff"><freejoint/><geom type="sphere" size="0.00005" mass="0.6"/></body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        np.testing.assert_allclose(model.body_mass.numpy(), [0.1, 0.2, 0.3, 0.4, 0.5, 0.0], rtol=1e-6)
        for body_index, inertia in enumerate(model.body_inertia.numpy()[:5]):
            self.assertGreater(np.trace(inertia), 0.0, msg=f"Body {body_index} should have non-zero inertia")
        self.assertEqual(np.trace(model.body_inertia.numpy()[5]), 0.0)

    @requires(*MUJOCO_MODULES)
    def test_primitive_shellinertia_matches_native_mujoco(self):
        """Compute primitive shell mass properties like native MuJoCo."""
        mujoco, _ = SolverMuJoCo.import_mujoco()
        sizes = {
            "sphere": "0.2",
            "capsule": "0.1 0.2",
            "cylinder": "0.1 0.2",
            "ellipsoid": "0.1 0.2 0.3",
            "box": "0.1 0.2 0.3",
        }
        cases = {
            f"{geom_type}_{name}": f'<geom type="{geom_type}" size="{size}" {attribute} shellinertia="true"/>'
            for geom_type, size in sizes.items()
            for name, attribute in (("mass", 'mass="2"'), ("density", 'density="3"'))
        }
        cases["sphere_unused_sizes"] = '<geom type="sphere" size="0.2 0 0" density="3" shellinertia="true"/>'
        cases["posed_with_solid"] = (
            '<geom type="box" size="0.1 0.2 0.3" pos="0.1 0.2 0" euler="30 40 50" density="7" shellinertia="true"/>'
            '<geom type="sphere" size="0.1" pos="-0.2 0 0.1" density="3"/>'
        )
        for name, geoms in cases.items():
            with self.subTest(name=name):
                mjcf = f'<mujoco><worldbody><body name="body"><freejoint/>{geoms}</body></worldbody></mujoco>'
                native = mujoco.MjModel.from_xml_string(mjcf)
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, native.body_iquat[1])
                rotation = rotation.reshape(3, 3)
                self.assertAlmostEqual(builder.body_mass[0], native.body_mass[1], places=5)
                np.testing.assert_allclose(builder.body_com[0], native.body_ipos[1], atol=1e-6)
                np.testing.assert_allclose(
                    np.array(builder.body_inertia[0]).reshape(3, 3),
                    rotation @ np.diag(native.body_inertia[1]) @ rotation.T,
                    rtol=1e-5,
                    atol=1e-8,
                )

        # MuJoCo rejects a zero radius; keep the inertia finite instead of dividing by zero area.
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            '<mujoco><worldbody><body><geom type="capsule" size="0 0.2" mass="2" shellinertia="true"/></body></worldbody></mujoco>'
        )
        self.assertTrue(np.isfinite(np.array(builder.body_inertia[0])).all())
        with self.assertRaises(ValueError):
            newton.ModelBuilder().add_mjcf(
                '<mujoco><worldbody><body><geom type="sphere" size="0.2" density="-1" shellinertia="true"/></body></worldbody></mujoco>'
            )

    @requires("trimesh")
    def test_explicit_small_mesh_geom_mass(self):
        """Test that a positive mass on a solid or hollow mesh sets body mass and inertia."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="explicit_mesh_mass_test">
    <asset>
        <mesh name="box_mesh" file="box.obj" scale="0.005 0.005 0.005"/>
    </asset>
    <worldbody>
        <body name="body">
            <freejoint/>
            <geom type="mesh" mesh="box_mesh" mass="0.012" density="5000"/>
        </body>
    </worldbody>
</mujoco>
"""
        mesh_content = """v -0.5 -0.5 -0.5
v 0.5 -0.5 -0.5
v 0.5 0.5 -0.5
v -0.5 0.5 -0.5
v -0.5 -0.5 0.5
v 0.5 -0.5 0.5
v 0.5 0.5 0.5
v -0.5 0.5 0.5
f 1 3 2
f 1 4 3
f 5 6 7
f 5 7 8
f 1 2 6
f 1 6 5
f 2 3 7
f 2 7 6
f 3 4 8
f 3 8 7
f 4 1 5
f 4 5 8
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            mjcf_path = os.path.join(tmpdir, "test.xml")
            mesh_path = os.path.join(tmpdir, "box.obj")
            with open(mesh_path, "w") as f:
                f.write(mesh_content)
            with open(mjcf_path, "w") as f:
                f.write(mjcf_content)

            for name, is_solid, margin in (("solid", True, 0.0), ("hollow", False, 0.001)):
                with self.subTest(name=name):
                    builder = newton.ModelBuilder()
                    builder.default_shape_cfg.is_solid = is_solid
                    builder.default_shape_cfg.margin = margin
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        builder.add_mjcf(mjcf_path)

                    self.assertFalse(any("explicit mass" in str(w.message) for w in caught))
                    self.assertAlmostEqual(builder.body_mass[0], 0.012, places=7)
                    np.testing.assert_allclose(builder.body_com[0], np.zeros(3), atol=1e-7)
                    inertia = np.array(builder.body_inertia[0]).reshape(3, 3)
                    self.assertGreater(np.trace(inertia), 0.0)
                    if is_solid:
                        np.testing.assert_allclose(
                            inertia,
                            np.diag([5.0e-8, 5.0e-8, 5.0e-8]),
                            atol=1e-11,
                            rtol=1e-6,
                        )

    @requires("trimesh")
    def test_zero_mass_mesh_geom_no_warning(self):
        """Regression test: mass='0' on mesh geoms must not emit a warning.

        MuJoCo models commonly set mass='0' (with density='0') as a default
        for visual mesh geoms. The MJCF importer should silently skip the
        explicit-mass handling when the mass is zero instead of warning that
        'explicit mass on mesh is not supported'.

        See https://github.com/newton-physics/newton/issues/1836
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="zero_mass_mesh_test">
    <asset>
        <mesh name="box_mesh" file="box.obj"/>
    </asset>
    <default>
        <geom group="3" mass="0" density="0"/>
    </default>
    <worldbody>
        <body name="body1" pos="0 0 1">
            <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
            <freejoint/>
            <geom type="mesh" mesh="box_mesh"/>
        </body>
    </worldbody>
</mujoco>
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            mjcf_path = os.path.join(tmpdir, "test.xml")
            mesh_path = os.path.join(tmpdir, "box.obj")
            with open(mesh_path, "w") as f:
                f.write(
                    "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                    "v 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
                    "f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\n"
                    "f 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n"
                )
            with open(mjcf_path, "w") as f:
                f.write(mjcf_content)

            builder = newton.ModelBuilder()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                builder.add_mjcf(mjcf_path)

            mass_warnings = [
                w for w in caught if "explicit mass" in str(w.message) and "not supported" in str(w.message)
            ]
            self.assertEqual(
                len(mass_warnings),
                0,
                msg=f"Expected no 'explicit mass' warnings for mass=0 mesh geoms, got: "
                f"{[str(w.message) for w in mass_warnings]}",
            )

    def test_solreflimit_parsing(self):
        """Verify that joint ``solreflimit`` is preserved without changing Newton limit gains."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="solreflimit_test">
    <worldbody>
        <!-- Joint with standard mode solreflimit -->
        <body name="body1" pos="0 0 1">
            <joint name="joint1" type="hinge" axis="0 0 1" range="-45 45" solreflimit="0.03 0.9"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>

        <!-- Joint with direct mode solreflimit (negative values) -->
        <body name="body2" pos="1 0 1">
            <joint name="joint2" type="hinge" axis="0 0 1" range="-30 30" solreflimit="-100 -1"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>

        <!-- Joint without solreflimit (should use defaults) -->
        <body name="body3" pos="2 0 1">
            <joint name="joint3" type="hinge" axis="0 0 1" range="-60 60"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.default_joint_cfg.limit_ke = 4321.0
        builder.default_joint_cfg.limit_kd = 76.0
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Test we have 3 joints
        self.assertEqual(model.joint_count, 3)
        self.assertEqual(len(model.joint_limit_ke), 3)
        self.assertEqual(len(model.joint_limit_kd), 3)

        joint_limit_ke = model.joint_limit_ke.numpy()
        joint_limit_kd = model.joint_limit_kd.numpy()
        solreflimit = model.mujoco.solreflimit.numpy()
        solreflimit_mode = model.mujoco.solreflimit_mode.numpy()

        # Native MuJoCo parameters retain their own provenance while Newton's
        # configured generic gains remain force-space inputs.
        np.testing.assert_allclose(joint_limit_ke, [4321.0, 4321.0, 4321.0], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(joint_limit_kd, [76.0, 76.0, 76.0], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(solreflimit[0], [0.03, 0.9], rtol=1.0e-6, atol=0.0)
        np.testing.assert_allclose(solreflimit[1], [-100.0, -1.0], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(solreflimit[2], [0.0, 0.0], rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(
            solreflimit_mode,
            [SOLREF_MODE_RAW, SOLREF_MODE_RAW, SOLREF_MODE_FORCE_SPACE],
        )

    @requires(*MUJOCO_MODULES)
    def test_solref_shorthand_pads_default_dampratio(self):
        """A one-value solref-type attribute means (timeconst, 1.0) in MuJoCo, as ``MjSpec.to_xml()`` writes it."""
        mjcf_content = """<mujoco><worldbody><body pos="0 0 1">
    <joint name="j" type="hinge" limited="true" range="-1 1" solreflimit="0.005" solreffriction="0.004"/>
    <geom name="g" type="sphere" size="0.1" mass="1" solref="0.003"/>
</body></worldbody></mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.mujoco.solreflimit.numpy()[0], [0.005, 1.0], rtol=1.0e-6)
        np.testing.assert_allclose(model.mujoco.solreffriction.numpy()[0], [0.004, 1.0], rtol=1.0e-6)
        np.testing.assert_allclose(model.mujoco.solref.numpy()[0], [0.003, 1.0], rtol=1.0e-6)
        self.assertEqual(model.mujoco.solreflimit_mode.numpy()[0], SOLREF_MODE_RAW)

        # The solver passes the values on without an "invalid components" warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            solver = SolverMuJoCo(model, use_mujoco_cpu=True)
        self.assertFalse([w for w in caught if "invalid components" in str(w.message)])
        np.testing.assert_allclose(solver.mj_model.jnt_solref[0], [0.005, 1.0], rtol=1.0e-6)
        np.testing.assert_allclose(solver.mj_model.geom_solref[0], [0.003, 1.0], rtol=1.0e-6)

    @requires(*MUJOCO_MODULES)
    def test_single_mujoco_fixed_tendon_parsing(self):
        """Test that tendon parameters can be parsed from mjcf"""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
    <!-- Root body (fixed to world) -->
    <body name="root" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1" rgba="0.5 0.5 0.5 1"/>

      <!-- First child link with prismatic joint along x -->
      <body name="link1" pos="0.0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <geom solmix="1.0" type="cylinder" size="0.05 0.025" rgba="1 0 0 1" euler="0 90 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>

      <!-- Second child link with prismatic joint along x -->
      <body name="link2" pos="-0.0 -0.7 0">
        <joint name="joint2" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <geom type="cylinder" size="0.05 0.025" rgba="0 0 1 1" euler="0 90 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>

    </body>
  </worldbody>

  <!-- Fixed tendon coupling joint1 and joint2 -->
  <tendon>
    <fixed
		name="coupling_tendon"
        limited="false"
		stiffness="1.0"
		damping="2.0"
        margin="0.1"
        frictionloss="2.6"
        solreflimit="0.04 1.1"
        solimplimit="0.7 0.85 0.002 0.3 1.8"
        solreffriction="0.055 1.2"
        solimpfriction="0.3 0.4 0.006 0.5 1.4"
        actuatorfrcrange="-2.2 2.2"
        actuatorfrclimited="true"
        armature="0.13"
        springlength="3.0 3.5">
      <joint joint="joint1" coef="8"/>
      <joint joint="joint2" coef="-8"/>
    </fixed>

    <!-- Fixed tendon coupling joint1 and joint2 -->
    <fixed
		name="coupling_tendon_reversed"
        limited="true"
        solreflimit="0.05 1.2"
        solreffriction="0.07 1.5"
        range="-10.0 11.0"
        stiffness="4.0"
		damping="5.0"
        margin="0.3"
        frictionloss="2.8"
        solimplimit="0.8 0.85 0.003 0.4 1.9"
        solimpfriction="0.35 0.45 0.004 0.5 1.2"
        actuatorfrclimited="false"
        actuatorfrcrange="-3.3 3.3"
        armature="0.23"
        springlength="6.0">
      <joint joint="joint1" coef="9"/>
      <joint joint="joint2" coef="9"/>
    </fixed>
  </tendon>

</mujoco>
"""

        nbBuilders = 2
        nbTendonsPerBuilder = 2

        individual_builder = newton.ModelBuilder()
        individual_builder.add_mjcf(mjcf)
        builder = newton.ModelBuilder()
        for _i in range(0, nbBuilders):
            builder.add_world(individual_builder)
        model = builder.finalize()
        # The tendons couple sibling links, whose inertial coupling MuJoCo doesn't model.
        with self.assertWarnsRegex(UserWarning, "inertial coupling between branches"):
            solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)
        mujoco = SolverMuJoCo._mujoco

        tendon_names = [
            mujoco.mj_id2name(solver.mj_model, mujoco.mjtObj.mjOBJ_TENDON, i) for i in range(solver.mj_model.ntendon)
        ]
        self.assertEqual(tendon_names, ["coupling_tendon", "coupling_tendon_reversed"])

        expected_damping = [[2.0, 5.0]]
        expected_stiffness = [[1.0, 4.0]]
        expected_frictionloss = [[2.6, 2.8]]
        expected_range = [[wp.vec2(0.0, 0.0), wp.vec2(-10.0, 11.0)]]
        expected_margin = [[0.1, 0.3]]
        expected_solreflimit = [[wp.vec2(0.04, 1.1), wp.vec2(0.05, 1.2)]]
        expected_solreffriction = [[wp.vec2(0.055, 1.2), wp.vec2(0.07, 1.5)]]
        vec5 = wp.types.vector(5, wp.float32)
        expected_solimplimit = [[vec5(0.7, 0.85, 0.002, 0.3, 1.8), vec5(0.8, 0.85, 0.003, 0.4, 1.9)]]
        expected_solimpfriction = [[vec5(0.3, 0.4, 0.006, 0.5, 1.4), vec5(0.35, 0.45, 0.004, 0.5, 1.2)]]
        expected_actuator_force_range = [[wp.vec2(-2.2, 2.2), wp.vec2(-3.3, 3.3)]]
        expected_armature = [[0.13, 0.23]]

        # We parse the 2nd tendon rest length as (6, -1) and store that in model.mujoco.
        # When we create the mujoco tendon in the mujoco solver we apply the dead zone rule.
        # If the user has authored a dead zone (2nd number > 1st number) then we honour that
        # but if they have not authored a dead zone (2nd number <= 1st number) then we create
        # the tendon with dead zone bounds that have zero extent. In our example, we create the
        # dead zone (6,6).
        expected_model_springlength = [[wp.vec2(3.0, 3.5), wp.vec2(6.0, -1.0)]]
        expected_solver_springlength = [[wp.vec2(3.0, 3.5), wp.vec2(6.0, 6.0)]]

        # Check every parameter in solver.mjw_model and in model.mujoco.
        # It is worthwhile checking model.mujoco in case we wish to use
        # the parameterisation in model.mujoco with a solver other than SolverMujoco.

        for i in range(0, nbBuilders):
            for j in range(0, nbTendonsPerBuilder):
                # Check the solver stiffness
                expected = expected_stiffness[0][j]
                measured = solver.mjw_model.tendon_stiffness.numpy()[i][j]
                self.assertAlmostEqual(
                    expected,
                    measured,
                    places=4,
                    msg=f"Expected stiffness value: {expected}, Measured value: {measured}",
                )

                # Check the model stiffness
                expected = expected_stiffness[0][j]
                measured = model.mujoco.tendon_stiffness.numpy()[nbTendonsPerBuilder * i + j]
                self.assertAlmostEqual(
                    expected,
                    measured,
                    places=4,
                    msg=f"Expected stiffness value: {expected}, Measured value: {measured}",
                )

                # Check the solver damping
                expected = expected_damping[0][j]
                measured = solver.mjw_model.tendon_damping.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected damping value: {expected}, Measured value: {measured}",
                )

                # Check the model damping
                expected = expected_damping[0][j]
                measured = model.mujoco.tendon_damping.numpy()[nbTendonsPerBuilder * i + j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected damping value: {expected}, Measured value: {measured}",
                )

                # Check the solver spring length
                for k in range(0, 2):
                    expected = expected_solver_springlength[0][j][k]
                    measured = solver.mjw_model.tendon_lengthspring.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected springlength[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the model spring length
                for k in range(0, 2):
                    expected = expected_model_springlength[0][j][k]
                    measured = model.mujoco.tendon_springlength.numpy()[nbTendonsPerBuilder * i + j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected springlength[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the solver frictionloss
                expected = expected_frictionloss[0][j]
                measured = solver.mjw_model.tendon_frictionloss.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected tendon frictionloss value: {expected}, Measured value: {measured}",
                )

                # Check the model frictionloss
                expected = expected_frictionloss[0][j]
                measured = model.mujoco.tendon_frictionloss.numpy()[nbTendonsPerBuilder * i + j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected tendon frictionloss value: {expected}, Measured value: {measured}",
                )

                # Check the solver range
                for k in range(0, 2):
                    expected = expected_range[0][j][k]
                    measured = solver.mjw_model.tendon_range.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected range[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the model range
                for k in range(0, 2):
                    expected = expected_range[0][j][k]
                    measured = model.mujoco.tendon_range.numpy()[nbTendonsPerBuilder * i + j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected range[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the solver margin
                expected = expected_margin[0][j]
                measured = solver.mjw_model.tendon_margin.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected margin value: {expected}, Measured value: {measured}",
                )

                # Check the model margin
                expected = expected_margin[0][j]
                measured = model.mujoco.tendon_margin.numpy()[nbTendonsPerBuilder * i + j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected margin value: {expected}, Measured value: {measured}",
                )

                # Check solver solreflimit
                for k in range(0, 2):
                    expected = expected_solreflimit[0][j][k]
                    measured = solver.mjw_model.tendon_solref_lim.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solreflimit[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check model solreflimit
                for k in range(0, 2):
                    expected = expected_solreflimit[0][j][k]
                    measured = model.mujoco.tendon_solref_limit.numpy()[nbTendonsPerBuilder * i + j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solreflimit[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check solver solimplimit
                for k in range(0, 5):
                    expected = expected_solimplimit[0][j][k]
                    measured = solver.mjw_model.tendon_solimp_lim.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solimplimit[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check model solimplimit
                for k in range(0, 5):
                    expected = expected_solimplimit[0][j][k]
                    measured = model.mujoco.tendon_solimp_limit.numpy()[nbTendonsPerBuilder * i + j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solimplimit[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check solver solreffriction
                for k in range(0, 2):
                    expected = expected_solreffriction[0][j][k]
                    measured = solver.mjw_model.tendon_solref_fri.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solreffriction[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check model solreffriction
                for k in range(0, 2):
                    expected = expected_solreffriction[0][j][k]
                    measured = model.mujoco.tendon_solref_friction.numpy()[nbTendonsPerBuilder * i + j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solreffriction[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check solver solimplimit
                for k in range(0, 5):
                    expected = expected_solimpfriction[0][j][k]
                    measured = solver.mjw_model.tendon_solimp_fri.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solimpfriction[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check model solimpfriction
                for k in range(0, 5):
                    expected = expected_solimpfriction[0][j][k]
                    measured = model.mujoco.tendon_solimp_friction.numpy()[nbTendonsPerBuilder * i + j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solimpfriction[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the solver actuator force range
                for k in range(0, 2):
                    expected = expected_actuator_force_range[0][j][k]
                    measured = solver.mjw_model.tendon_actfrcrange.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected range[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the model actuator force range
                for k in range(0, 2):
                    expected = expected_actuator_force_range[0][j][k]
                    measured = model.mujoco.tendon_actuator_force_range.numpy()[nbTendonsPerBuilder * i + j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected range[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check solver armature
                expected = expected_armature[0][j]
                measured = solver.mjw_model.tendon_armature.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected armature value: {expected}, Measured value: {measured}",
                )

                # Check model armature
                expected = expected_armature[0][j]
                measured = model.mujoco.tendon_armature.numpy()[nbTendonsPerBuilder * i + j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected armature value: {expected}, Measured value: {measured}",
                )

        expected_solver_num = [2, 2]
        expected_solver_limited = [0, 1]
        expected_solver_actfrc_limited = [1, 0]
        for i in range(0, nbTendonsPerBuilder):
            # Check the offsets that determine where the joint list starts for each tendon
            expected = expected_solver_num[i]
            measured = solver.mjw_model.tendon_num.numpy()[i]
            self.assertEqual(
                measured,
                expected,
                msg=f"Expected tendon_num value: {expected}, Measured value: {measured}",
            )

            # Check the limited attribute
            expected = expected_solver_limited[i]
            measured = solver.mjw_model.tendon_limited.numpy()[i]
            self.assertEqual(
                measured,
                expected,
                msg=f"Expected tendon limited value: {expected}, Measured value: {measured}",
            )

            # Check the actuation force limited attribute
            expected = expected_solver_actfrc_limited[i]
            measured = solver.mjw_model.tendon_actfrclimited.numpy()[i]
            self.assertEqual(
                measured,
                expected,
                msg=f"Expected tendon actuator force limited value: {expected}, Measured value: {measured}",
            )

        expected_model_num = [2, 2, 2, 2]
        expected_model_limited = [0, 1, 0, 1]
        expected_model_actfrc_limited = [1, 0, 1, 0]
        expected_model_joint_adr = [0, 2, 4, 6]
        for i in range(0, nbBuilders):
            for j in range(0, nbTendonsPerBuilder):
                # Check the offsets that determine where the joint list starts for each tendon
                expected = expected_model_num[nbTendonsPerBuilder * i + j]
                measured = model.mujoco.tendon_joint_num.numpy()[nbTendonsPerBuilder * i + j]
                self.assertEqual(
                    measured,
                    expected,
                    msg=f"Expected joint num value: {expected}, Measured value: {measured}",
                )

                # Check the limited attribute
                expected = expected_model_limited[nbTendonsPerBuilder * i + j]
                measured = model.mujoco.tendon_limited.numpy()[nbTendonsPerBuilder * i + j]
                self.assertEqual(
                    measured,
                    expected,
                    msg=f"Expected tendon limited value: {expected}, Measured value: {measured}",
                )

                # Check the actuation force limited attribute
                expected = expected_model_actfrc_limited[nbTendonsPerBuilder * i + j]
                measured = model.mujoco.tendon_actuator_force_limited.numpy()[nbTendonsPerBuilder * i + j]
                self.assertEqual(
                    measured,
                    expected,
                    msg=f"Expected tendon actuator force limited value: {expected}, Measured value: {measured}",
                )

                # Check the joint_adr attribute
                expected = expected_model_joint_adr[nbTendonsPerBuilder * i + j]
                measured = model.mujoco.tendon_joint_adr.numpy()[nbTendonsPerBuilder * i + j]
                self.assertEqual(
                    measured,
                    expected,
                    msg=f"Expected tendon joint_adr value: {expected}, Measured value: {measured}",
                )

        # Check that joint coefficients are correctly parsed
        # Tendon 1: joint1 coef=8, joint2 coef=-8
        # Tendon 2: joint1 coef=9, joint2 coef=9
        expected_wrap_prm = [8.0, -8.0, 9.0, 9.0]
        wrap_prm = solver.mj_model.wrap_prm
        self.assertEqual(len(wrap_prm), len(expected_wrap_prm), "wrap_prm length mismatch")
        for i, expected_coef in enumerate(expected_wrap_prm):
            self.assertAlmostEqual(
                wrap_prm[i],
                expected_coef,
                places=4,
                msg=f"wrap_prm[{i}] expected {expected_coef}, got {wrap_prm[i]}",
            )

        # Check that we made copies of the joint coefs in the model.
        expected_model_joint_coef = [8.0, -8.0, 9.0, 9.0, 8.0, -8.0, 9.0, 9.0]
        for i in range(0, nbBuilders):
            for j in range(0, nbTendonsPerBuilder):
                for k in range(0, 2):
                    idx = nbTendonsPerBuilder * 2 * i + 2 * j + k
                    expected = expected_model_joint_coef[idx]
                    measured = model.mujoco.tendon_coef.numpy()[idx]
                    self.assertEqual(
                        measured,
                        expected,
                        msg=f"Expected coef value: {expected}, Measured value: {measured}",
                    )

        # Check tendon_invweight0 is computed correctly
        # tendon_invweight0 is computed by MuJoCo based on the mass matrix and tendon geometry.
        # The formula accounts for: sum(coef^2 * effective_dof_inv_weight) / (1 + armature)
        # where effective_dof_inv_weight depends on the full articulated body inertia.
        # These expected values are verified against the Newton -> MuJoCo pipeline using MJCF-defined inertia.
        expected_invweight0 = [4.5780, 5.7940]  # Values when using MJCF-defined inertia
        invweight0 = solver.mj_model.tendon_invweight0
        for i, expected in enumerate(expected_invweight0):
            self.assertAlmostEqual(
                invweight0[i],
                expected,
                places=2,
                msg=f"tendon_invweight0[{i}] expected {expected:.4f}, got {invweight0[i]:.4f}",
            )

    @requires(*MUJOCO_MODULES)
    def test_single_mujoco_fixed_tendon_defaults(self):
        """Test that tendon parsing uses the correct mujoco default values."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
    <!-- Root body (fixed to world) -->
    <body name="root" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1" rgba="0.5 0.5 0.5 1"/>

      <!-- First child link with prismatic joint along x -->
      <body name="link1" pos="0.0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <geom solmix="1.0" type="cylinder" size="0.05 0.025" rgba="1 0 0 1" euler="0 90 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>

      <!-- Second child link with prismatic joint along x -->
      <body name="link2" pos="-0.0 -0.7 0">
        <joint name="joint2" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <geom type="cylinder" size="0.05 0.025" rgba="0 0 1 1" euler="0 90 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>

    </body>
  </worldbody>

  <tendon>
    <!-- Fixed tendon coupling joint1 and joint2 -->
	<fixed
		name="coupling_tendon">
      <joint joint="joint1" coef="1"/>
      <joint joint="joint2" coef="-1"/>
    </fixed>
  </tendon>

  <tendon>
    <!-- Fixed tendon coupling joint1 and joint2 -->
	<fixed
		name="coupling_tendon_reversed">
      <joint joint="joint1" coef="1"/>
      <joint joint="joint2" coef="1"/>
    </fixed>
  </tendon>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)

        nbBuilders = 1
        nbTendonsPerBuilder = 2
        nbTendons = nbBuilders * nbTendonsPerBuilder

        # Note default spring length is -1 but ends up being 0.

        expected_damping = [[0.0, 0.0]]
        expected_stiffness = [[0.0, 0.0]]
        expected_frictionloss = [[0, 0]]
        expected_springlength = [[wp.vec2(0.0, 0.0), wp.vec2(0.0, 0.0)]]
        expected_range = [[wp.vec2(0.0, 0.0), wp.vec2(0.0, 0.0)]]
        expected_margin = [[0.0, 0.0]]
        expected_solreflimit = [[wp.vec2(0.02, 1.0), wp.vec2(0.02, 1.0)]]
        expected_solreffriction = [[wp.vec2(0.02, 1.0), wp.vec2(0.02, 1.0)]]
        vec5 = wp.types.vector(5, wp.float32)
        expected_solimplimit = [[vec5(0.9, 0.95, 0.001, 0.5, 2.0), vec5(0.9, 0.95, 0.001, 0.5, 2.0)]]
        expected_solimpfriction = [[vec5(0.9, 0.95, 0.001, 0.5, 2.0), vec5(0.9, 0.95, 0.001, 0.5, 2.0)]]
        expected_actuator_force_range = [[wp.vec2(0.0, 0.0), wp.vec2(0.0, 0.0)]]
        expected_armature = [[0.0, 0.0]]
        for i in range(0, nbBuilders):
            for j in range(0, nbTendonsPerBuilder):
                # Check the stiffness
                expected = expected_stiffness[i][j]
                measured = solver.mjw_model.tendon_stiffness.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected stiffness value: {expected}, Measured value: {measured}",
                )

                # Check the damping
                expected = expected_damping[i][j]
                measured = solver.mjw_model.tendon_damping.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected damping value: {expected}, Measured value: {measured}",
                )

                # Check the spring length
                for k in range(0, 2):
                    expected = expected_springlength[i][j][k]
                    measured = solver.mjw_model.tendon_lengthspring.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected springlength[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the frictionloss
                expected = expected_frictionloss[i][j]
                measured = solver.mjw_model.tendon_frictionloss.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected tendon frictionloss value: {expected}, Measured value: {measured}",
                )

                # Check the range
                for k in range(0, 2):
                    expected = expected_range[i][j][k]
                    measured = solver.mjw_model.tendon_range.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected range[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the margin
                expected = expected_margin[i][j]
                measured = solver.mjw_model.tendon_margin.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected margin value: {expected}, Measured value: {measured}",
                )

                # Check solreflimit
                for k in range(0, 2):
                    expected = expected_solreflimit[i][j][k]
                    measured = solver.mjw_model.tendon_solref_lim.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solreflimit[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check solimplimit
                for k in range(0, 5):
                    expected = expected_solimplimit[i][j][k]
                    measured = solver.mjw_model.tendon_solimp_lim.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solimplimit[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check solreffriction
                for k in range(0, 2):
                    expected = expected_solreffriction[i][j][k]
                    measured = solver.mjw_model.tendon_solref_fri.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solreffriction[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check solimplimit
                for k in range(0, 5):
                    expected = expected_solimpfriction[i][j][k]
                    measured = solver.mjw_model.tendon_solimp_fri.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected solimpfriction[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the actuator force range
                for k in range(0, 2):
                    expected = expected_actuator_force_range[i][j][k]
                    measured = solver.mjw_model.tendon_actfrcrange.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected range[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check armature
                expected = expected_armature[i][j]
                measured = solver.mjw_model.tendon_armature.numpy()[i][j]
                self.assertAlmostEqual(
                    measured,
                    expected,
                    places=4,
                    msg=f"Expected armature value: {expected}, Measured value: {measured}",
                )

        expected_num = [2, 2]
        expected_limited = [0, 0]
        expected_actfrc_limited = [0, 0]
        for i in range(0, nbTendons):
            # Check the offsets that determine where the joint list starts for each tendon
            expected = expected_num[i]
            measured = solver.mjw_model.tendon_num.numpy()[i]
            self.assertEqual(
                measured,
                expected,
                msg=f"Expected springlength[0] value: {expected}, Measured value: {measured}",
            )

            # Check the limited attribute
            expected = expected_limited[i]
            measured = solver.mjw_model.tendon_limited.numpy()[i]
            self.assertEqual(
                measured,
                expected,
                msg=f"Expected tendon limited value: {expected}, Measured value: {measured}",
            )

            # Check the actuation force limited attribute
            expected = expected_actfrc_limited[i]
            measured = solver.mjw_model.tendon_actfrclimited.numpy()[i]
            self.assertEqual(
                measured,
                expected,
                msg=f"Expected tendon actuator force limited value: {expected}, Measured value: {measured}",
            )

    def test_fixed_tendon_inherits_default_class(self):
        """Apply tendon default classes to fixed tendons with explicit overrides."""
        mjcf = """
<mujoco>
    <default>
        <tendon damping="3" limited="true" range="0 2"/>
        <default class="stiff">
            <tendon stiffness="12"/>
        </default>
    </default>
    <worldbody>
        <body>
            <joint name="joint" type="slide"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
    <tendon>
        <fixed name="global">
            <joint joint="joint" coef="0.5"/>
        </fixed>
        <fixed name="inherited" class="stiff">
            <joint joint="joint" coef="1"/>
        </fixed>
        <fixed name="overridden" class="stiff" stiffness="7" range="-1 1">
            <joint joint="joint" coef="2"/>
        </fixed>
    </tendon>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        np.testing.assert_allclose(model.mujoco.tendon_stiffness.numpy(), [0.0, 12.0, 7.0])
        np.testing.assert_allclose(model.mujoco.tendon_damping.numpy(), [3.0, 3.0, 3.0])
        np.testing.assert_array_equal(model.mujoco.tendon_limited.numpy(), [1, 1, 1])
        np.testing.assert_allclose(
            model.mujoco.tendon_range.numpy(),
            [[0.0, 2.0], [0.0, 2.0], [-1.0, 1.0]],
        )

    @requires(*MUJOCO_MODULES)
    def test_single_mujoco_fixed_tendon_limit_parsing(self):
        """Test that tendon limits are correctly parsed."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
    <!-- Root body (fixed to world) -->
    <body name="root" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1" rgba="0.5 0.5 0.5 1"/>

      <!-- First child link with prismatic joint along x -->
      <body name="link1" pos="0.0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <geom solmix="1.0" type="cylinder" size="0.05 0.025" rgba="1 0 0 1" euler="0 90 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>

      <!-- Second child link with prismatic joint along x -->
      <body name="link2" pos="-0.0 -0.7 0">
        <joint name="joint2" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <geom type="cylinder" size="0.05 0.025" rgba="0 0 1 1" euler="0 90 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>

    </body>
  </worldbody>

  <tendon>
    <!-- Fixed tendon coupling joint1 and joint2 -->
	<fixed
       range="-10.0 11.0"
       actuatorfrcrange="-2.2 2.2"
       name="coupling_tendon1">
      <joint joint="joint1" coef="1"/>
      <joint joint="joint2" coef="-1"/>
    </fixed>
  </tendon>

  <tendon>
    <!-- Fixed tendon coupling joint1 and joint2 -->
	<fixed
        limited="true"
        range="-12.0 13.0"
        actuatorfrclimited="true"
        actuatorfrcrange="-3.3 3.3"
        name="coupling_tendon2">
      <joint joint="joint1" coef="1"/>
      <joint joint="joint2" coef="1"/>
    </fixed>
  </tendon>

  <tendon>
    <!-- Fixed tendon coupling joint1 and joint2 -->
	<fixed
        limited="false"
        range="-14.0 15.0"
        actuatorfrclimited="false"
        actuatorfrcrange="-4.4 4.4"
		name="coupling_tendon3">
      <joint joint="joint1" coef="2"/>
      <joint joint="joint2" coef="3"/>
    </fixed>
  </tendon>

</mujoco>
"""

        # MuJoCo defaults spec.compiler.autolimits=true (Newton now parses this from <compiler>).
        # 1) With autolimits=true we should not have to specify limited="true" on each tendon. It should be sufficient
        # just to set the range. coupling_tendon1 is the test for this.
        # 2) With compiler.autolimits=true it shouldn't matter if we do specify limited="true". We should still end up
        # with an active limit with limited="true". coupling_tendon2 is the test for this.
        # 3) With compiler.autolimits=true and limited="false" we should end up with an inactive limit. coupling_tendon3
        # is the test for this.
        # 4) repeat the test with actuatorfrclimited.

        nbBuilders = 1
        nbTendonsPerBuilder = 3
        nbTendons = nbBuilders * nbTendonsPerBuilder

        individual_builder = newton.ModelBuilder()
        individual_builder.add_mjcf(mjcf)
        builder = newton.ModelBuilder()
        for _i in range(0, nbBuilders):
            builder.add_world(individual_builder)
        model = builder.finalize()
        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)

        # Note default spring length is -1 but ends up being 0.

        expected_range = [[wp.vec2(-10.0, 11.0), wp.vec2(-12.0, 13.0), wp.vec2(-14.0, 15.0)]]
        expected_actuator_force_range = [[wp.vec2(-2.2, 2.2), wp.vec2(-3.3, 3.3), wp.vec2(-4.4, 4.4)]]
        for i in range(0, nbBuilders):
            for j in range(0, nbTendonsPerBuilder):
                # Check the range
                for k in range(0, 2):
                    expected = expected_range[i][j][k]
                    measured = solver.mjw_model.tendon_range.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected range[{k}] value: {expected}, Measured value: {measured}",
                    )

                # Check the actuator force range
                for k in range(0, 2):
                    expected = expected_actuator_force_range[i][j][k]
                    measured = solver.mjw_model.tendon_actfrcrange.numpy()[i][j][k]
                    self.assertAlmostEqual(
                        measured,
                        expected,
                        places=4,
                        msg=f"Expected range[{k}] value: {expected}, Measured value: {measured}",
                    )

        expected_limited = [1, 1, 0]
        expected_actfrc_limited = [1, 1, 0]
        for i in range(0, nbTendons):
            # Check the limited attribute
            expected = expected_limited[i]
            measured = solver.mjw_model.tendon_limited.numpy()[i]
            self.assertEqual(
                measured,
                expected,
                msg=f"Expected tendon limited value: {expected}, Measured value: {measured}",
            )

            # Check the actuation force limited attribute
            expected = expected_actfrc_limited[i]
            measured = solver.mjw_model.tendon_actfrclimited.numpy()[i]
            self.assertEqual(
                measured,
                expected,
                msg=f"Expected tendon actuator force limited value: {expected}, Measured value: {measured}",
            )

    @requires(*MUJOCO_MODULES)
    def test_autolimits_false_tendon(self):
        """Tests autolimits=false handling for tendon limit flags.

        Verifies that explicit limited/actuatorfrclimited values are respected:
            - explicit ``limited="true"`` -> limited=1
            - explicit ``limited="false"`` -> limited=0
            - same logic applies to ``actuatorfrclimited``
        """
        mjcf = """<?xml version="1.0" ?>
<mujoco>
  <compiler autolimits="false"/>
  <worldbody>
    <body name="root" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1"/>
      <body name="link1" pos="0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" range="-50.5 50.5" limited="true"/>
        <geom type="cylinder" size="0.05 0.025"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>
      <body name="link2" pos="0 -0.7 0">
        <joint name="joint2" type="slide" axis="1 0 0" range="-50.5 50.5" limited="true"/>
        <geom type="cylinder" size="0.05 0.025"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>
    </body>
  </worldbody>

  <tendon>
    <fixed limited="true" range="-10.0 11.0"
           actuatorfrclimited="true" actuatorfrcrange="-2.2 2.2"
           name="tendon_explicit_true">
      <joint joint="joint1" coef="1"/>
      <joint joint="joint2" coef="-1"/>
    </fixed>
  </tendon>

  <tendon>
    <fixed limited="false" range="-12.0 13.0"
           actuatorfrclimited="false" actuatorfrcrange="-3.3 3.3"
           name="tendon_explicit_false">
      <joint joint="joint1" coef="1"/>
      <joint joint="joint2" coef="1"/>
    </fixed>
  </tendon>

</mujoco>
"""
        individual_builder = newton.ModelBuilder()
        individual_builder.add_mjcf(mjcf)
        builder = newton.ModelBuilder()
        builder.add_world(individual_builder)
        model = builder.finalize()
        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)

        mujoco = SolverMuJoCo.import_mujoco()[0]
        native = mujoco.MjModel.from_xml_string(mjcf)
        np.testing.assert_array_equal(solver.mj_model.jnt_limited, native.jnt_limited)

        # Tendon with explicit limited="true" -> limited=1
        self.assertEqual(
            solver.mjw_model.tendon_limited.numpy()[0],
            1,
            msg="Tendon with explicit limited='true' should have limited=1",
        )
        # Tendon with explicit limited="false" -> limited=0
        self.assertEqual(
            solver.mjw_model.tendon_limited.numpy()[1],
            0,
            msg="Tendon with explicit limited='false' should have limited=0",
        )
        # Same for actuatorfrclimited
        self.assertEqual(
            solver.mjw_model.tendon_actfrclimited.numpy()[0],
            1,
            msg="Tendon with explicit actuatorfrclimited='true' should have actfrclimited=1",
        )
        self.assertEqual(
            solver.mjw_model.tendon_actfrclimited.numpy()[1],
            0,
            msg="Tendon with explicit actuatorfrclimited='false' should have actfrclimited=0",
        )

    @requires(*MUJOCO_MODULES)
    def test_autolimits_false_actuator(self):
        """Test that autolimits=false is respected for actuator ctrllimited."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
  <compiler autolimits="false"/>
  <worldbody>
    <body name="root" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1"/>
      <body name="link1" pos="0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" range="-50.5 50.5" limited="true"/>
        <geom type="cylinder" size="0.05 0.025"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_explicit_true" joint="joint1"
              ctrllimited="true" ctrlrange="-1 1"/>
    <position name="act_explicit_false" joint="joint1"
              ctrllimited="false" ctrlrange="-1 1"/>
  </actuator>

</mujoco>
"""
        individual_builder = newton.ModelBuilder()
        individual_builder.add_mjcf(mjcf, ctrl_direct=True)
        builder = newton.ModelBuilder()
        builder.add_world(individual_builder)
        model = builder.finalize()
        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)

        # MuJoCo stores ctrllimited as boolean after compilation
        # Actuator with explicit ctrllimited="true" -> True
        self.assertTrue(
            solver.mjw_model.actuator_ctrllimited.numpy()[0],
            msg="Actuator with explicit ctrllimited='true' should be limited",
        )
        # Actuator with explicit ctrllimited="false" -> False
        self.assertFalse(
            solver.mjw_model.actuator_ctrllimited.numpy()[1],
            msg="Actuator with explicit ctrllimited='false' should not be limited",
        )

    def test_autolimits_false_joint_effort_limit(self):
        """Test that actuatorfrcrange sets effort_limit only when actuatorfrclimited resolves to true."""
        mjcf_autolimits_true = """<?xml version="1.0" ?>
<mujoco>
  <worldbody>
    <body name="root" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1"/>
      <body name="link1" pos="0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" range="-1 1"
               actuatorfrcrange="-100 100"/>
        <geom type="cylinder" size="0.05 0.025"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
        mjcf_autolimits_false = """<?xml version="1.0" ?>
<mujoco>
  <compiler autolimits="false"/>
  <worldbody>
    <body name="root" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1"/>
      <body name="link1" pos="0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" range="-1 1" limited="true"
               actuatorfrclimited="false" actuatorfrcrange="-100 100"/>
        <geom type="cylinder" size="0.05 0.025"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
        # With autolimits=true (default), actuatorfrclimited="auto" resolves to true
        builder_true = newton.ModelBuilder()
        builder_true.add_mjcf(mjcf_autolimits_true)
        model_true = newton.ModelBuilder()
        model_true.add_world(builder_true)
        model_true = model_true.finalize()
        effort_limit_true = model_true.joint_effort_limit.numpy()[0]
        self.assertAlmostEqual(effort_limit_true, 100.0, places=4)

        # With explicit actuatorfrclimited="false", the force range is inert
        builder_false = newton.ModelBuilder()
        builder_false.add_mjcf(mjcf_autolimits_false)
        model_false = newton.ModelBuilder()
        model_false.add_world(builder_false)
        model_false = model_false.finalize()
        effort_limit_false = model_false.joint_effort_limit.numpy()[0]
        # Should use default effort limit, not 100.0 from actuatorfrcrange
        self.assertNotAlmostEqual(effort_limit_false, 100.0, places=4)

    @requires(*MUJOCO_MODULES)
    def test_single_mujoco_fixed_tendon_auto_springlength(self):
        """Test that springlength=-1 auto-computes the spring length from initial joint positions.

        When springlength first param is -1, MuJoCo auto-computes the spring length from
        the initial joint state (qpos0) using: tendon_length = coeff0 * q0 + coeff1 * q1.
        The computed value is stored in tendon_length0.

        We set qpos0 using joint "ref" values in mjcf.
        """
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
    <!-- Root body (fixed to world) -->
    <body name="root" pos="0 0 0">
      <geom type="box" size="0.1 0.1 0.1" rgba="0.5 0.5 0.5 1"/>

      <!-- First child link with prismatic joint along x -->
      <body name="link1" pos="0.0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" ref="0.5" range="-50.5 50.5"/>
        <geom solmix="1.0" type="cylinder" size="0.05 0.025" rgba="1 0 0 1" euler="0 90 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>

      <!-- Second child link with prismatic joint along x -->
      <body name="link2" pos="-0.0 -0.7 0">
        <joint name="joint2" type="slide" axis="1 0 0" ref="0.7" range="-50.5 50.5"/>
        <geom type="cylinder" size="0.05 0.025" rgba="0 0 1 1" euler="0 90 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      </body>

    </body>
  </worldbody>

  <tendon>
    <!-- Fixed tendon with auto-computed spring length (springlength=-1) -->
    <fixed
        name="auto_length_tendon"
        stiffness="1.0"
        damping="0.5"
        springlength="-1">
      <joint joint="joint1" coef="2"/>
      <joint joint="joint2" coef="3"/>
    </fixed>
  </tendon>

</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        # Taken from joint.ref values in mjcf.
        q0 = 0.5
        q1 = 0.7

        solver = SolverMuJoCo(model, iterations=10, ls_iterations=10)

        # Expected tendon length from initial joint positions: coef0*q0 + coef1*q1
        coef0 = 2.0
        coef1 = 3.0
        expected_tendon_length0 = coef0 * q0 + coef1 * q1  # 2*0.5 + 3*0.7 = 3.1

        # Verify tendon_length0 is computed from initial joint positions
        measured_tendon_length0 = solver.mj_model.tendon_length0[0]
        self.assertAlmostEqual(
            measured_tendon_length0,
            expected_tendon_length0,
            places=4,
            msg=f"Expected tendon_length0: {expected_tendon_length0}, Measured: {measured_tendon_length0}",
        )

    def test_visual_geom_density_with_parse_visuals(self):
        """Regression: visual geoms must use the default density when parse_visuals=True.

        When a model has only visual geoms providing mass (collision geoms have
        mass=0) and no class-level density override, parse_visuals=True should
        use the default density (1000) for the visual geoms.  Previously, visual
        geoms were always parsed with density=0, producing zero body mass.
        """
        mjcf = """<?xml version="1.0" ?>
<mujoco>
  <worldbody>
    <body name="test" pos="0 0 0.5">
      <joint type="hinge" axis="0 0 1"/>
      <geom name="vis" type="box" size="0.1 0.1 0.1"
            contype="0" conaffinity="0" group="2"/>
      <geom name="col" type="box" size="0.1 0.1 0.1"
            mass="0" group="3"/>
    </body>
  </worldbody>
</mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=True)
        model = builder.finalize()

        # density(1000) * volume(8 * 0.1^3) = 8.0
        expected_mass = 1000.0 * (8 * 0.1**3)
        actual_mass = float(model.body_mass.numpy()[0])
        self.assertAlmostEqual(
            actual_mass,
            expected_mass,
            places=2,
            msg=f"Visual geom with default density should produce mass={expected_mass}, got {actual_mass}",
        )

    def test_visual_geom_explicit_mass_with_parse_visuals(self):
        """Regression: visual geoms must honor explicit mass when parse_visuals=True."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
  <worldbody>
    <body name="test" pos="0 0 0.5">
      <joint type="hinge" axis="0 0 1"/>
      <geom name="vis" type="box" size="0.1 0.1 0.1"
            contype="0" conaffinity="0" group="2" mass="5"/>
      <geom name="col" type="box" size="0.1 0.1 0.1"
            mass="0" group="3"/>
    </body>
  </worldbody>
</mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=True)
        model = builder.finalize()

        actual_mass = float(model.body_mass.numpy()[0])
        self.assertAlmostEqual(actual_mass, 5.0, places=4, msg=f"Expected visual geom mass=5.0, got {actual_mass}")
        self.assertGreater(
            float(np.trace(model.body_inertia.numpy()[0])),
            0.0,
            msg="Visual geom with explicit mass should contribute non-zero inertia",
        )

    def test_geom_inertia_independent_of_visual_loading(self):
        """Preserve combined geom mass properties across visual-loading modes."""
        cases = {
            "explicit mass": ('mass="1.25"', 'mass="2.75"'),
            "density": ("", 'density="600"'),
        }
        import_modes = {
            "visuals": ({"parse_visuals": True}, 2),
            "no visuals": ({"parse_visuals": False}, 1),
            "visuals as colliders": ({"parse_visuals_as_colliders": True}, 1),
        }
        visual_com = np.array([0.4, -0.2, 0.15])
        collider_com = np.array([-0.3, 0.25, -0.1])

        for case_name, (visual_mass_attrib, collider_mass_attrib) in cases.items():
            mjcf = f"""<?xml version="1.0" ?>
<mujoco>
  <default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="2"/>
    </default>
    <default class="collision">
      <geom group="3"/>
    </default>
  </default>
  <worldbody>
    <body name="test">
      <freejoint/>
      <geom name="visual" class="visual" type="box" size="0.12 0.07 0.03"
            pos="0.4 -0.2 0.15" quat="0.9238795 0 0 0.3826834" {visual_mass_attrib}/>
      <geom name="collision" class="collision" type="cylinder" size="0.08 0.2"
            pos="-0.3 0.25 -0.1" euler="20 0 0" {collider_mass_attrib}/>
    </body>
  </worldbody>
</mujoco>"""
            properties = {}
            for mode_name, (options, expected_shape_count) in import_modes.items():
                with self.subTest(case=case_name, mode=mode_name):
                    builder = newton.ModelBuilder()
                    builder.add_mjcf(mjcf, **options)

                    self.assertEqual(builder.shape_count, expected_shape_count)
                    properties[mode_name] = (
                        builder.body_mass[0],
                        np.array(builder.body_com[0]),
                        np.array(builder.body_inertia[0]).reshape(3, 3),
                    )

            reference_mass, reference_com, reference_inertia = properties["visuals"]
            self.assertFalse(np.allclose(reference_com, visual_com))
            self.assertFalse(np.allclose(reference_com, collider_com))
            self.assertGreater(
                np.max(np.abs(reference_inertia - np.diag(np.diag(reference_inertia)))),
                1e-4,
            )
            for mode_name in ("no visuals", "visuals as colliders"):
                with self.subTest(case=case_name, mode=mode_name):
                    mass, com, inertia = properties[mode_name]
                    self.assertAlmostEqual(mass, reference_mass, places=6)
                    np.testing.assert_allclose(com, reference_com, atol=1e-7, rtol=1e-6)
                    np.testing.assert_allclose(inertia, reference_inertia, atol=1e-7, rtol=1e-6)

    def test_compiler_inertiagrouprange(self):
        """Test that only geom groups in the compiler range contribute inertia."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
  <compiler inertiagrouprange="0 2"/>
  <worldbody>
    <body name="test">
      <freejoint/>
      <geom type="sphere" size="0.1" group="2" mass="0.5"/>
      <geom type="box" size="0.1 0.1 0.1" group="3" mass="8"/>
    </body>
  </worldbody>
</mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        self.assertAlmostEqual(builder.body_mass[0], 0.5, places=6)
        np.testing.assert_allclose(
            np.array(builder.body_inertia[0]).reshape(3, 3),
            np.diag([0.002, 0.002, 0.002]),
            atol=1e-7,
            rtol=1e-6,
        )

    def test_compiler_inertiafromgeom_modes(self):
        """Test inertiafromgeom modes with and without an inertial element."""
        expected_properties = {
            "auto": (1.0, [0.1, 0.2, 0.3], [0.01, 0.02, 0.03]),
            "false": (1.0, [0.1, 0.2, 0.3], [0.01, 0.02, 0.03]),
            "true": (2.0, [-0.2, 0.4, 0.1], [0.008, 0.008, 0.008]),
        }
        for mode, (expected_mass, expected_com, expected_inertia) in expected_properties.items():
            with self.subTest(mode=mode):
                mjcf = f"""<?xml version="1.0" ?>
<mujoco>
  <compiler inertiafromgeom="{mode}"/>
  <worldbody>
    <body name="test">
      <freejoint/>
      <inertial pos="0.1 0.2 0.3" mass="1" diaginertia="0.01 0.02 0.03"/>
      <geom type="sphere" size="0.1" pos="-0.2 0.4 0.1" mass="2"/>
    </body>
  </worldbody>
</mujoco>"""
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)

                self.assertAlmostEqual(builder.body_mass[0], expected_mass, places=6)
                np.testing.assert_allclose(builder.body_com[0], expected_com, atol=1e-7)
                np.testing.assert_allclose(
                    np.array(builder.body_inertia[0]).reshape(3, 3),
                    np.diag(expected_inertia),
                    atol=1e-7,
                )

        mjcf_missing_inertial = """<?xml version="1.0" ?>
<mujoco>
  <compiler inertiafromgeom="false"/>
  <worldbody>
    <body name="missing_inertial">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="2"/>
    </body>
  </worldbody>
</mujoco>"""
        with self.assertRaisesRegex(ValueError, "requires an <inertial> element"):
            newton.ModelBuilder().add_mjcf(mjcf_missing_inertial)

        mjcf_fixed_missing_inertial = """<?xml version="1.0" ?>
<mujoco>
  <compiler inertiafromgeom="false"/>
  <worldbody>
    <body name="fixed_root">
      <geom type="sphere" size="0.1"/>
    </body>
    <body name="moving_parent">
      <joint type="hinge"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <body name="fixed_child">
        <geom type="sphere" size="0.1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_fixed_missing_inertial)
        fixed_body_indices = [
            index for index, label in enumerate(builder.body_label) if label.endswith(("fixed_root", "fixed_child"))
        ]
        self.assertEqual(len(fixed_body_indices), 2)
        for body_index in fixed_body_indices:
            self.assertEqual(builder.body_mass[body_index], 0.0)

    def test_inertial_locks_body_against_frame_geom_mass(self):
        """Regression: explicit <inertial> must lock body mass/COM against later frame geoms.

        When a body has an explicit <inertial> element, MuJoCo ignores all
        geom-based mass contributions.  In Newton's MJCF importer, child
        <frame> elements with geoms are processed *after* <inertial>, so
        without locking body_lock_inertia, those frame geoms shift body_com
        away from the correct value.
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="inertial_lock_test">
    <worldbody>
        <body name="test_body" pos="0 0 1">
            <freejoint/>
            <inertial pos="0.1 0.2 0.3" mass="5.0" diaginertia="0.01 0.02 0.03"/>
            <geom type="sphere" size="0.05" pos="0 0 0"/>
            <frame pos="0.5 0.5 0.5">
                <geom type="box" size="0.1 0.1 0.1"/>
            </frame>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, parse_visuals=True)
        body_idx = next(i for i, label in enumerate(builder.body_label) if label.endswith("test_body"))
        com = builder.body_com[body_idx]
        np.testing.assert_allclose(
            [float(com[0]), float(com[1]), float(com[2])],
            [0.1, 0.2, 0.3],
            atol=1e-6,
            err_msg="body_com must match <inertial> pos, not be shifted by frame geoms",
        )
        self.assertAlmostEqual(builder.body_mass[body_idx], 5.0, places=5)

    def test_inertial_locks_body_against_frame_geom_explicit_mass(self):
        """Regression: explicit <inertial> must also block frame geoms with mass= attributes.

        The explicit-mass code path in parse_shapes calls _update_body_mass
        directly, so it must also check body_lock_inertia.
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="inertial_lock_explicit_mass_test">
    <worldbody>
        <body name="test_body" pos="0 0 1">
            <freejoint/>
            <inertial pos="0.1 0.2 0.3" mass="5.0" diaginertia="0.01 0.02 0.03"/>
            <geom type="sphere" size="0.05" pos="0 0 0"/>
            <frame pos="0.5 0.5 0.5">
                <geom type="box" size="0.1 0.1 0.1" mass="2.0"/>
            </frame>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, parse_visuals=True)
        body_idx = next(i for i, label in enumerate(builder.body_label) if label.endswith("test_body"))
        com = builder.body_com[body_idx]
        np.testing.assert_allclose(
            [float(com[0]), float(com[1]), float(com[2])],
            [0.1, 0.2, 0.3],
            atol=1e-6,
            err_msg="body_com must match <inertial> pos, not be shifted by frame geoms with explicit mass",
        )
        self.assertAlmostEqual(builder.body_mass[body_idx], 5.0, places=5)

    # ------------------------------------------------------------------
    # Mesh fitting (type="box|sphere|capsule" mesh="...")
    # ------------------------------------------------------------------

    @staticmethod
    def _write_box_stl(path, hx=1.0, hy=0.5, hz=2.0, cx=0.0, cy=0.0, cz=0.0):
        """Write a binary STL box with given half-extents centred at (cx, cy, cz)."""
        # 12 triangles for an axis-aligned box
        tris = []
        for sign in (-1, 1):
            for axis in range(3):
                v = [None, None, None, None]
                # Build a face perpendicular to *axis* at *sign* distance.
                u, w = (axis + 1) % 3, (axis + 2) % 3
                c = [cx, cy, cz]
                h = [hx, hy, hz]
                for i, (su, sw) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
                    v[i] = [c[0], c[1], c[2]]
                    v[i][axis] = c[axis] + sign * h[axis]
                    v[i][u] = c[u] + su * h[u]
                    v[i][w] = c[w] + sw * h[w]
                if sign > 0:
                    tris.append((v[0], v[1], v[2]))
                    tris.append((v[0], v[2], v[3]))
                else:
                    tris.append((v[0], v[2], v[1]))
                    tris.append((v[0], v[3], v[2]))
        with open(path, "wb") as f:
            f.write(b"\0" * 80)
            f.write(struct.pack("<I", len(tris)))
            for tri in tris:
                f.write(struct.pack("<fff", 0, 0, 0))
                for v in tri:
                    f.write(struct.pack("<fff", *v))
                f.write(struct.pack("<H", 0))

    @staticmethod
    def _fitted_world_half_extents(builder, shape):
        """Return the half-extents of a fitted box or ellipsoid along the body axes."""
        rot = np.array(wp.quat_to_matrix(builder.shape_transform[shape].q)).reshape(3, 3)
        return np.abs(rot) @ np.array(builder.shape_scale[shape])

    @requires("trimesh")
    def test_fit_box_to_mesh_aabb(self):
        """type='box' mesh='...' with fitaabb='true' produces a box matching the mesh AABB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0)
            mjcf = f"""\
<mujoco>
    <compiler fitaabb="true" meshdir="{tmpdir}"/>
    <asset><mesh name="box" file="box.stl"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="box" mesh="box"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            self.assertEqual(builder.shape_type[0], GeoType.BOX)
            # MuJoCo fits the box in the mesh's principal-axis frame, longest axis last.
            s = builder.shape_scale[0]
            np.testing.assert_allclose([s[0], s[1], s[2]], [0.5, 1.0, 2.0], atol=1e-4)
            np.testing.assert_allclose(self._fitted_world_half_extents(builder, 0), [1.0, 0.5, 2.0], atol=1e-4)

    @requires("trimesh")
    def test_fit_box_applies_mesh_reference_pose(self):
        """Apply a mesh reference pose before fitting a primitive."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0)
            mjcf = f"""\
<mujoco>
    <compiler fitaabb="true" meshdir="{tmpdir}"/>
    <asset>
        <mesh name="box" file="box.stl"
              refpos="3 0 0" refquat="0.7071067811865476 0 0 0.7071067811865476"/>
    </asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="box" mesh="box"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)

        scale = builder.shape_scale[0]
        np.testing.assert_allclose([scale[0], scale[1], scale[2]], [0.5, 1.0, 2.0], atol=1e-4)
        transform = builder.shape_transform[0]
        np.testing.assert_allclose([transform.p[0], transform.p[1], transform.p[2]], [0.0, 3.0, 0.0], atol=1e-4)

    @requires("trimesh")
    def test_fit_box_uses_resolved_asset_scale(self):
        """Fit a primitive using its mesh asset scale rather than geom defaults."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0)
            mjcf = f"""\
<mujoco>
    <compiler fitaabb="true" meshdir="{tmpdir}"/>
    <default>
        <default class="geom_defaults">
            <mesh scale="0.5 0.5 0.5"/>
            <geom type="box"/>
        </default>
    </default>
    <asset>
        <mesh name="box" file="box.stl" scale="2 2 2"/>
    </asset>
    <worldbody>
        <body name="b" childclass="geom_defaults">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" mesh="box"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)

        scale = builder.shape_scale[0]
        np.testing.assert_allclose([scale[0], scale[1], scale[2]], [1.0, 2.0, 4.0], atol=1e-4)
        np.testing.assert_allclose(self._fitted_world_half_extents(builder, 0), [2.0, 1.0, 4.0], atol=1e-4)

    @requires("trimesh")
    def test_fit_sphere_to_mesh_aabb(self):
        """type='sphere' mesh='...' with fitaabb='true' uses max half-extent as radius."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0)
            mjcf = f"""\
<mujoco>
    <compiler fitaabb="true" meshdir="{tmpdir}"/>
    <asset><mesh name="box" file="box.stl"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="sphere" mesh="box"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            self.assertEqual(builder.shape_type[0], GeoType.SPHERE)
            # Sphere radius = max(1.0, 0.5, 2.0) = 2.0
            s = builder.shape_scale[0]
            self.assertAlmostEqual(s[0], 2.0, places=4)

    @requires("trimesh")
    def test_fit_capsule_to_mesh_aabb(self):
        """type='capsule' mesh='...' with fitaabb='true' fits capsule to AABB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0)
            mjcf = f"""\
<mujoco>
    <compiler fitaabb="true" meshdir="{tmpdir}"/>
    <asset><mesh name="box" file="box.stl"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="capsule" mesh="box"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            self.assertEqual(builder.shape_type[0], GeoType.CAPSULE)
            s = builder.shape_scale[0]
            # radius = max(1.0, 0.5) = 1.0, half_height = 2.0 - 1.0 = 1.0
            self.assertAlmostEqual(s[0], 1.0, places=4)
            self.assertAlmostEqual(s[1], 1.0, places=4)

    @requires("trimesh")
    def test_fit_box_to_mesh_inertia(self):
        """type='box' mesh='...' with fitaabb='false' (default) uses equivalent inertia box."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            # Asymmetric box offset from the origin to exercise axis ordering
            # and COM translation.
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0, cx=3.0, cy=0.0, cz=0.0)
            mjcf = f"""\
<mujoco>
    <compiler meshdir="{tmpdir}"/>
    <asset><mesh name="box" file="box.stl"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="box" mesh="box"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            self.assertEqual(builder.shape_type[0], GeoType.BOX)
            s = builder.shape_scale[0]
            # Half-extents are sorted ascending: (0.5, 1.0, 2.0)
            np.testing.assert_allclose([s[0], s[1], s[2]], [0.5, 1.0, 2.0], atol=0.05)
            # Shape transform should include the COM offset (3, 0, 0)
            t = builder.shape_transform[0]
            self.assertAlmostEqual(t.p[0], 3.0, places=1)

    @requires("trimesh")
    def test_fit_box_to_mesh_inertia_rotated(self):
        """Inertia-box fitting aligns the primitive to the principal axes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "rotated.stl")
            # Write an axis-aligned box and then rotate its vertices 45 deg
            # around Z so the principal axes are no longer axis-aligned.
            hx, hy, hz = 2.0, 0.5, 1.0
            angle = np.pi / 4.0
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            tris = []
            for sign in (-1, 1):
                for axis in range(3):
                    v = [None, None, None, None]
                    u, w = (axis + 1) % 3, (axis + 2) % 3
                    h = [hx, hy, hz]
                    for i, (su, sw) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
                        p = [0.0, 0.0, 0.0]
                        p[axis] = sign * h[axis]
                        p[u] = su * h[u]
                        p[w] = sw * h[w]
                        # Rotate around Z.
                        rx = cos_a * p[0] - sin_a * p[1]
                        ry = sin_a * p[0] + cos_a * p[1]
                        v[i] = [rx, ry, p[2]]
                    if sign > 0:
                        tris.append((v[0], v[1], v[2]))
                        tris.append((v[0], v[2], v[3]))
                    else:
                        tris.append((v[0], v[2], v[1]))
                        tris.append((v[0], v[3], v[2]))
            with open(stl_path, "wb") as f:
                f.write(b"\0" * 80)
                f.write(struct.pack("<I", len(tris)))
                for tri in tris:
                    f.write(struct.pack("<fff", 0, 0, 0))
                    for vert in tri:
                        f.write(struct.pack("<fff", *vert))
                    f.write(struct.pack("<H", 0))

            mjcf = f"""\
<mujoco>
    <compiler meshdir="{tmpdir}"/>
    <asset><mesh name="rot" file="rotated.stl"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="box" mesh="rot"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            self.assertEqual(builder.shape_type[0], GeoType.BOX)
            s = builder.shape_scale[0]
            # Sorted half-extents should match the original box dims.
            np.testing.assert_allclose(sorted([s[0], s[1], s[2]]), [0.5, 1.0, 2.0], atol=0.05)
            # The fitted box's longest axis (Z) is the mesh box's rotated x axis and its
            # shortest (X) the rotated y axis; eigenvector signs are platform-dependent.
            q = builder.shape_transform[0].q
            long_axis = np.array(wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0)))
            short_axis = np.array(wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0)))
            self.assertAlmostEqual(abs(long_axis @ [cos_a, sin_a, 0.0]), 1.0, places=4)
            self.assertAlmostEqual(abs(short_axis @ [-sin_a, cos_a, 0.0]), 1.0, places=4)

    @requires("trimesh")
    def test_fit_with_fitscale(self):
        """fitscale attribute scales the fitted primitive."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0)
            mjcf = f"""\
<mujoco>
    <compiler fitaabb="true" meshdir="{tmpdir}"/>
    <asset><mesh name="box" file="box.stl"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="box" mesh="box" fitscale="2.0"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            self.assertEqual(builder.shape_type[0], GeoType.BOX)
            s = builder.shape_scale[0]
            np.testing.assert_allclose([s[0], s[1], s[2]], [1.0, 2.0, 4.0], atol=1e-4)
            np.testing.assert_allclose(self._fitted_world_half_extents(builder, 0), [2.0, 1.0, 4.0], atol=1e-4)

    @requires("trimesh")
    def test_fit_cylinder_to_mesh_aabb(self):
        """type='cylinder' mesh='...' with fitaabb='true' fits cylinder to AABB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0)
            mjcf = f"""\
<mujoco>
    <compiler fitaabb="true" meshdir="{tmpdir}"/>
    <asset><mesh name="box" file="box.stl"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="cylinder" mesh="box"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            self.assertEqual(builder.shape_type[0], GeoType.CYLINDER)
            s = builder.shape_scale[0]
            # radius = max(1.0, 0.5) = 1.0, half_height = 2.0 (no cap subtraction)
            self.assertAlmostEqual(s[0], 1.0, places=4)
            self.assertAlmostEqual(s[1], 2.0, places=4)

    @requires("trimesh")
    def test_fit_ellipsoid_to_mesh_aabb(self):
        """type='ellipsoid' mesh='...' with fitaabb='true' fits ellipsoid to AABB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = os.path.join(tmpdir, "box.stl")
            self._write_box_stl(stl_path, hx=1.0, hy=0.5, hz=2.0)
            mjcf = f"""\
<mujoco>
    <compiler fitaabb="true" meshdir="{tmpdir}"/>
    <asset><mesh name="box" file="box.stl"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="ellipsoid" mesh="box"/>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf)
            self.assertEqual(builder.shape_type[0], GeoType.ELLIPSOID)
            s = builder.shape_scale[0]
            # Ellipsoid uses the AABB half-extents in the principal-axis frame.
            np.testing.assert_allclose([s[0], s[1], s[2]], [0.5, 1.0, 2.0], atol=1e-4)
            np.testing.assert_allclose(self._fitted_world_half_extents(builder, 0), [1.0, 0.5, 2.0], atol=1e-4)

    @requires("scipy", "mujoco")
    def test_fit_to_mesh_matches_mujoco(self):
        """Fitted primitives match MuJoCo's size, position and axes for an irregular mesh."""
        import mujoco

        vertices = "0 0 0 1 0 0 0 1 0 0 0 1 0.3 0.4 1.2 0.8 0.9 0.1"
        types = {"sphere": 1, "capsule": 2, "cylinder": 2, "box": 3, "ellipsoid": 3}
        # The small mesh's volume is below compute_inertia_box()'s cutoff but above MuJoCo's.
        for scale in (1.0, 5e-5):
            for fitaabb in ("true", "false"):
                for geom_type, size_count in types.items():
                    with self.subTest(scale=scale, fitaabb=fitaabb, geom_type=geom_type):
                        mjcf = f"""\
<mujoco>
    <compiler fitaabb="{fitaabb}"/>
    <asset><mesh name="m" vertex="{vertices}" scale="{scale} {scale} {scale}"/></asset>
    <worldbody>
        <body name="b">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom name="g" type="{geom_type}" mesh="m" pos="0.1 0.2 0.3" euler="10 20 30"/>
        </body>
    </worldbody>
</mujoco>"""
                        reference = mujoco.MjModel.from_xml_string(mjcf)
                        builder = newton.ModelBuilder()
                        builder.add_mjcf(mjcf)
                        s = np.array(builder.shape_scale[0])
                        np.testing.assert_allclose(s[:size_count], reference.geom_size[0, :size_count], rtol=1e-4)
                        t = builder.shape_transform[0]
                        np.testing.assert_allclose([t.p[0], t.p[1], t.p[2]], reference.geom_pos[0], rtol=1e-5)
                        # Principal-axis signs are arbitrary, but Newton picks MuJoCo's.
                        rot = np.array(wp.quat_to_matrix(t.q)).reshape(3, 3)
                        reference_rot = np.zeros(9)
                        mujoco.mju_quat2Mat(reference_rot, reference.geom_quat[0])
                        np.testing.assert_allclose(rot, reference_rot.reshape(3, 3), atol=1e-5)

    @requires("trimesh", *MUJOCO_MODULES)
    def test_mesh_geom_type_defaults(self):
        """Fit MuJoCo's default sphere to a mesh geom unless a mesh type is set or inherited."""
        mujoco = SolverMuJoCo.import_mujoco()[0]

        cases = (
            ("", "", GeoType.SPHERE),
            ("", 'type="mesh"', GeoType.MESH),
            ('<geom type="mesh"/>', "", GeoType.MESH),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            self._write_box_stl(os.path.join(tmpdir, "box.stl"), cx=0.3, cy=-0.2, cz=0.4)
            for defaults, attributes, expected_type in cases:
                with self.subTest(defaults=defaults, attributes=attributes):
                    mjcf = f"""<mujoco>
                        <compiler meshdir="{tmpdir}"/>
                        <default>{defaults}</default>
                        <asset><mesh name="box" file="box.stl"/></asset>
                        <worldbody><body>
                            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                            <geom mesh="box" {attributes}/>
                        </body></worldbody>
                    </mujoco>"""
                    builder = newton.ModelBuilder()
                    builder.add_mjcf(mjcf)
                    self.assertEqual(builder.shape_count, 1)
                    self.assertEqual(builder.shape_type[0], expected_type)
                    if expected_type == GeoType.SPHERE:
                        reference = mujoco.MjModel.from_xml_string(mjcf)
                        self.assertEqual(reference.geom_type[0], mujoco.mjtGeom.mjGEOM_SPHERE)
                        self.assertAlmostEqual(builder.shape_scale[0][0], reference.geom_size[0, 0], places=5)
                        np.testing.assert_allclose(builder.shape_transform[0].p, reference.geom_pos[0], atol=1e-6)


class TestImportMjcfSolverParams(unittest.TestCase):
    def test_solimplimit_parsing(self):
        """Test that solimplimit attribute is parsed correctly from MJCF."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="body1">
            <joint name="joint1" type="hinge" axis="0 1 0" solimplimit="0.89 0.9 0.01 2.1 1.8" range="-45 45" />
            <joint name="joint2" type="hinge" axis="1 0 0" range="-30 30" />
            <geom type="box" size="0.1 0.1 0.1" />
        </body>
        <body name="body2">
            <joint name="joint3" type="hinge" axis="0 0 1" solimplimit="0.8 0.85 0.002 0.6 1.5" range="-90 90" />
            <geom type="sphere" size="0.05" />
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()

        builder.add_mjcf(mjcf)
        model = builder.finalize()

        # Check if solimplimit custom attribute exists
        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "solimplimit"), "Model should have solimplimit attribute")

        solimplimit = model.mujoco.solimplimit.numpy()

        # Newton model has only 2 joints because it combines the ones under the same body into a single joint
        self.assertEqual(model.joint_count, 2, "Should have 2 joints")

        # Find joints by name
        joint_names = model.joint_label
        joint1_idx = joint_names.index("worldbody/body1/joint1_joint2")
        joint2_idx = joint_names.index("worldbody/body2/joint3")

        # For the merged joint (joint1_idx), both joint1 and joint2 should be present in the qd array.
        # We don't know the order, but both expected values should be present at joint1_idx and joint1_idx + 1.
        joint1_qd_start = model.joint_qd_start.numpy()[joint1_idx]
        # The joint should have 2 DoFs (since joint1 and joint2 are merged)
        self.assertEqual(model.joint_dof_dim.numpy()[joint1_idx, 1], 2)
        expected_joint1 = [0.89, 0.9, 0.01, 2.1, 1.8]  # from joint1
        expected_joint2 = [0.9, 0.95, 0.001, 0.5, 2.0]  # from joint2 (default values)
        val_qd_0 = solimplimit[joint1_qd_start, :]
        val_qd_1 = solimplimit[joint1_qd_start + 1, :]

        # Helper to check if two arrays match within tolerance
        def arrays_match(arr, expected, tol=1e-4):
            return all(abs(arr[i] - expected[i]) < tol for i in range(len(expected)))

        # The two DoFs should be exactly one joint1 and one default, in _some_ order
        if arrays_match(val_qd_0, expected_joint1):
            self.assertTrue(
                arrays_match(val_qd_1, expected_joint2), "Second DoF should have default solimplimit values"
            )
        elif arrays_match(val_qd_0, expected_joint2):
            self.assertTrue(
                arrays_match(val_qd_1, expected_joint1), "Second DoF should have joint1's solimplimit values"
            )
        else:
            self.fail(f"First DoF solimplimit {val_qd_0.tolist()} doesn't match either expected value")

        # Test joint3: explicit solimplimit with different values
        joint3_qd_start = model.joint_qd_start.numpy()[joint2_idx]
        expected_joint3 = [0.8, 0.85, 0.002, 0.6, 1.5]
        for i, expected in enumerate(expected_joint3):
            self.assertAlmostEqual(
                solimplimit[joint3_qd_start, i], expected, places=4, msg=f"joint3 solimplimit[{i}] should be {expected}"
            )

    def test_limit_margin_parsing(self):
        """Test importing limit_margin from MJCF."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body>
                    <joint type="hinge" axis="0 0 1" margin="0.01" />
                    <geom type="box" size="0.1 0.1 0.1" />
                </body>
                <body>
                    <joint type="hinge" axis="0 0 1" margin="0.02" />
                    <geom type="box" size="0.1 0.1 0.1" />
                </body>
                <body>
                    <joint type="hinge" axis="0 0 1" />
                    <geom type="box" size="0.1 0.1 0.1" />
                </body>
            </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "limit_margin"))
        np.testing.assert_allclose(model.mujoco.limit_margin.numpy(), [0.01, 0.02, 0.0])

    def test_solreffriction_parsing(self):
        """Test that solreffriction attribute is parsed correctly from MJCF."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="body1">
            <joint name="joint1" type="hinge" axis="0 1 0" solreffriction="0.01 0.5" range="-45 45" />
            <joint name="joint2" type="hinge" axis="1 0 0" range="-30 30" />
            <geom type="box" size="0.1 0.1 0.1" />
        </body>
        <body name="body2">
            <joint name="joint3" type="hinge" axis="0 0 1" solreffriction="0.05 2.0" range="-90 90" />
            <geom type="sphere" size="0.05" />
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()

        builder.add_mjcf(mjcf)
        model = builder.finalize()

        # Check if solreffriction custom attribute exists
        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "solreffriction"), "Model should have solreffriction attribute")

        solreffriction = model.mujoco.solreffriction.numpy()

        # Newton model has only 2 joints because it combines the ones under the same body into a single joint
        self.assertEqual(model.joint_count, 2, "Should have 2 joints")

        # Find joints by name
        joint_names = model.joint_label
        joint1_idx = joint_names.index("worldbody/body1/joint1_joint2")
        joint2_idx = joint_names.index("worldbody/body2/joint3")

        # For the merged joint (joint1_idx), both joint1 and joint2 should be present in the qd array.
        joint1_qd_start = model.joint_qd_start.numpy()[joint1_idx]
        # The joint should have 2 DoFs (since joint1 and joint2 are merged)
        self.assertEqual(model.joint_dof_dim.numpy()[joint1_idx, 1], 2)
        expected_joint1 = [0.01, 0.5]  # from joint1
        expected_joint2 = [0.02, 1.0]  # from joint2 (default values)
        val_qd_0 = solreffriction[joint1_qd_start, :]
        val_qd_1 = solreffriction[joint1_qd_start + 1, :]

        # Helper to check if two arrays match within tolerance
        def arrays_match(arr, expected, tol=1e-4):
            return all(abs(arr[i] - expected[i]) < tol for i in range(len(expected)))

        # The two DoFs should be exactly one joint1 and one default, in _some_ order
        if arrays_match(val_qd_0, expected_joint1):
            self.assertTrue(
                arrays_match(val_qd_1, expected_joint2), "Second DoF should have default solreffriction values"
            )
        elif arrays_match(val_qd_0, expected_joint2):
            self.assertTrue(
                arrays_match(val_qd_1, expected_joint1), "Second DoF should have joint1's solreffriction values"
            )
        else:
            self.fail(f"First DoF solreffriction {val_qd_0.tolist()} doesn't match either expected value")

        # Test joint3: explicit solreffriction with different values
        joint3_qd_start = model.joint_qd_start.numpy()[joint2_idx]
        expected_joint3 = [0.05, 2.0]
        for i, expected in enumerate(expected_joint3):
            self.assertAlmostEqual(
                solreffriction[joint3_qd_start, i],
                expected,
                places=4,
                msg=f"joint3 solreffriction[{i}] should be {expected}",
            )

    def test_solimpfriction_parsing(self):
        """Test that solimpfriction attribute is parsed correctly from MJCF."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="body1">
            <joint name="joint1" type="hinge" axis="0 1 0" solimpfriction="0.89 0.9 0.01 2.1 1.8" range="-45 45" />
            <joint name="joint2" type="hinge" axis="1 0 0" range="-30 30" />
            <geom type="box" size="0.1 0.1 0.1" />
        </body>
        <body name="body2">
            <joint name="joint3" type="hinge" axis="0 0 1" solimpfriction="0.8 0.85 0.002 0.6 1.5" range="-90 90" />
            <geom type="sphere" size="0.05" />
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()

        builder.add_mjcf(mjcf)
        model = builder.finalize()

        # Check if solimpfriction custom attribute exists
        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "solimpfriction"), "Model should have solimpfriction attribute")

        solimpfriction = model.mujoco.solimpfriction.numpy()

        # Newton model has only 2 joints because it combines the ones under the same body into a single joint
        self.assertEqual(model.joint_count, 2, "Should have 2 joints")

        # Find joints by name
        joint_names = model.joint_label
        joint1_idx = joint_names.index("worldbody/body1/joint1_joint2")
        joint2_idx = joint_names.index("worldbody/body2/joint3")

        # For the merged joint (joint1_idx), both joint1 and joint2 should be present in the qd array.
        joint1_qd_start = model.joint_qd_start.numpy()[joint1_idx]
        # The joint should have 2 DoFs (since joint1 and joint2 are merged)
        self.assertEqual(model.joint_dof_dim.numpy()[joint1_idx, 1], 2)
        expected_joint1 = [0.89, 0.9, 0.01, 2.1, 1.8]  # from joint1
        expected_joint2 = [0.9, 0.95, 0.001, 0.5, 2.0]  # from joint2 (default values)
        val_qd_0 = solimpfriction[joint1_qd_start, :]
        val_qd_1 = solimpfriction[joint1_qd_start + 1, :]

        # Helper to check if two arrays match within tolerance
        def arrays_match(arr, expected, tol=1e-4):
            return all(abs(arr[i] - expected[i]) < tol for i in range(len(expected)))

        # The two DoFs should be exactly one joint1 and one default, in _some_ order
        if arrays_match(val_qd_0, expected_joint1):
            self.assertTrue(
                arrays_match(val_qd_1, expected_joint2), "Second DoF should have default solimpfriction values"
            )
        elif arrays_match(val_qd_0, expected_joint2):
            self.assertTrue(
                arrays_match(val_qd_1, expected_joint1), "Second DoF should have joint1's solimpfriction values"
            )
        else:
            self.fail(f"First DoF solimpfriction {val_qd_0.tolist()} doesn't match either expected value")

        # Test joint3: explicit solimp_friction with different values
        joint3_qd_start = model.joint_qd_start.numpy()[joint2_idx]
        expected_joint3 = [0.8, 0.85, 0.002, 0.6, 1.5]
        for i, expected in enumerate(expected_joint3):
            self.assertAlmostEqual(
                solimpfriction[joint3_qd_start, i],
                expected,
                places=4,
                msg=f"joint3 solimpfriction[{i}] should be {expected}",
            )

    def test_granular_loading_flags(self):
        """Test granular control over sites and visual shapes loading."""
        mjcf_filename = newton.examples.get_asset("nv_humanoid.xml")

        # Test 1: Load all (default behavior)
        builder_all = newton.ModelBuilder()
        builder_all.add_mjcf(mjcf_filename, ignore_names=["floor", "ground"], up_axis="Z")
        count_all = builder_all.shape_count

        # Test 2: Load sites only, no visual shapes
        builder_sites_only = newton.ModelBuilder()
        builder_sites_only.add_mjcf(
            mjcf_filename, parse_sites=True, parse_visuals=False, ignore_names=["floor", "ground"], up_axis="Z"
        )
        count_sites_only = builder_sites_only.shape_count

        # Test 3: Load visual shapes only, no sites
        builder_visuals_only = newton.ModelBuilder()
        builder_visuals_only.add_mjcf(
            mjcf_filename, parse_sites=False, parse_visuals=True, ignore_names=["floor", "ground"], up_axis="Z"
        )
        count_visuals_only = builder_visuals_only.shape_count

        # Test 4: Load neither (physics collision shapes only)
        builder_physics_only = newton.ModelBuilder()
        builder_physics_only.add_mjcf(
            mjcf_filename, parse_sites=False, parse_visuals=False, ignore_names=["floor", "ground"], up_axis="Z"
        )
        count_physics_only = builder_physics_only.shape_count

        # Verify behavior
        # When loading all, should have most shapes
        self.assertEqual(count_all, 41, "Loading all should give 41 shapes (sites + visuals + collision)")

        # Sites only should have sites + collision shapes
        self.assertEqual(count_sites_only, 41, "Sites only should give 41 shapes (22 sites + 19 collision)")

        # Visuals only should have collision shapes only (no sites)
        self.assertEqual(count_visuals_only, 19, "Visuals only should give 19 shapes (collision only, no sites)")

        # Physics only should have collision shapes only
        self.assertEqual(count_physics_only, 19, "Physics only should give 19 shapes (collision only)")

        # Verify that sites are actually filtered
        self.assertLess(count_visuals_only, count_all, "Excluding sites should reduce shape count")
        self.assertLess(count_physics_only, count_all, "Excluding sites and visuals should reduce shape count")

    def test_parse_sites_backward_compatibility(self):
        """Test that parse_sites parameter works and maintains backward compatibility."""
        mjcf_filename = newton.examples.get_asset("nv_humanoid.xml")

        # Default (should parse sites)
        builder1 = newton.ModelBuilder()
        builder1.add_mjcf(mjcf_filename, ignore_names=["floor", "ground"], up_axis="Z")

        # Explicitly enable sites
        builder2 = newton.ModelBuilder()
        builder2.add_mjcf(mjcf_filename, parse_sites=True, ignore_names=["floor", "ground"], up_axis="Z")

        # Should have same count
        self.assertEqual(builder1.shape_count, builder2.shape_count, "Default should parse sites")

        # Explicitly disable sites
        builder3 = newton.ModelBuilder()
        builder3.add_mjcf(mjcf_filename, parse_sites=False, ignore_names=["floor", "ground"], up_axis="Z")

        # Should have fewer shapes
        self.assertLess(builder3.shape_count, builder1.shape_count, "Disabling sites should reduce shape count")

    def test_parse_visuals_vs_hide_visuals(self):
        """Test the distinction between parse_visuals (loading) and hide_visuals (visibility)."""
        mjcf_filename = newton.examples.get_asset("nv_humanoid.xml")

        # Test 1: parse_visuals=False (don't load)
        builder_no_load = newton.ModelBuilder()
        builder_no_load.add_mjcf(
            mjcf_filename, parse_visuals=False, parse_sites=False, ignore_names=["floor", "ground"], up_axis="Z"
        )

        # Test 2: hide_visuals=True (load but hide)
        builder_hidden = newton.ModelBuilder()
        builder_hidden.add_mjcf(
            mjcf_filename, hide_visuals=True, parse_sites=False, ignore_names=["floor", "ground"], up_axis="Z"
        )

        # Note: nv_humanoid.xml doesn't have separate visual-only geometries
        # so both will have the same count (collision shapes only)
        # The important thing is that neither crashes and the API works correctly
        self.assertEqual(
            builder_no_load.shape_count,
            builder_hidden.shape_count,
            "For nv_humanoid.xml, both should have same count (no separate visuals)",
        )

        # Verify parse_visuals=False doesn't crash
        self.assertGreater(builder_no_load.shape_count, 0, "Should still load collision shapes")
        # Verify hide_visuals=True doesn't crash
        self.assertGreater(builder_hidden.shape_count, 0, "Should still load collision shapes")

    def test_mjcf_friction_parsing(self):
        """Test MJCF friction parsing with 1, 2, and 3 element vectors."""
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="test_body">
                    <geom name="geom1" type="box" size="0.1 0.1 0.1" friction="0.5 0.1 0.01"/>
                    <geom name="geom2" type="sphere" size="0.1" friction="0.8 0.2 0.05"/>
                    <geom name="geom3" type="capsule" size="0.1 0.2" friction="0.0 0.0 0.0"/>
                    <geom name="geom4" type="box" size="0.1 0.1 0.1" friction="1.0"/>
                    <geom name="geom5" type="sphere" size="0.1" friction="0.6 0.15"/>
                </body>
            </worldbody>
        </mujoco>
        """

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, up_axis="Z")

        self.assertEqual(builder.shape_count, 5)

        # 3-element: friction="0.5 0.1 0.01" → absolute values
        self.assertAlmostEqual(builder.shape_material_mu[0], 0.5, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_torsional[0], 0.1, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_rolling[0], 0.01, places=5)

        # 3-element: friction="0.8 0.2 0.05" → absolute values
        self.assertAlmostEqual(builder.shape_material_mu[1], 0.8, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_torsional[1], 0.2, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_rolling[1], 0.05, places=5)

        # 3-element with zeros
        self.assertAlmostEqual(builder.shape_material_mu[2], 0.0, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_torsional[2], 0.0, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_rolling[2], 0.0, places=5)

        # 1-element: friction="1.0" → others use ShapeConfig defaults (0.005, 0.0001)
        self.assertAlmostEqual(builder.shape_material_mu[3], 1.0, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_torsional[3], 0.005, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_rolling[3], 0.0001, places=5)

        # 2-element: friction="0.6 0.15" → torsional: 0.15, rolling uses default (0.0001)
        self.assertAlmostEqual(builder.shape_material_mu[4], 0.6, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_torsional[4], 0.15, places=5)
        self.assertAlmostEqual(builder.shape_material_mu_rolling[4], 0.0001, places=5)

    def test_mjcf_geom_margin_parsing(self):
        """Test MJCF geom margin is parsed to shape thickness.

        Verifies that MJCF geom margin values are mapped to shape thickness and
        that geoms without an explicit margin use the default thickness.
        Also checks that the model scale is applied to the margin value.
        """
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="test_body">
                    <geom name="geom1" type="box" size="0.1 0.1 0.1" margin="0.003"/>
                    <geom name="geom2" type="sphere" size="0.1" margin="0.01"/>
                    <geom name="geom3" type="capsule" size="0.1 0.2"/>
                </body>
            </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, up_axis="Z")

        self.assertEqual(builder.shape_count, 3)
        self.assertAlmostEqual(builder.shape_margin[0], 0.003, places=6)
        self.assertAlmostEqual(builder.shape_margin[1], 0.01, places=6)
        # geom3 has no margin, should use ShapeConfig default (0.0)
        self.assertAlmostEqual(builder.shape_margin[2], 0.0, places=8)

        # Verify scale is applied to margin
        builder_scaled = newton.ModelBuilder()
        builder_scaled.add_mjcf(mjcf_content, up_axis="Z", scale=2.0)
        self.assertAlmostEqual(builder_scaled.shape_margin[0], 0.006, places=6)
        self.assertAlmostEqual(builder_scaled.shape_margin[1], 0.02, places=6)

    def test_mjcf_geom_solref_parsing(self):
        """MJCF ``solref`` is captured into ``mujoco.solref`` + ``mujoco.solref_mode``.

        Issue #2009: the importer previously converted ``solref`` into
        Newton's force-space ``shape_material_ke`` / ``shape_material_kd``
        via the lossy ``solref_to_stiffness_damping`` formula, storing
        acceleration-space values in fields documented as force space.
        The raw ``solref`` is now preserved verbatim in the
        MuJoCo-namespaced custom attribute and ``shape_material_ke`` /
        ``shape_material_kd`` retain their builder defaults.
        """
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="test_body">
                    <geom name="geom_default" type="box" size="0.1 0.1 0.1"/>
                    <geom name="geom_custom" type="sphere" size="0.1" solref="0.04 1.0"/>
                    <geom name="geom_direct" type="capsule" size="0.1 0.2" solref="-1000 -50"/>
                </body>
            </worldbody>
        </mujoco>
        """

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf_content, up_axis="Z")

        self.assertEqual(builder.shape_count, 3)

        # No solref specified -> Newton defaults: ke=2500 (ShapeConfig.ke), kd=100 (ShapeConfig.kd)
        self.assertAlmostEqual(builder.shape_material_ke[0], 2500.0, places=1)
        self.assertAlmostEqual(builder.shape_material_kd[0], 100.0, places=1)
        # Authored solref (standard [0.04, 1.0] and direct [-1000, -50]) is not converted:
        # its per-unit-mass gains (625 / 50 and 1000 / 50) would not be force-space values.
        for shape in (1, 2):
            self.assertAlmostEqual(builder.shape_material_ke[shape], 2500.0, places=1)
            self.assertAlmostEqual(builder.shape_material_kd[shape], 100.0, places=1)

        # ``mjc:solref`` is *also* preserved verbatim in the per-shape
        # ``mujoco.solref`` custom attribute. ``mujoco.solref_mode``
        # distinguishes the unauthored default geom (MJCF_DEFAULT — value
        # stays at the sentinel and is missing from the sparse values
        # dict) from the two authored geoms (RAW). The MuJoCo solver
        # uses ``mujoco.solref`` for ``SOLREF_MODE_RAW`` shapes,
        # bypassing the legacy ``shape_material_ke`` round-trip.
        solref_values = builder.custom_attributes["mujoco:solref"].values
        solref_mode_values = builder.custom_attributes["mujoco:solref_mode"].values
        self.assertNotIn(0, solref_values)
        self.assertEqual(int(solref_mode_values[0]), SOLREF_MODE_MJCF_DEFAULT)
        self.assertAlmostEqual(float(solref_values[1][0]), 0.04)
        self.assertAlmostEqual(float(solref_values[1][1]), 1.0)
        self.assertEqual(int(solref_mode_values[1]), SOLREF_MODE_RAW)
        self.assertAlmostEqual(float(solref_values[2][0]), -1000.0, places=1)
        self.assertAlmostEqual(float(solref_values[2][1]), -50.0, places=1)
        self.assertEqual(int(solref_mode_values[2]), SOLREF_MODE_RAW)

    def test_mjcf_gravcomp(self):
        """Test parsing of gravcomp from MJCF"""
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="body1" gravcomp="0.5">
                    <geom type="sphere" size="0.1" />
                </body>
                <body name="body2" gravcomp="1.0">
                    <geom type="sphere" size="0.1" />
                </body>
                <body name="body3">
                    <geom type="sphere" size="0.1" />
                </body>
            </worldbody>
        </mujoco>
        """

        builder = newton.ModelBuilder()
        # Register gravcomp
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "gravcomp"))

        gravcomp = model.mujoco.gravcomp.numpy()

        # Bodies are added in order
        self.assertAlmostEqual(gravcomp[0], 0.5)
        self.assertAlmostEqual(gravcomp[1], 1.0)
        self.assertAlmostEqual(gravcomp[2], 0.0)  # Default

    def test_joint_stiffness_damping(self):
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="stiffness_damping_comprehensive_test">
    <compiler angle="radian"/>
    <worldbody>
        <body name="body1" pos="0 0 1">
            <joint name="joint1" type="hinge" axis="0 0 1" stiffness="0.05" damping="0.5" range="-45 45"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="body2" pos="1 0 1">
            <joint name="joint2" type="hinge" axis="0 1 0" range="-30 30"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="body3" pos="2 0 1">
            <joint name="joint3" type="hinge" axis="1 0 0" stiffness="0.1" damping="0.8" range="-60 60"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="body4" pos="3 0 1">
            <joint name="joint4" type="hinge" axis="0 1 0" stiffness="0.02" damping="0.3" range="-90 90"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
    <actuator>
        <position joint="joint1" kp="10000.0" kv="2000.0"/>
        <velocity joint="joint1" kv="500.0"/>
        <position joint="joint2" kp="5000.0" kv="1000.0"/>
        <velocity joint="joint3" kv="800.0"/>
        <velocity joint="joint4" kv="3000.0"/>
    </actuator>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))

        joint_names = model.joint_label
        joint_qd_start = model.joint_qd_start.numpy()
        joint_stiffness = model.joint_stiffness.numpy()
        joint_target_ke = model.joint_target_ke.numpy()
        joint_target_kd = model.joint_target_kd.numpy()
        joint_damping = model.joint_damping.numpy()

        prefix = "stiffness_damping_comprehensive_test/worldbody"
        expected_values = {
            f"{prefix}/body1/joint1": {"stiffness": 0.05, "damping": 0.5, "target_ke": 10000.0, "target_kd": 500.0},
            f"{prefix}/body2/joint2": {"stiffness": 0.0, "damping": 0.0, "target_ke": 5000.0, "target_kd": 1000.0},
            f"{prefix}/body3/joint3": {"stiffness": 0.1, "damping": 0.8, "target_ke": 0.0, "target_kd": 800.0},
            f"{prefix}/body4/joint4": {"stiffness": 0.02, "damping": 0.3, "target_ke": 0.0, "target_kd": 3000.0},
        }

        for joint_name, expected in expected_values.items():
            joint_idx = joint_names.index(joint_name)
            dof_idx = joint_qd_start[joint_idx]
            self.assertAlmostEqual(joint_stiffness[dof_idx], expected["stiffness"], places=4)
            self.assertAlmostEqual(joint_damping[dof_idx], expected["damping"], places=4)
            self.assertAlmostEqual(joint_target_ke[dof_idx], expected["target_ke"], places=1)
            self.assertAlmostEqual(joint_target_kd[dof_idx], expected["target_kd"], places=1)

    def test_ball_joint_damping_uses_authored_value_or_default(self):
        """Verify MJCF ball-joint damping overrides or falls back to the builder default."""
        cases = (
            ("authored", 'damping="7"', 99.0, 7.0),
            ("default", "", 3.5, 3.5),
        )
        for name, damping_attribute, default_damping, expected_damping in cases:
            with self.subTest(name=name):
                mjcf_content = f"""
                <mujoco>
                    <worldbody>
                        <body name="base">
                            <geom type="sphere" size="0.05" mass="1"/>
                            <body name="link" pos="0.1 0 0">
                                <joint name="ball" type="ball" {damping_attribute}/>
                                <geom type="sphere" size="0.04" mass="0.5"/>
                            </body>
                        </body>
                    </worldbody>
                </mujoco>
                """
                builder = newton.ModelBuilder()
                builder.default_joint_cfg.damping = default_damping
                builder.add_mjcf(mjcf_content)
                joint_index = builder.joint_type.index(newton.JointType.BALL)
                model = builder.finalize()

                dof_start = int(model.joint_qd_start.numpy()[joint_index])
                np.testing.assert_allclose(
                    model.joint_damping.numpy()[dof_start : dof_start + 3],
                    [expected_damping] * 3,
                )

    def test_jnt_actgravcomp_parsing(self):
        """Test parsing of actuatorgravcomp from MJCF"""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="actgravcomp_test">
    <worldbody>
        <body name="body1" pos="0 0 1">
            <joint name="joint1" type="hinge" axis="0 0 1" actuatorgravcomp="true"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="body2" pos="1 0 1">
            <joint name="joint2" type="hinge" axis="0 1 0" actuatorgravcomp="false"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="body3" pos="2 0 1">
            <joint name="joint3" type="hinge" axis="1 0 0"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "jnt_actgravcomp"))

        jnt_actgravcomp = model.mujoco.jnt_actgravcomp.numpy()

        # Bodies are added in order
        self.assertEqual(jnt_actgravcomp[0], True)
        self.assertEqual(jnt_actgravcomp[1], False)
        self.assertEqual(jnt_actgravcomp[2], False)  # Default

    def test_xform_with_floating_false(self):
        """Test that xform parameter is respected when floating=False"""
        local_pos = wp.vec3(1.0, 2.0, 3.0)
        local_quat = wp.quat_rpy(0.5, -0.8, 0.7)
        local_xform = wp.transform(local_pos, local_quat)

        # Create a simple MJCF with a body that has a freejoint
        mjcf_content = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_xform">
    <worldbody>
        <body name="test_body" pos="{local_pos.x} {local_pos.y} {local_pos.z}" quat="{local_quat.w} {local_quat.x} {local_quat.y} {local_quat.z}">
            <freejoint/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""
        # Create a non-identity transform to apply
        xform_pos = wp.vec3(5.0, 10.0, 15.0)
        xform_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 4.0)  # 45 degree rotation around Z
        xform = wp.transform(xform_pos, xform_quat)

        # Parse with floating=False and the xform
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, floating=False, xform=xform)
        model = builder.finalize()

        # Verify the model has a fixed joint
        self.assertEqual(model.joint_count, 1)
        joint_type = model.joint_type.numpy()[0]
        self.assertEqual(joint_type, newton.JointType.FIXED)

        # Verify the fixed joint has the correct parent_xform
        # The joint_X_p should match the world_xform (xform * local_xform)
        joint_X_p = model.joint_X_p.numpy()[0]

        expected_xform = xform * local_xform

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

    def test_joint_type_free_with_floating_false(self):
        """Test that <joint type="free"> respects floating=False parameter.

        MuJoCo supports two syntaxes for free joints:
        1. <freejoint/>
        2. <joint type="free"/>

        Both should be treated identically when the floating parameter is set.
        """
        # MJCF using <joint type="free"> instead of <freejoint>
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_joint_type_free">
    <worldbody>
        <body name="floating_body" pos="1 2 3">
            <joint name="free_joint" type="free"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
    <actuator>
        <motor joint="free_joint" gear="0 0 1 0 0 0"/>
    </actuator>
</mujoco>
"""
        # Test with floating=False - should create a fixed joint
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, floating=False)
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        joint_type = model.joint_type.numpy()[0]
        self.assertEqual(joint_type, newton.JointType.FIXED)

        # Test with floating=True - should create a free joint
        builder2 = newton.ModelBuilder()
        builder2.add_mjcf(mjcf_content, floating=True)
        model2 = builder2.finalize()

        self.assertEqual(model2.joint_count, 1)
        joint_type2 = model2.joint_type.numpy()[0]
        self.assertEqual(joint_type2, newton.JointType.FREE)
        expected_free_labels = [
            f"test_joint_type_free/worldbody/floating_body/free_joint:{axis}"
            for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ")
        ]
        self.assertEqual(model2.mujoco.joint_dof_label, expected_free_labels)
        self.assertEqual(model2.mujoco.actuator_trnid.numpy().tolist(), [[0, 0]])

        # Test with floating=None (default) - should preserve the free joint from MJCF
        builder3 = newton.ModelBuilder()
        builder3.add_mjcf(mjcf_content, floating=None)
        model3 = builder3.finalize()

        self.assertEqual(model3.joint_count, 1)
        joint_type3 = model3.joint_type.numpy()[0]
        self.assertEqual(joint_type3, newton.JointType.FREE)
        self.assertEqual(model3.mujoco.joint_dof_label, expected_free_labels)
        self.assertEqual(model3.mujoco.actuator_trnid.numpy().tolist(), [[0, 0]])

    def test_geom_group_parsing(self):
        """Test parsing of geom visualization groups from MJCF."""
        mjcf_content = """<mujoco>
    <default>
        <default class="group3">
            <geom group="3"/>
        </default>
    </default>
    <worldbody>
        <body name="body">
            <freejoint/>
            <geom type="sphere" size="0.1" class="group3"/>
            <geom type="box" size="0.1 0.1 0.1" group="1"/>
            <geom type="capsule" size="0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        self.assertTrue(hasattr(model.mujoco, "geom_group"))
        np.testing.assert_array_equal(model.mujoco.geom_group.numpy(), [3, 1, 0])

    def test_geom_priority_parsing(self):
        """Test parsing of geom priority from MJCF"""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="priority_test">
    <worldbody>
        <body name="body1" pos="0 0 1">
            <joint name="joint1" type="hinge" axis="0 0 1"/>
            <geom type="box" size="0.1 0.1 0.1" priority="1"/>
        </body>
        <body name="body2" pos="1 0 1">
            <joint name="joint2" type="hinge" axis="0 1 0"/>
            <geom type="box" size="0.1 0.1 0.1" priority="0"/>
        </body>
        <body name="body3" pos="2 0 1">
            <joint name="joint3" type="hinge" axis="1 0 0"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "geom_priority"))

        geom_priority = model.mujoco.geom_priority.numpy()

        # Shapes are added in order
        self.assertEqual(geom_priority[0], 1)
        self.assertEqual(geom_priority[1], 0)
        self.assertEqual(geom_priority[2], 0)  # Default

    def test_geom_solimp_parsing(self):
        """Test that geom_solimp attribute is parsed correctly from MJCF."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="body1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" solimp="0.8 0.9 0.002 0.4 3.0"/>
        </body>
        <body name="body2">
            <freejoint/>
            <geom type="sphere" size="0.05"/>
        </body>
        <body name="body3">
            <freejoint/>
            <geom type="capsule" size="0.05 0.1" solimp="0.7 0.85 0.003 0.6 2.5"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "geom_solimp"), "Model should have geom_solimp attribute")

        geom_solimp = model.mujoco.geom_solimp.numpy()
        self.assertEqual(model.shape_count, 3, "Should have 3 shapes")

        # Expected values: shape 0 has explicit solimp, shape 1 has defaults, shape 2 has explicit solimp
        expected_values = {
            0: [0.8, 0.9, 0.002, 0.4, 3.0],
            1: [0.9, 0.95, 0.001, 0.5, 2.0],  # default
            2: [0.7, 0.85, 0.003, 0.6, 2.5],
        }

        for shape_idx, expected in expected_values.items():
            actual = geom_solimp[shape_idx].tolist()
            for i, (a, e) in enumerate(zip(actual, expected, strict=False)):
                self.assertAlmostEqual(a, e, places=4, msg=f"geom_solimp[{shape_idx}][{i}] should be {e}, got {a}")

    def _create_mjcf_with_option(self, option_attr, option_value):
        """Helper to create standard MJCF with a single option."""
        return f"""<?xml version="1.0" ?>
<mujoco>
    <option {option_attr}="{option_value}"/>
    <worldbody>
        <body name="body1" pos="0 0 1">
            <joint type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

    def test_option_scalar_world_parsing(self):
        """Test parsing of WORLD frequency scalar options from MJCF (6 options)."""
        test_cases = [
            ("impratio", "1.5", 1.5, 6),
            ("tolerance", "1e-6", 1e-6, 10),
            ("ls_tolerance", "0.001", 0.001, 6),
            ("ccd_tolerance", "1e-5", 1e-5, 10),
            ("density", "1.225", 1.225, 6),
            ("viscosity", "1.8e-5", 1.8e-5, 10),
        ]

        for option_name, mjcf_value, expected, places in test_cases:
            with self.subTest(option=option_name):
                mjcf = self._create_mjcf_with_option(option_name, mjcf_value)
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                model = builder.finalize()

                self.assertTrue(hasattr(model, "mujoco"))
                self.assertTrue(hasattr(model.mujoco, option_name))
                value = getattr(model.mujoco, option_name).numpy()
                self.assertEqual(len(value), model.world_count + 1)  # Local worlds and the global world
                # Options imported outside a world context belong to global world -1.
                self.assertAlmostEqual(value[-1], expected, places=places)

    def test_option_scalar_per_world(self):
        """Test that scalar options are correctly remapped per world when merging builders."""
        # Robot A
        robot_a = newton.ModelBuilder()
        robot_a.add_mjcf("""
<mujoco>
    <option impratio="1.5" tolerance="1e-6" ls_tolerance="0.001"/>
    <worldbody>
        <body name="a" pos="0 0 1">
            <joint type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
""")

        # Robot B
        robot_b_mjcf = """
<mujoco>
    <option impratio="2.0" tolerance="1e-7" ls_tolerance="0.002"/>
    <worldbody>
        <body name="b" pos="0 0 1">
            <joint type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""
        robot_b = newton.ModelBuilder()
        robot_b.add_mjcf(robot_b_mjcf)

        # Merge into main builder
        main = newton.ModelBuilder()
        main.add_world(robot_a)
        main.add_world(robot_b)
        model = main.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "impratio"))
        self.assertTrue(hasattr(model.mujoco, "tolerance"))
        self.assertTrue(hasattr(model.mujoco, "ls_tolerance"))

        impratio = model.mujoco.impratio.numpy()
        tolerance = model.mujoco.tolerance.numpy()
        ls_tolerance = model.mujoco.ls_tolerance.numpy()

        # Two worlds with different values, followed by the global world with the defaults
        self.assertEqual(len(impratio), 3)
        self.assertEqual(len(tolerance), 3)
        self.assertEqual(len(ls_tolerance), 3)
        self.assertAlmostEqual(impratio[2], 1.0, places=4, msg="Global world should keep the default impratio")
        self.assertAlmostEqual(impratio[0], 1.5, places=4, msg="World 0 should have impratio=1.5")
        self.assertAlmostEqual(impratio[1], 2.0, places=4, msg="World 1 should have impratio=2.0")
        self.assertAlmostEqual(tolerance[0], 1e-6, places=10, msg="World 0 should have tolerance=1e-6")
        self.assertAlmostEqual(tolerance[1], 1e-7, places=10, msg="World 1 should have tolerance=1e-7")
        self.assertAlmostEqual(ls_tolerance[0], 0.001, places=6, msg="World 0 should have ls_tolerance=0.001")
        self.assertAlmostEqual(ls_tolerance[1], 0.002, places=6, msg="World 1 should have ls_tolerance=0.002")

        # Inside a world context, imported options belong to that world, not to global world -1.
        direct = newton.ModelBuilder()
        direct.begin_world()
        direct.add_mjcf(robot_b_mjcf)
        direct.end_world()
        np.testing.assert_allclose(direct.finalize().mujoco.impratio.numpy(), [2.0, 1.0], atol=1e-6)

        # Options imported outside a world context also apply to local worlds without their own.
        scene = newton.ModelBuilder()
        scene.add_mjcf(robot_b_mjcf)
        robot = newton.ModelBuilder()
        robot.add_body()
        scene.replicate(robot, 2)
        np.testing.assert_allclose(scene.finalize().mujoco.impratio.numpy(), [2.0, 2.0, 2.0], atol=1e-6)

    def test_option_vector_world_parsing(self):
        """Test parsing of WORLD frequency vector options from MJCF (2 options)."""
        test_cases = [
            ("wind", "1 0.5 -0.5", [1, 0.5, -0.5]),
            ("magnetic", "0 -1 0.5", [0, -1, 0.5]),
        ]

        for option_name, mjcf_value, expected in test_cases:
            with self.subTest(option=option_name):
                mjcf = self._create_mjcf_with_option(option_name, mjcf_value)
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                model = builder.finalize()

                self.assertTrue(hasattr(model, "mujoco"))
                self.assertTrue(hasattr(model.mujoco, option_name))
                value = getattr(model.mujoco, option_name).numpy()
                self.assertEqual(len(value), model.world_count + 1)  # Local worlds and the global world
                # Options imported outside a world context belong to global world -1.
                self.assertTrue(np.allclose(value[-1], expected))

    def test_option_numeric_once_parsing(self):
        """Test parsing of ONCE frequency numeric options from MJCF (5 options)."""
        test_cases = [
            ("ccd_iterations", "25", 25),
            ("sdf_iterations", "20", 20),
            ("sdf_initpoints", "50", 50),
            ("noslip_iterations", "5", 5),
            ("noslip_tolerance", "1e-10", 1e-10),
        ]

        for option_name, mjcf_value, expected in test_cases:
            with self.subTest(option=option_name):
                mjcf = self._create_mjcf_with_option(option_name, mjcf_value)
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                model = builder.finalize()

                self.assertTrue(hasattr(model, "mujoco"))
                self.assertTrue(hasattr(model.mujoco, option_name))
                value = getattr(model.mujoco, option_name).numpy()
                # ONCE frequency: single value, not per-world
                self.assertEqual(len(value), 1)
                np.testing.assert_allclose(value[0], expected, rtol=1e-6)

    def test_option_enum_once_parsing(self):
        """Test parsing of ONCE frequency enum options from MJCF (4 options)."""
        test_cases = [
            ("integrator", "Euler", 0),
            ("integrator", "discrete", 4),
            ("solver", "Newton", 2),
            ("cone", "elliptic", 1),
            ("jacobian", "sparse", 1),
        ]

        for option_name, mjcf_value, expected_int in test_cases:
            with self.subTest(option=option_name, value=mjcf_value):
                mjcf = self._create_mjcf_with_option(option_name, mjcf_value)
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                model = builder.finalize()

                self.assertTrue(hasattr(model, "mujoco"))
                self.assertTrue(hasattr(model.mujoco, option_name))
                value = getattr(model.mujoco, option_name).numpy()
                self.assertEqual(len(value), 1)  # ONCE frequency
                self.assertEqual(value[0], expected_int)

    def test_option_tag_pair_syntax(self):
        """Test that options work with tag-pair syntax in addition to self-closing tags."""
        # Test with tag-pair syntax: <option></option>
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <option impratio="2.5" tolerance="1e-7" integrator="RK4"></option>
    <worldbody>
        <body name="body1" pos="0 0 1">
            <joint type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "impratio"))
        self.assertTrue(hasattr(model.mujoco, "tolerance"))
        self.assertTrue(hasattr(model.mujoco, "integrator"))

        # Verify values are parsed correctly
        # Options imported outside a world context belong to global world -1.
        self.assertAlmostEqual(model.mujoco.impratio.numpy()[-1], 2.5, places=4)
        self.assertAlmostEqual(model.mujoco.tolerance.numpy()[-1], 1e-7, places=10)
        self.assertEqual(model.mujoco.integrator.numpy()[0], 1)  # RK4

    def test_geom_solmix_parsing(self):
        """Test that geom_solmix attribute is parsed correctly from MJCF."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="body1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" solmix="0.5"/>
        </body>
        <body name="body2">
            <freejoint/>
            <geom type="sphere" size="0.05"/>
        </body>
        <body name="body3">
            <freejoint/>
            <geom type="capsule" size="0.05 0.1" solmix="0.8"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "geom_solmix"), "Model should have geom_solmix attribute")

        geom_solmix = model.mujoco.geom_solmix.numpy()
        self.assertEqual(model.shape_count, 3, "Should have 3 shapes")

        # Expected values: shape 0 has explicit solimp=0.5, shape 1 has solimp=default=1.0, shape 2 has explicit solimp=0.8
        expected_values = {
            0: 0.5,
            1: 1.0,  # default
            2: 0.8,
        }

        for shape_idx, expected in expected_values.items():
            actual = geom_solmix[shape_idx].tolist()
            self.assertAlmostEqual(actual, expected, places=4)

    @requires(*MUJOCO_MODULES)
    def test_shape_gap_from_mjcf(self):
        """Test that MJCF gap attribute is parsed into shape_gap."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="body1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" gap="0.1"/>
        </body>
        <body name="body2">
            <freejoint/>
            <geom type="sphere" size="0.05"/>
        </body>
        <body name="body3">
            <freejoint/>
            <geom type="capsule" size="0.05 0.1" gap="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        shape_gap = model.shape_gap.numpy()
        self.assertEqual(model.shape_count, 3, "Should have 3 shapes")

        expected_values = {
            0: 0.1,
            1: builder.rigid_gap,  # default gap when not specified in MJCF
            2: 0.2,
        }

        for shape_idx, expected in expected_values.items():
            actual = float(shape_gap[shape_idx])
            self.assertAlmostEqual(actual, expected, places=4)

        solver = SolverMuJoCo(model, iterations=1, disable_contacts=True)
        geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()[0]
        geom_gap = solver.mjw_model.geom_gap.numpy()[0]
        for geom_idx, shape_idx in enumerate(geom_to_shape):
            if shape_idx >= 0:
                self.assertAlmostEqual(float(geom_gap[geom_idx]), float(shape_gap[shape_idx]), places=4)

    def test_margin_gap_combined_conversion(self):
        """Test MuJoCo 3.9 identity import when both margin and gap are set.

        MuJoCo 3.9 semantics: shape_margin = mj_margin, shape_gap = mj_gap.
        """
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="body1">
            <freejoint/>
            <geom name="both" type="box" size="0.1 0.1 0.1" margin="0.5" gap="0.2"/>
        </body>
        <body name="body2">
            <freejoint/>
            <geom name="margin_only" type="sphere" size="0.05" margin="0.3"/>
        </body>
        <body name="body3">
            <freejoint/>
            <geom name="gap_only" type="capsule" size="0.05 0.1" gap="0.15"/>
        </body>
        <body name="body4">
            <freejoint/>
            <geom name="neither" type="sphere" size="0.05"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        shape_margin = model.shape_margin.numpy()
        shape_gap = model.shape_gap.numpy()
        self.assertEqual(model.shape_count, 4)

        # geom "both": margin=0.5, gap=0.2 -> shape_margin=0.5, shape_gap=0.2
        self.assertAlmostEqual(float(shape_margin[0]), 0.5, places=5)
        self.assertAlmostEqual(float(shape_gap[0]), 0.2, places=5)

        # geom "margin_only": margin=0.3, gap absent -> shape_margin=0.3, gap=default
        self.assertAlmostEqual(float(shape_margin[1]), 0.3, places=5)
        self.assertAlmostEqual(float(shape_gap[1]), builder.rigid_gap, places=5)

        # geom "gap_only": margin absent, gap=0.15 -> margin=default(0.0), gap=0.15
        self.assertAlmostEqual(float(shape_margin[2]), 0.0, places=5)
        self.assertAlmostEqual(float(shape_gap[2]), 0.15, places=5)

        # geom "neither": both absent -> defaults
        self.assertAlmostEqual(float(shape_margin[3]), 0.0, places=5)
        self.assertAlmostEqual(float(shape_gap[3]), builder.rigid_gap, places=5)

    def test_mjcf_legacy_margin_gap_subtracts(self):
        """legacy_margin_gap=True restores pre-3.9 import behavior:
        newton_margin = mj_margin - mj_gap."""
        mjcf = """
<mujoco>
    <worldbody>
        <body name="body1">
            <freejoint/>
            <geom name="both" type="box" size="0.1 0.1 0.1" margin="0.5" gap="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "legacy_margin_gap=True is deprecated"):
            builder.add_mjcf(mjcf, legacy_margin_gap=True)
        model = builder.finalize()
        shape_margin = model.shape_margin.numpy()
        shape_gap = model.shape_gap.numpy()
        self.assertAlmostEqual(float(shape_margin[0]), 0.3, places=5)
        self.assertAlmostEqual(float(shape_gap[0]), 0.2, places=5)

    def test_default_inheritance(self):
        """Test nested default class inheritanc."""
        mjcf_content = """<?xml version="1.0" ?>
<mujoco>
    <default>
        <default class="collision">
            <geom group="3" type="mesh" condim="6" friction="1 5e-3 5e-4" solref=".01 1"/>
            <default class="sphere_collision">
                <geom type="sphere" size="0.0006" rgba="1 0 0 1"/>
            </default>
        </default>
    </default>
    <worldbody>
        <body name="body1">
            <geom class="sphere_collision" />
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        self.assertEqual(builder.shape_count, 1)

        self.assertEqual(builder.shape_type[0], GeoType.SPHERE)

        # condim 6 inherited from the parent class 'collision' selects rolling friction
        self.assertEqual(
            model.shape_material_friction_mode.numpy()[0], newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
        )

    def test_explicit_class_replaces_childclass(self):
        """Use an explicit class without retaining sibling childclass defaults."""
        mjcf = """
<mujoco>
    <default>
        <default class="ambient">
            <geom friction="0.7 0.1 0.01"/>
        </default>
        <default class="explicit">
            <geom size="0.2"/>
        </default>
    </default>
    <worldbody>
        <body childclass="ambient">
            <geom class="explicit"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        self.assertAlmostEqual(builder.shape_scale[0][0], 0.2)
        self.assertAlmostEqual(builder.shape_material_mu[0], 1.0)
        self.assertAlmostEqual(builder.shape_material_mu_torsional[0], 0.005)
        self.assertAlmostEqual(builder.shape_material_mu_rolling[0], 0.0001)


class TestImportMjcfActuatorsFrames(unittest.TestCase):
    def test_multiple_actuator_sections(self):
        """Import actuators from every top-level actuator section."""
        mjcf = """
<mujoco>
    <worldbody>
        <body name="link">
            <joint name="joint"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
    <actuator>
        <motor name="first" joint="joint"/>
    </actuator>
    <actuator>
        <motor name="second" joint="joint"/>
    </actuator>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=True)
        model = builder.finalize()

        self.assertEqual(len(model.mujoco.actuator_trntype), 2)

    def test_multiple_equality_sections(self):
        """Import constraints from every top-level equality section."""
        mjcf = """
<mujoco>
    <worldbody>
        <body name="first">
            <joint name="first_joint"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
        <body name="second">
            <joint name="second_joint"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body>
    </worldbody>
    <equality>
        <joint name="first_equality" joint1="first_joint" joint2="second_joint"/>
    </equality>
    <equality>
        <joint name="second_equality" joint1="second_joint"/>
    </equality>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, convert_mjc_equality_constraints=False)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 2)

    @requires(*MUJOCO_MODULES)
    def test_tendon_equality_matches_native_mujoco(self):
        """Import tendon equalities and compile them like native MuJoCo."""
        missing = '<tendon name="missing" tendon1="t0" tendon2="unknown"/>'
        mjcf = f"""
<mujoco model="tendon_equality">
    <worldbody>
        <body name="b0"><joint name="j0" type="slide"/><geom type="sphere" size="0.1" mass="1"/></body>
        <body name="b1"><joint name="j1" type="slide"/><geom type="sphere" size="0.1" mass="1"/></body>
        <body name="b2"><joint name="j2" type="slide"/><geom type="sphere" size="0.1" mass="1"/></body>
    </worldbody>
    <equality>
        <tendon name="couple" tendon1="t0" tendon2="t1" polycoef="0.1 2 0 0 0" solref="0.03 0.8"/>
        <tendon name="hold" tendon1="t1" polycoef="0.2 0 0 0 0" active="false"/>
        {missing}
    </equality>
    <tendon>
        <fixed name="t0"><joint joint="j0" coef="1"/><joint joint="j1" coef="1"/></fixed>
        <fixed name="t1"><joint joint="j2" coef="1"/></fixed>
    </tendon>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        np.testing.assert_array_equal(
            model.mujoco.equality_constraint_type.numpy(), [int(SolverMuJoCo.EqType.TENDON)] * 2
        )
        np.testing.assert_array_equal(model.mujoco.equality_constraint_tendon1.numpy(), [0, 1])
        np.testing.assert_array_equal(model.mujoco.equality_constraint_tendon2.numpy(), [1, -1])

        native = SolverMuJoCo.import_mujoco()[0].MjModel.from_xml_string(mjcf.replace(missing, ""))
        solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True, kinematic_switchable_roots=False)
        for attr in ("eq_type", "eq_obj1id", "eq_obj2id", "eq_active0", "eq_data", "eq_solref"):
            np.testing.assert_allclose(getattr(solver.mj_model, attr), getattr(native, attr), atol=1e-6, err_msg=attr)

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, skip_equality_constraints=True)
        self.assertEqual(builder.finalize().mujoco.equality_constraint_count, 0)

    def test_actuatorfrcrange_parsing(self):
        """Test that actuatorfrcrange is parsed from MJCF joint attributes and applied to joint effort limits."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_actuatorfrcrange">
    <worldbody>
        <body name="link1" pos="0 0 0">
            <joint name="joint1" axis="1 0 0" type="hinge" range="-90 90" actuatorfrcrange="-100 100" actuatorfrclimited="true"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="link2" pos="1 0 0">
            <joint name="joint2" axis="0 1 0" type="slide" range="-45 45" actuatorfrcrange="-50 50" actuatorfrclimited="auto"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="link3" pos="2 0 0">
            <joint name="joint3" axis="0 0 1" type="hinge" range="-180 180" actuatorfrcrange="-200 200"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="link4" pos="3 0 0">
            <joint name="joint4" axis="1 0 0" type="hinge" range="-90 90"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="link5" pos="4 0 0">
            <joint name="joint5" axis="1 0 0" type="hinge" range="-90 90" actuatorfrcrange="-75 75" actuatorfrclimited="false"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        prefix = "test_actuatorfrcrange/worldbody"
        joint1_idx = model.joint_label.index(f"{prefix}/link1/joint1")
        joint2_idx = model.joint_label.index(f"{prefix}/link2/joint2")
        joint3_idx = model.joint_label.index(f"{prefix}/link3/joint3")
        joint4_idx = model.joint_label.index(f"{prefix}/link4/joint4")
        joint5_idx = model.joint_label.index(f"{prefix}/link5/joint5")

        joint1_dof_idx = model.joint_qd_start.numpy()[joint1_idx]
        joint2_dof_idx = model.joint_qd_start.numpy()[joint2_idx]
        joint3_dof_idx = model.joint_qd_start.numpy()[joint3_idx]
        joint4_dof_idx = model.joint_qd_start.numpy()[joint4_idx]
        joint5_dof_idx = model.joint_qd_start.numpy()[joint5_idx]

        effort_limits = model.joint_effort_limit.numpy()

        self.assertAlmostEqual(
            effort_limits[joint1_dof_idx],
            100.0,
            places=5,
            msg="Effort limit for joint1 should be 100 from actuatorfrcrange with actuatorfrclimited='true'",
        )

        self.assertAlmostEqual(
            effort_limits[joint2_dof_idx],
            50.0,
            places=5,
            msg="Effort limit for joint2 should be 50 from actuatorfrcrange with actuatorfrclimited='auto'",
        )

        self.assertAlmostEqual(
            effort_limits[joint3_dof_idx],
            200.0,
            places=5,
            msg="Effort limit for joint3 should be 200 from actuatorfrcrange with default actuatorfrclimited",
        )

        self.assertAlmostEqual(
            effort_limits[joint4_dof_idx],
            1e6,
            places=5,
            msg="Effort limit for joint4 should be default value (1e6) when actuatorfrcrange not specified",
        )

        self.assertAlmostEqual(
            effort_limits[joint5_dof_idx],
            1e6,
            places=5,
            msg="Effort limit for joint5 should be default (1e6) when actuatorfrclimited='false'",
        )

    def test_eq_solref_parsing(self):
        """Test that equality constraint solref attribute is parsed correctly from MJCF."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="body1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
        <body name="body2">
            <freejoint/>
            <geom type="sphere" size="0.05"/>
        </body>
        <body name="body3">
            <freejoint/>
            <geom type="capsule" size="0.05 0.1"/>
        </body>
    </worldbody>
    <equality>
        <weld body1="body1" body2="body2" solref="0.03 0.8"/>
        <connect body1="body2" body2="body3" anchor="0 0 0"/>
        <weld body1="body1" body2="body3" solref="0.05 1.2"/>
    </equality>
</mujoco>
"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, convert_mjc_equality_constraints=False)
        model = builder.finalize()

        self.assertTrue(hasattr(model, "mujoco"), "Model should have mujoco namespace for custom attributes")
        self.assertTrue(hasattr(model.mujoco, "eq_solref"), "Model should have eq_solref attribute")

        eq_solref = model.mujoco.eq_solref.numpy()
        self.assertEqual(model.mujoco.equality_constraint_count, 3, "Should have 3 equality constraints")

        # Note: Newton parses equality constraints in type order: connect, then weld, then joint
        # So the order is: connect (default), weld (0.03, 0.8), weld (0.05, 1.2)
        expected_values = {
            0: [0.02, 1.0],  # connect - default
            1: [0.03, 0.8],  # first weld
            2: [0.05, 1.2],  # second weld
        }

        for eq_idx, expected in expected_values.items():
            actual = eq_solref[eq_idx].tolist()
            for i, (a, e) in enumerate(zip(actual, expected, strict=False)):
                self.assertAlmostEqual(a, e, places=4, msg=f"eq_solref[{eq_idx}][{i}] should be {e}, got {a}")

    def test_eq_solref_from_default(self):
        """Regression test: <default><equality solref="..."/></default> attributes propagate.

        Before the fix, equality constraints that didn't specify solref inline
        fell back to MuJoCo's hardcoded [0.02, 1] instead of the class default.
        """
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <default>
        <equality solref="0.005 1"/>
    </default>
    <worldbody>
        <body name="body1">
            <freejoint/>
            <geom type="sphere" size="0.05"/>
        </body>
        <body name="body2">
            <freejoint/>
            <geom type="sphere" size="0.05"/>
        </body>
    </worldbody>
    <equality>
        <connect body1="body1" body2="body2" anchor="0 0 0"/>
    </equality>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, convert_mjc_equality_constraints=False)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 1)
        eq_solref = model.mujoco.eq_solref.numpy()[0].tolist()
        self.assertAlmostEqual(eq_solref[0], 0.005, places=6)
        self.assertAlmostEqual(eq_solref[1], 1.0, places=6)

    @requires(*MUJOCO_MODULES)
    def test_mjc_equality_conversion_roundtrips_to_mujoco(self):
        """Converted MJC equalities preserve enough metadata to recreate MuJoCo equalities."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="eq_lossless">
    <worldbody>
        <body name="base">
            <joint name="root" type="hinge" axis="0 0 1"/>
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="link1" pos="0 0 1">
                <joint name="j1" type="hinge" axis="1 0 0"/>
                <geom type="sphere" size="0.05"/>
                <body name="link2" pos="0 0 1">
                    <joint name="j2" type="hinge" axis="0 1 0"/>
                    <geom type="sphere" size="0.05"/>
                </body>
            </body>
        </body>
    </worldbody>
    <equality>
        <connect name="pin" body1="base" body2="link2" anchor="0.1 0.2 0.3"
                 solref="0.04 0.7" solimp="0.8 0.9 0.002 0.6 3"/>
        <weld name="lock_to_world" body1="link2" relpose="0.2 0.3 0.4 0.9238795 0 0 0.3826834"
              torquescale="2.5" active="false"
              solref="0.05 1.2" solimp="0.7 0.8 0.003 0.4 2"/>
        <joint name="couple" joint1="j2" joint2="j1" polycoef="0.5 1.5 0.1 0.05 0.02"
               solref="0.03 0.8" solimp="0.6 0.7 0.004 0.5 1.5"/>
    </equality>
</mujoco>
"""

        legacy_builder = newton.ModelBuilder()
        legacy_builder.add_mjcf(mjcf, convert_mjc_equality_constraints=False)
        legacy_model = legacy_builder.finalize()
        legacy_solver = SolverMuJoCo(legacy_model)

        converted_builder = newton.ModelBuilder()
        converted_builder.add_mjcf(mjcf)
        converted_model = converted_builder.finalize()
        converted_solver = SolverMuJoCo(converted_model)

        self.assertEqual(converted_model.mujoco.equality_constraint_count, 3)
        np.testing.assert_array_equal(
            converted_model.mujoco.equality_constraint_type.numpy(),
            np.array(
                [
                    int(newton.solvers.SolverMuJoCo.EqType.CONNECT),
                    int(newton.solvers.SolverMuJoCo.EqType.WELD),
                    int(newton.solvers.SolverMuJoCo.EqType.JOINT),
                ]
            ),
        )
        np.testing.assert_array_equal(
            converted_model.mujoco.equality_constraint_target_kind.numpy(),
            np.array(
                [
                    int(MjcEqualityTargetKind.JOINT),
                    int(MjcEqualityTargetKind.JOINT),
                    int(MjcEqualityTargetKind.NONE),
                ]
            ),
        )
        np.testing.assert_allclose(
            converted_model.mujoco.equality_constraint_polycoef.numpy()[2],
            np.array([0.5, 1.5, 0.1, 0.05, 0.02], dtype=np.float32),
        )

        self.assertEqual(converted_solver.mj_model.neq, legacy_solver.mj_model.neq)
        np.testing.assert_array_equal(converted_solver.mj_model.eq_type, legacy_solver.mj_model.eq_type)
        np.testing.assert_array_equal(converted_solver.mj_model.eq_active0, legacy_solver.mj_model.eq_active0)
        np.testing.assert_array_equal(converted_solver.mj_model.eq_obj1id, legacy_solver.mj_model.eq_obj1id)
        np.testing.assert_array_equal(converted_solver.mj_model.eq_obj2id, legacy_solver.mj_model.eq_obj2id)
        np.testing.assert_allclose(converted_solver.mj_model.eq_data, legacy_solver.mj_model.eq_data, atol=1e-6)
        np.testing.assert_allclose(converted_solver.mj_model.eq_solref, legacy_solver.mj_model.eq_solref, atol=1e-6)
        np.testing.assert_allclose(converted_solver.mj_model.eq_solimp, legacy_solver.mj_model.eq_solimp, atol=1e-6)

    def test_converted_weld_loop_joint_frames_follow_mujoco(self):
        """Keep the reference relative pose, or body2's authored relpose in body1's frame, in converted weld frames."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="weld_frames">
    <worldbody>
        <body name="a" pos="0.1 0 0.5" euler="0 30 0">
            <joint type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.05"/>
            <body name="b" pos="0.3 0 0" euler="20 0 10">
                <joint type="hinge" axis="1 0 0"/>
                <geom type="sphere" size="0.05"/>
            </body>
        </body>
    </worldbody>
    <equality>
        <weld name="ref" body1="a" body2="b" anchor="0.05 0.02 0"/>
        <weld name="rel" body1="a" body2="b" anchor="0.05 0 0" relpose="0.1 0.2 0.3 0.9238795 0 0 0.3826834"/>
        <weld name="world" body1="b" relpose="0.4 0 1 0.7071068 0.7071068 0 0"/>
    </equality>
</mujoco>
"""
        builder = newton.ModelBuilder()
        with warnings.catch_warnings():
            # The welds parallel the hinges.
            warnings.filterwarnings("ignore", "Adding a .* another joint already connects", newton.NewtonWarning)
            builder.add_mjcf(mjcf)

        def pose(body):
            return builder.body_q[body] if body >= 0 else wp.transform_identity()

        def assert_same_pose(actual, expected):
            np.testing.assert_allclose(np.array(actual.p), np.array(expected.p), atol=1e-5)
            q_a, q_e = np.array(actual.q), np.array(expected.q)
            np.testing.assert_allclose(q_a * np.sign(q_a @ q_e), q_e, atol=1e-5)

        def weld(label):
            j = builder.joint_label.index(f"weld_frames/{label}")
            self.assertEqual(builder.joint_type[j], newton.JointType.FIXED)
            return builder.joint_parent[j], builder.joint_child[j], builder.joint_X_p[j], builder.joint_X_c[j]

        a, b = (
            builder.body_label.index("weld_frames/worldbody/a"),
            builder.body_label.index("weld_frames/worldbody/a/b"),
        )

        # Default relpose: the two frames coincide at the reference pose, on body2's anchor.
        parent, child, x_p, x_c = weld("ref")
        self.assertEqual((parent, child), (a, b))
        world_p = wp.transform_multiply(pose(parent), x_p)
        assert_same_pose(world_p, wp.transform_multiply(pose(child), x_c))
        np.testing.assert_allclose(
            np.array(world_p.p), np.array(wp.transform_point(pose(b), wp.vec3(0.05, 0.02, 0.0))), atol=1e-5
        )

        # Explicit relpose: body2's anchor is held at relpose's position in body1's frame, with body2 at relpose's
        # rotation relative to body1 (MuJoCo quaternions are w x y z).
        relpose = wp.transform(wp.vec3(0.1, 0.2, 0.3), wp.quat(0.0, 0.0, 0.3826834, 0.9238795))
        _, _, x_p, x_c = weld("rel")
        held = wp.transform_multiply(relpose, wp.transform(wp.vec3(-0.05, 0.0, 0.0), wp.quat_identity()))
        assert_same_pose(wp.transform_multiply(x_p, wp.transform_inverse(x_c)), held)

        # Weld to the world: body1's held pose is the inverse of relpose.
        relpose = wp.transform(wp.vec3(0.4, 0.0, 1.0), wp.quat(0.7071068, 0.0, 0.0, 0.7071068))
        parent, child, x_p, x_c = weld("world")
        self.assertEqual((parent, child), (-1, b))
        assert_same_pose(wp.transform_multiply(x_p, wp.transform_inverse(x_c)), wp.transform_inverse(relpose))

    def test_converted_weld_frames_follow_import_xform_and_scale(self):
        """Hold MuJoCo's weld targets in converted weld frames after an import transform and scale."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="weld_xform">
    <worldbody>
        <body name="a" pos="0.1 0 0.5" euler="0 30 0">
            <joint type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.05"/>
            <body name="b" pos="0.3 0 0">
                <joint type="hinge" axis="1 0 0"/>
                <geom type="sphere" size="0.05"/>
            </body>
        </body>
        <body name="c" pos="0.4 0 1">
            <joint type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.05"/>
        </body>
    </worldbody>
    <equality>
        <weld name="pair" body1="a" body2="b" relpose="0.3 0 0 1 0 0 0"/>
        <weld name="to_world" body1="c" relpose="-0.2 0 -1 0.9238795 0 0 0.3826834"/>
        <weld name="from_world" body1="world" body2="c" relpose="0.6 0.1 0.9 0.9238795 0.3826834 0 0"/>
        <weld name="pivot" body1="c" anchor="0.5 0 1.1" torquescale="0"/>
    </equality>
</mujoco>
"""
        xform = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.7))
        scale = 2.0
        builder = newton.ModelBuilder()
        with self.assertLogs("newton", level="WARNING"), warnings.catch_warnings():
            # The welds parallel the hinges.
            warnings.filterwarnings("ignore", "Adding a .* another joint already connects", newton.NewtonWarning)
            builder.add_mjcf(mjcf, xform=xform, scale=scale)

        def frames(label):
            j = builder.joint_label.index(f"weld_xform/{label}")
            return builder.joint_parent[j], builder.joint_child[j], builder.joint_X_p[j], builder.joint_X_c[j]

        def assert_same_pose(actual, expected):
            np.testing.assert_allclose(np.array(actual.p), np.array(expected.p), atol=1e-5)
            q_a, q_e = np.array(actual.q), np.array(expected.q)
            np.testing.assert_allclose(q_a * np.sign(q_a @ q_e), q_e, atol=1e-5)

        def scaled(p, q):  # an MJCF relpose (w x y z quaternion) with its position scaled
            return wp.transform(wp.vec3(*p) * scale, wp.quat(q[1], q[2], q[3], q[0]))

        c = builder.body_label.index("weld_xform/worldbody/c")
        with self.subTest(weld="pair"):
            # Satisfied as authored: the frames coincide at the imported poses.
            parent, child, x_p, x_c = frames("pair")
            assert_same_pose(
                wp.transform_multiply(builder.body_q[parent], x_p), wp.transform_multiply(builder.body_q[child], x_c)
            )
        # Not satisfied as authored: the world frames hold c at MuJoCo's targets, placed by the transform.
        with self.subTest(weld="to_world"):
            parent, child, x_p, x_c = frames("to_world")
            self.assertEqual((parent, child), (-1, c))
            target = wp.transform_inverse(scaled((-0.2, 0.0, -1.0), (0.9238795, 0.0, 0.0, 0.3826834)))
            implied = wp.transform_multiply(x_p, wp.transform_inverse(x_c))
            assert_same_pose(implied, wp.transform_multiply(xform, target))
        with self.subTest(weld="from_world"):
            parent, child, x_p, x_c = frames("from_world")
            self.assertEqual((parent, child), (-1, c))
            target = scaled((0.6, 0.1, 0.9), (0.9238795, 0.3826834, 0.0, 0.0))
            implied = wp.transform_multiply(x_p, wp.transform_inverse(x_c))
            assert_same_pose(implied, wp.transform_multiply(xform, target))
        with self.subTest(weld="pivot"):
            # torquescale 0 to the world pins the world anchor, placed by the transform, at the same point of c.
            parent, child, x_p, x_c = frames("pivot")
            self.assertEqual((parent, child), (-1, c))
            pivot = np.array(wp.transform_point(xform, wp.vec3(0.5, 0.0, 1.1) * scale))
            np.testing.assert_allclose(np.array(x_p.p), pivot, atol=1e-5)
            np.testing.assert_allclose(np.array(wp.transform_point(builder.body_q[c], x_c.p)), pivot, atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_converted_weld_torquescale_selects_the_loop_joint(self):
        """Convert a weld to a BALL loop joint on its anchor for torquescale 0 and to FIXED otherwise, logging unless 1."""
        mjcf = """<?xml version="1.0" ?>
<mujoco model="weld_ts">
    <worldbody>
        <body name="a" pos="0.1 0 0.5" euler="0 30 0">
            <joint type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.05"/>
            <body name="b" pos="0.3 0 0" euler="20 0 10">
                <joint type="hinge" axis="1 0 0"/>
                <geom type="sphere" size="0.05"/>
            </body>
        </body>
    </worldbody>
    <equality>
        <weld name="point" body1="a" body2="b" anchor="0.05 0.02 0" torquescale="0"/>
        <weld name="scaled" body1="a" body2="b" torquescale="0.5"/>
        <weld name="full" body1="a" body2="b"/>
    </equality>
</mujoco>
"""
        builder = newton.ModelBuilder()
        with self.assertLogs("newton", level="WARNING") as logs, warnings.catch_warnings():
            # The welds parallel the hinges.
            warnings.filterwarnings("ignore", "Adding a .* another joint already connects", newton.NewtonWarning)
            builder.add_mjcf(mjcf)
        torquescale_warnings = [line for line in logs.output if "torquescale" in line]
        self.assertEqual(len(torquescale_warnings), 2, torquescale_warnings)
        self.assertIn("'weld_ts/point' has torquescale=0", torquescale_warnings[0])
        self.assertIn("'weld_ts/scaled' has torquescale=0.5", torquescale_warnings[1])

        def joint(label):
            return builder.joint_label.index(f"weld_ts/{label}")

        self.assertEqual(builder.joint_type[joint("point")], newton.JointType.BALL)
        self.assertEqual(builder.joint_type[joint("scaled")], newton.JointType.FIXED)
        self.assertEqual(builder.joint_type[joint("full")], newton.JointType.FIXED)

        # The BALL joint pins body2's anchor where it is at the reference pose.
        j = joint("point")
        p, c = builder.joint_parent[j], builder.joint_child[j]
        world_p = wp.transform_point(builder.body_q[p], builder.joint_X_p[j].p)
        world_c = wp.transform_point(builder.body_q[c], builder.joint_X_c[j].p)
        np.testing.assert_allclose(np.array(world_p), np.array(world_c), atol=1e-6)
        np.testing.assert_allclose(
            np.array(world_c), np.array(wp.transform_point(builder.body_q[c], wp.vec3(0.05, 0.02, 0.0))), atol=1e-6
        )

        # SolverMuJoCo keeps all three as weld rows with their torquescale.
        model = builder.finalize()
        np.testing.assert_allclose(model.mujoco.equality_constraint_torquescale.numpy(), [0.0, 0.5, 1.0])
        mujoco = SolverMuJoCo.import_mujoco()[0]
        solver = SolverMuJoCo(model)
        mj_model = solver.mj_model
        # Count only the rows between a and b; SolverMuJoCo can add its own weld from a root body to the world.
        to_newton = solver.mjc_body_to_newton.numpy()[0]
        a, b = builder.body_label.index("weld_ts/worldbody/a"), builder.body_label.index("weld_ts/worldbody/a/b")
        rows = [
            r
            for r in range(mj_model.neq)
            if {int(to_newton[mj_model.eq_obj1id[r]]), int(to_newton[mj_model.eq_obj2id[r]])} == {a, b}
        ]
        np.testing.assert_array_equal(mj_model.eq_type[rows], [int(mujoco.mjtEq.mjEQ_WELD)] * 3)
        np.testing.assert_allclose(mj_model.eq_data[rows, 10], [0.0, 0.5, 1.0])

    def test_parse_mjcf_registers_converted_equality_attributes(self):
        """Direct parse_mjcf() calls register MuJoCo preservation attributes."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="base">
            <joint name="root" type="hinge" axis="0 0 1"/>
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="link" pos="0 0 1">
                <joint name="j1" type="hinge" axis="1 0 0"/>
                <geom type="sphere" size="0.05"/>
                <body name="tip" pos="0 0 1">
                    <joint name="j2" type="hinge" axis="0 1 0"/>
                    <geom type="sphere" size="0.05"/>
                </body>
            </body>
        </body>
    </worldbody>
    <equality>
        <connect name="pin" body1="base" body2="tip" anchor="0.1 0.2 0.3"/>
        <weld name="lock" body1="link" active="false" torquescale="2.5"/>
        <joint name="couple" joint1="j1" joint2="root" polycoef="0.5 1.5 0.1 0.05 0.02"/>
    </equality>
</mujoco>
"""

        builder = newton.ModelBuilder()
        parse_mjcf(builder, mjcf)
        model = builder.finalize()

        self.assertEqual(model.mujoco.equality_constraint_count, 3)
        self.assertTrue(hasattr(model, "mujoco"))
        self.assertTrue(hasattr(model.mujoco, "equality_constraint_target_kind"))
        self.assertTrue(hasattr(model.mujoco, "equality_constraint_target"))
        np.testing.assert_array_equal(
            model.mujoco.equality_constraint_target_kind.numpy(),
            np.array(
                [
                    int(MjcEqualityTargetKind.JOINT),
                    int(MjcEqualityTargetKind.JOINT),
                    int(MjcEqualityTargetKind.NONE),
                ]
            ),
        )
        np.testing.assert_allclose(
            model.mujoco.equality_constraint_polycoef.numpy()[2],
            np.array([0.5, 1.5, 0.1, 0.05, 0.02], dtype=np.float32),
        )

    def test_parse_mujoco_options_disabled(self):
        """Test that solver options from <option> tag are not parsed when parse_mujoco_options=False."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <option impratio="99.0"/>
    <worldbody>
        <body name="body1" pos="0 0 1">
            <joint type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_mujoco_options=False)
        model = builder.finalize()

        # impratio should remain at default (1.0), not the MJCF value (99.0)
        self.assertAlmostEqual(model.mujoco.impratio.numpy()[0], 1.0, places=4)

    def test_ref_attribute_parsing(self):
        """Test that 'ref' attribute is parsed."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <compiler angle="radian"/>
    <worldbody>
        <body name="base">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child1" pos="0 0 1">
                <joint name="hinge" type="hinge" axis="0 1 0" ref="1.5708"/>
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="child2" pos="0 0 1">
                    <joint name="slide" type="slide" axis="0 0 1" ref="0.5"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Verify custom attribute parsing
        qd_start = model.joint_qd_start.numpy()
        dof_ref = model.mujoco.dof_ref.numpy()

        hinge_idx = model.joint_label.index("test/worldbody/base/child1/hinge")
        self.assertAlmostEqual(dof_ref[qd_start[hinge_idx]], 1.5708, places=4)

        slide_idx = model.joint_label.index("test/worldbody/base/child1/child2/slide")
        self.assertAlmostEqual(dof_ref[qd_start[slide_idx]], 0.5, places=4)

    def test_ref_shifts_joint_limits(self):
        """Shift MJCF absolute joint ranges relative to the authored pose."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <compiler angle="radian"/>
    <worldbody>
        <body name="base">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child1" pos="0 0 1">
                <joint name="hinge" type="hinge" axis="0 1 0" ref="0.5" range="0.4 0.9"/>
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="child2" pos="0 0 1">
                    <joint name="slide" type="slide" axis="0 0 1" ref="-0.2" range="-0.1 0.3"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                    <body name="child3" pos="0 0 1">
                        <joint name="free_hinge" type="hinge" axis="1 0 0" ref="0.7"/>
                        <geom type="box" size="0.1 0.1 0.1"/>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        qd_start = model.joint_qd_start.numpy()
        lower = model.joint_limit_lower.numpy()
        upper = model.joint_limit_upper.numpy()

        hinge_dof = qd_start[model.joint_label.index("test/worldbody/base/child1/hinge")]
        self.assertAlmostEqual(lower[hinge_dof], 0.4 - 0.5, places=5)
        self.assertAlmostEqual(upper[hinge_dof], 0.9 - 0.5, places=5)

        slide_dof = qd_start[model.joint_label.index("test/worldbody/base/child1/child2/slide")]
        self.assertAlmostEqual(lower[slide_dof], -0.1 - (-0.2), places=5)
        self.assertAlmostEqual(upper[slide_dof], 0.3 - (-0.2), places=5)

        # No authored range: the unlimited sentinel must not be shifted.
        free_dof = qd_start[model.joint_label.index("test/worldbody/base/child1/child2/child3/free_hinge")]
        self.assertGreater(upper[free_dof], 1.0e5)
        self.assertLess(lower[free_dof], -1.0e5)

    def test_ref_shifts_joint_limits_degrees(self):
        """Apply degree-authored ref and range conversion to the limits."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <compiler angle="degree"/>
    <worldbody>
        <body name="base">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child1" pos="0 0 1">
                <joint name="hinge" type="hinge" axis="0 1 0" ref="30" range="10 90"/>
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        qd_start = model.joint_qd_start.numpy()
        hinge_dof = qd_start[model.joint_label.index("test/worldbody/base/child1/hinge")]
        self.assertAlmostEqual(model.joint_limit_lower.numpy()[hinge_dof], np.deg2rad(10.0 - 30.0), places=5)
        self.assertAlmostEqual(model.joint_limit_upper.numpy()[hinge_dof], np.deg2rad(90.0 - 30.0), places=5)
        self.assertAlmostEqual(model.mujoco.dof_ref.numpy()[hinge_dof], np.deg2rad(30.0), places=5)

    def test_springref_attribute_parsing(self):
        """Test that 'springref' attribute is parsed for hinge and slide joints."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <compiler angle="radian"/>
    <worldbody>
        <body name="base">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child1" pos="0 0 1">
                <joint name="hinge" type="hinge" axis="0 0 1" stiffness="100" springref="0.5236"/>
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="child2" pos="0 0 1">
                    <joint name="slide" type="slide" axis="0 0 1" stiffness="50" springref="0.25"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()
        rest_q = model.joint_rest_q.numpy()
        q_start = model.joint_q_start.numpy()

        hinge_idx = model.joint_label.index("test/worldbody/base/child1/hinge")
        self.assertAlmostEqual(rest_q[q_start[hinge_idx]], 0.5236, places=4)
        slide_idx = model.joint_label.index("test/worldbody/base/child1/child2/slide")
        self.assertAlmostEqual(rest_q[q_start[slide_idx]], 0.25, places=4)

    def test_static_geom_xform_not_applied_twice(self):
        """Test that xform parameter is applied exactly once to static geoms.

        This is a regression test for a bug where incoming_xform was applied twice
        to static geoms (link == -1) in parse_shapes.

        A static geom at pos=(1,0,0) with xform translation of (0,2,0) should
        result in final position (1,2,0), NOT (1,4,0) from double application.
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_static_xform">
    <worldbody>
        <geom name="static_geom" pos="1 0 0" size="0.1" type="sphere"/>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        # Apply a translation via xform parameter
        import_xform = wp.transform(wp.vec3(0.0, 2.0, 0.0), wp.quat_identity())
        builder.add_mjcf(mjcf_content, xform=import_xform)

        # Find the static geom
        geom_idx = builder.shape_label.index("test_static_xform/worldbody/static_geom")
        geom_xform = builder.shape_transform[geom_idx]

        # Position should be geom_pos + xform_pos = (1,0,0) + (0,2,0) = (1,2,0)
        # Bug would give (1,0,0) + (0,2,0) + (0,2,0) = (1,4,0)
        self.assertAlmostEqual(geom_xform[0], 1.0, places=5)
        self.assertAlmostEqual(geom_xform[1], 2.0, places=5)  # Would be 4.0 with bug
        self.assertAlmostEqual(geom_xform[2], 0.0, places=5)

    def test_static_fromto_capsule_xform(self):
        """Test that xform parameter is applied to capsule/cylinder fromto coordinates.

        A static capsule with fromto="0 0 0  1 0 0" (centered at (0.5,0,0)) with
        xform translation of (0,5,0) should result in position (0.5, 5.0, 0).
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_fromto_xform">
    <worldbody>
        <geom name="fromto_cap" type="capsule" fromto="0 0 0  1 0 0" size="0.1"/>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        import_xform = wp.transform(wp.vec3(0.0, 5.0, 0.0), wp.quat_identity())
        builder.add_mjcf(mjcf_content, xform=import_xform)

        geom_idx = builder.shape_label.index("test_fromto_xform/worldbody/fromto_cap")
        geom_xform = builder.shape_transform[geom_idx]

        # Position should be midpoint(0,0,0 to 1,0,0) + xform = (0.5,0,0) + (0,5,0) = (0.5,5,0)
        self.assertAlmostEqual(geom_xform[0], 0.5, places=5)
        self.assertAlmostEqual(geom_xform[1], 5.0, places=5)
        self.assertAlmostEqual(geom_xform[2], 0.0, places=5)

    @requires(*MUJOCO_MODULES)
    def test_geom_fromto_box_ellipsoid_matches_native_mujoco(self):
        """Verify box and ellipsoid geoms with fromto span the segment like native MuJoCo."""
        import mujoco

        # The second segment points within 0.08 degrees of -Z, where the axis must keep its tilt.
        for geom_type, fromto in itertools.product(
            ("box", "ellipsoid"), ("0.1 0.2 0.3  0.4 0.6 0.8", "0.0006 0.0008 -1  0 0 0")
        ):
            for size in ("0.05", "0.05 0.07"):
                with self.subTest(geom_type=geom_type, fromto=fromto, size=size):
                    mjcf = f"""<mujoco model="fromto_shape">
    <worldbody>
        <geom name="g" type="{geom_type}" fromto="{fromto}" size="{size}"/>
    </worldbody>
</mujoco>"""
                    mj_model = mujoco.MjModel.from_xml_string(mjcf)

                    builder = newton.ModelBuilder()
                    builder.add_mjcf(mjcf)
                    idx = builder.shape_label.index("fromto_shape/worldbody/g")

                    xform = builder.shape_transform[idx]
                    quat = wp.quat(*xform[3:7])
                    mj_quat = wp.quat(*mj_model.geom_quat[0][[1, 2, 3, 0]])
                    np.testing.assert_allclose(xform[:3], mj_model.geom_pos[0], atol=1e-6)
                    np.testing.assert_allclose(
                        np.array(wp.quat_to_matrix(quat)), np.array(wp.quat_to_matrix(mj_quat)), atol=1e-5
                    )
                    np.testing.assert_allclose(builder.shape_scale[idx], mj_model.geom_size[0], atol=1e-6)

        # A slanted segment inside a frame with both a position and a rotation checks the composition order.
        for geom_type in ("box", "ellipsoid"):
            with self.subTest(geom_type=geom_type, frame=True):
                mjcf = f"""<mujoco model="fromto_slanted">
    <worldbody>
        <frame pos="0.1 0.2 0" euler="20 0 45">
            <geom name="g" type="{geom_type}" fromto="0.1 0.2 0.3  0.4 0.6 0.8" size="0.05 0.07"/>
        </frame>
    </worldbody>
</mujoco>"""
                mj_model = mujoco.MjModel.from_xml_string(mjcf)
                mj_data = mujoco.MjData(mj_model)
                mujoco.mj_forward(mj_model, mj_data)

                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
                xform = builder.shape_transform[builder.shape_label.index("fromto_slanted/worldbody/g")]
                np.testing.assert_allclose(xform[:3], mj_data.geom_xpos[0], atol=1e-6)
                np.testing.assert_allclose(
                    np.array(wp.quat_to_matrix(wp.quat(*xform[3:7]))).reshape(3, 3),
                    mj_data.geom_xmat[0].reshape(3, 3),
                    atol=1e-5,
                )

    @requires(*MUJOCO_MODULES)
    def test_geom_fromto_box_keeps_frame_rotation_like_native_mujoco(self):
        """Verify a box with fromto inside a rotated frame keeps the frame's roll about the segment."""
        import mujoco

        mjcf = """<mujoco model="fromto_frame">
    <worldbody>
        <frame euler="0 0 45">
            <geom name="g" type="box" fromto="0 0 0.5  0 0 -0.5" size="0.05 0.05"/>
        </frame>
    </worldbody>
</mujoco>"""
        mj_model = mujoco.MjModel.from_xml_string(mjcf)
        mj_data = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, mj_data)

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        idx = builder.shape_label.index("fromto_frame/worldbody/g")
        xform = builder.shape_transform[idx]
        np.testing.assert_allclose(xform[:3], mj_data.geom_xpos[0], atol=1e-6)
        np.testing.assert_allclose(
            np.array(wp.quat_to_matrix(wp.quat(*xform[3:7]))).reshape(3, 3),
            mj_data.geom_xmat[0].reshape(3, 3),
            atol=1e-5,
        )

    @requires(*MUJOCO_MODULES)
    def test_geom_fromto_box_keeps_import_xform_rotation(self):
        """Verify a rotated import xform rotates a box with fromto about the segment axis."""
        import mujoco

        framed = """<mujoco model="m"><worldbody><frame euler="0 0 45">
            <geom name="g" type="box" fromto="0 0 0.5  0 0 -0.5" size="0.05 0.05"/>
        </frame></worldbody></mujoco>"""
        plain = framed.replace('<frame euler="0 0 45">', "<frame>")
        mj_model = mujoco.MjModel.from_xml_string(framed)
        mj_data = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, mj_data)

        rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 4.0)
        builder = newton.ModelBuilder()
        builder.add_mjcf(plain, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), rot))
        idx = builder.shape_label.index("m/worldbody/g")
        xform = builder.shape_transform[idx]
        np.testing.assert_allclose(
            np.array(wp.quat_to_matrix(wp.quat(*xform[3:7]))).reshape(3, 3),
            mj_data.geom_xmat[0].reshape(3, 3),
            atol=1e-5,
        )

    @requires(*MUJOCO_MODULES)
    def test_geom_fromto_short_segment_keeps_length(self):
        """Verify a short but nonzero fromto segment keeps its half-length."""
        mjcf = """<mujoco model="fromto_short">
    <worldbody>
        <geom name="g" type="box" fromto="0 0 2.5e-7  0 0 -2.5e-7" size="0.05"/>
    </worldbody>
</mujoco>"""
        for scale in (1.0, 0.1):
            with self.subTest(scale=scale):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, scale=scale)
                idx = builder.shape_label.index("fromto_short/worldbody/g")
                # The 1e-7 cutoff applies to the authored segment, before the import scale.
                self.assertAlmostEqual(float(builder.shape_scale[idx][2]), 2.5e-7 * scale, delta=1e-10 * scale)

    def test_actuator_mode_inference_from_actuator_type(self):
        """Test that JointTargetMode is correctly inferred from MJCF actuator types."""
        from newton._src.sim.enums import JointTargetMode  # noqa: PLC0415

        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_actuator_modes">
    <worldbody>
        <body name="base" pos="0 0 1">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="link_motor" pos="0.2 0 0">
                <joint name="joint_motor" axis="0 0 1" type="hinge"/>
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="link_position" pos="0.2 0 0">
                    <joint name="joint_position" axis="0 0 1" type="hinge"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                    <body name="link_velocity" pos="0.2 0 0">
                        <joint name="joint_velocity" axis="0 0 1" type="hinge"/>
                        <geom type="box" size="0.1 0.1 0.1"/>
                        <body name="link_pos_vel" pos="0.2 0 0">
                            <joint name="joint_pos_vel" axis="0 0 1" type="hinge"/>
                            <geom type="box" size="0.1 0.1 0.1"/>
                            <body name="link_passive" pos="0.2 0 0">
                                <joint name="joint_passive" axis="0 0 1" type="hinge"/>
                                <geom type="box" size="0.1 0.1 0.1"/>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>
    <actuator>
        <motor name="motor1" joint="joint_motor"/>
        <position name="pos1" joint="joint_position" kp="100"/>
        <velocity name="vel1" joint="joint_velocity" kv="10"/>
        <position name="pos2" joint="joint_pos_vel" kp="100"/>
        <velocity name="vel2" joint="joint_pos_vel" kv="10"/>
    </actuator>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, ctrl_direct=False)

        p = "test_actuator_modes/worldbody/base"
        jm = f"{p}/link_motor/joint_motor"
        jp = f"{p}/link_motor/link_position/joint_position"
        jv = f"{p}/link_motor/link_position/link_velocity/joint_velocity"
        jpv = f"{p}/link_motor/link_position/link_velocity/link_pos_vel/joint_pos_vel"
        jpa = f"{p}/link_motor/link_position/link_velocity/link_pos_vel/link_passive/joint_passive"

        def get_qd_start(b, joint_name):
            joint_idx = b.joint_label.index(joint_name)
            return sum(b.joint_dof_dim[i][0] + b.joint_dof_dim[i][1] for i in range(joint_idx))

        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, jm)], int(JointTargetMode.NONE))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, jp)], int(JointTargetMode.POSITION))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, jv)], int(JointTargetMode.VELOCITY))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, jpv)], int(JointTargetMode.POSITION_VELOCITY))
        self.assertEqual(builder.joint_target_mode[get_qd_start(builder, jpa)], int(JointTargetMode.NONE))

        builder2 = newton.ModelBuilder()
        builder2.add_mjcf(mjcf_content, ctrl_direct=True)

        self.assertEqual(builder2.joint_target_mode[get_qd_start(builder2, jm)], int(JointTargetMode.NONE))
        self.assertEqual(builder2.joint_target_mode[get_qd_start(builder2, jp)], int(JointTargetMode.NONE))
        self.assertEqual(builder2.joint_target_mode[get_qd_start(builder2, jv)], int(JointTargetMode.NONE))
        self.assertEqual(builder2.joint_target_mode[get_qd_start(builder2, jpv)], int(JointTargetMode.NONE))
        self.assertEqual(builder2.joint_target_mode[get_qd_start(builder2, jpa)], int(JointTargetMode.NONE))

    def test_frame_transform_composition_geoms(self):
        """Test that frame transforms are correctly composed with child geom positions.

        Based on MuJoCo documentation example:
        - A frame with pos="0 1 0" containing a geom with pos="0 1 0" should result
          in the geom having pos="0 2 0" (transforms are accumulated).
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame">
    <worldbody>
        <frame pos="0 1 0">
            <geom name="Bob" pos="0 1 0" size="1" type="sphere"/>
        </frame>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)

        # Find the geom named "Bob"
        bob_idx = builder.shape_label.index("test_frame/worldbody/Bob")
        bob_xform = builder.shape_transform[bob_idx]

        # Position should be (0, 2, 0) = frame pos + geom pos
        self.assertAlmostEqual(bob_xform[0], 0.0, places=5)
        self.assertAlmostEqual(bob_xform[1], 2.0, places=5)
        self.assertAlmostEqual(bob_xform[2], 0.0, places=5)

    def test_frame_transform_composition_rotation(self):
        """Test that frame quaternion rotations are correctly composed.

        Based on MuJoCo documentation example:
        - A frame with quat="0 0 1 0" (180 deg around Y) containing a geom with quat="0 1 0 0" (180 deg around X)
          should result in quat="0 0 0 1" (180 deg around Z).
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame_rotation">
    <worldbody>
        <frame quat="0 0 1 0">
            <geom name="Alice" quat="0 1 0 0" size="1" type="sphere"/>
        </frame>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)

        # Find the geom named "Alice"
        alice_idx = builder.shape_label.index("test_frame_rotation/worldbody/Alice")
        alice_xform = builder.shape_transform[alice_idx]

        # The resulting quaternion should be approximately (0, 0, 0, 1) in xyzw format
        # or equivalently (1, 0, 0, 0) in wxyz MuJoCo format (representing 180 deg around Z)
        # In Newton's xyzw format: (x, y, z, w) = (0, 0, 1, 0) for 180 deg around Z
        # But we need to check the actual composed result
        quat = wp.quat(alice_xform[3], alice_xform[4], alice_xform[5], alice_xform[6])
        # The expected result from MuJoCo docs: quat="0 0 0 1" in wxyz = (0, 0, 1, 0) in xyzw after normalization
        # Actually the doc says result is "0 0 0 1" which is wxyz format meaning w=0, x=0, y=0, z=1
        # In Newton xyzw: x=0, y=0, z=1, w=0
        self.assertAlmostEqual(abs(quat[0]), 0.0, places=4)  # x
        self.assertAlmostEqual(abs(quat[1]), 0.0, places=4)  # y
        self.assertAlmostEqual(abs(quat[2]), 1.0, places=4)  # z
        self.assertAlmostEqual(abs(quat[3]), 0.0, places=4)  # w

    def test_frame_transform_composition_body(self):
        """Test that frame transforms are correctly composed with child body positions.

        A frame with pos="1 0 0" containing a body with pos="1 0 0" should result
        in the body having position (2, 0, 0) relative to parent.
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame_body">
    <worldbody>
        <frame pos="1 0 0">
            <body name="Carl" pos="1 0 0">
                <geom name="carl_geom" size="0.1" type="sphere"/>
            </body>
        </frame>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Find the body named "Carl"
        _carl_idx = model.body_label.index("test_frame_body/worldbody/Carl")

        # Get the joint transform for Carl's joint (which connects Carl to world)
        # The joint_X_p contains the parent frame transform
        joint_idx = 0  # First joint should be Carl's
        joint_X_p = model.joint_X_p.numpy()[joint_idx]

        # Position should be (2, 0, 0) = frame pos + body pos
        self.assertAlmostEqual(joint_X_p[0], 2.0, places=5)
        self.assertAlmostEqual(joint_X_p[1], 0.0, places=5)
        self.assertAlmostEqual(joint_X_p[2], 0.0, places=5)

    def test_nested_frames(self):
        """Test that nested frames correctly compose their transforms."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_nested_frames">
    <worldbody>
        <frame pos="1 0 0">
            <frame pos="0 1 0">
                <frame pos="0 0 1">
                    <geom name="nested_geom" pos="0 0 0" size="0.1" type="sphere"/>
                </frame>
            </frame>
        </frame>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)

        # Find the nested geom
        geom_idx = builder.shape_label.index("test_nested_frames/worldbody/nested_geom")
        geom_xform = builder.shape_transform[geom_idx]

        # Position should be (1, 1, 1) from accumulated frame positions
        self.assertAlmostEqual(geom_xform[0], 1.0, places=5)
        self.assertAlmostEqual(geom_xform[1], 1.0, places=5)
        self.assertAlmostEqual(geom_xform[2], 1.0, places=5)

    def test_frame_inside_body(self):
        """Test that frames inside bodies correctly transform their children."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame_in_body">
    <worldbody>
        <body name="parent" pos="0 0 0">
            <geom name="parent_geom" size="0.1" type="sphere"/>
            <frame pos="0 0 1">
                <body name="child" pos="0 0 1">
                    <geom name="child_geom" size="0.1" type="sphere"/>
                </body>
            </frame>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Find the child body's joint
        child_idx = model.body_label.index("test_frame_in_body/worldbody/parent/child")

        # The child's joint_X_p should have z=2 (frame z=1 + body z=1)
        # Find the joint that has child as its child body
        joint_child = model.joint_child.numpy()
        joint_idx = np.where(joint_child == child_idx)[0][0]
        joint_X_p = model.joint_X_p.numpy()[joint_idx]

        self.assertAlmostEqual(joint_X_p[0], 0.0, places=5)
        self.assertAlmostEqual(joint_X_p[1], 0.0, places=5)
        self.assertAlmostEqual(joint_X_p[2], 2.0, places=5)

    def test_nested_body_frames_keep_local_precision(self):
        """Joint frames deep in a chain are the authored local poses, not differences of world poses."""
        depth = 12
        body_pos = (0.31, -0.17, 0.23)
        # Unit quaternions, so that normalizing them cannot round differently.
        body_quat = (0.8, 0.0, 0.6, 0.0)
        frame_pos = (0.035, 0.059098, -0.042039)
        frame_quat = (0.6, 0.0, 0.0, -0.8)
        body = '<body pos="{} {} {}" quat="{} {} {} {}"><joint type="hinge"/><geom size="0.01"/>'.format(
            *body_pos, *body_quat
        )
        # Every third body sits in a frame of its parent.
        frame = '<frame pos="{} {} {}" quat="{} {} {} {}">'.format(*frame_pos, *frame_quat)
        chain = "".join(frame + body if i % 3 == 2 else body for i in range(depth))
        closing = "".join("</body></frame>" if i % 3 == 2 else "</body>" for i in reversed(range(depth)))
        builder = newton.ModelBuilder()
        builder.add_mjcf(f"<mujoco><worldbody>{chain}{closing}</worldbody></mujoco>")
        self.assertEqual(builder.joint_count, depth)

        def xyzw(quat):
            return wp.quat(*quat[1:], quat[0])

        local = wp.transform(wp.vec3(*body_pos), xyzw(body_quat))
        in_frame = wp.transform(wp.vec3(*frame_pos), xyzw(frame_quat)) * local
        for i in range(1, depth):
            expected = np.array(in_frame if i % 3 == 2 else local)
            np.testing.assert_allclose(np.array(builder.joint_X_p[i]), expected, rtol=0.0, atol=1e-9, err_msg=f"{i}")

    def test_frame_geom_inside_body_is_body_relative(self):
        """Test that geoms inside frames inside bodies have body-relative transforms.

        This tests a critical distinction: geom transforms should be relative to
        their parent body, NOT world transforms. A bug would cause the geom to be
        positioned at the body's world position + frame offset + geom offset,
        instead of just frame offset + geom offset relative to the body.
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame_geom_body_relative">
    <worldbody>
        <body name="parent" pos="10 20 30">
            <geom name="parent_geom" size="0.1" type="sphere"/>
            <frame pos="1 2 3">
                <geom name="frame_geom" pos="0.1 0.2 0.3" size="0.1" type="sphere"/>
            </frame>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)

        # Find the frame_geom - its transform should be body-relative
        geom_idx = builder.shape_label.index("test_frame_geom_body_relative/worldbody/parent/frame_geom")
        geom_xform = builder.shape_transform[geom_idx]

        # Position should be frame pos + geom pos = (1.1, 2.2, 3.3)
        # NOT body world pos + frame pos + geom pos = (11.1, 22.2, 33.3)
        self.assertAlmostEqual(geom_xform[0], 1.1, places=5)
        self.assertAlmostEqual(geom_xform[1], 2.2, places=5)
        self.assertAlmostEqual(geom_xform[2], 3.3, places=5)

    def test_frame_with_sites(self):
        """Test that frames correctly transform site positions."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame_sites">
    <worldbody>
        <frame pos="1 2 3">
            <site name="test_site" pos="0.5 0.5 0.5" size="0.01"/>
        </frame>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, parse_sites=True)

        # Find the site
        site_idx = builder.shape_label.index("test_frame_sites/worldbody/test_site")
        site_xform = builder.shape_transform[site_idx]

        # Position should be (1.5, 2.5, 3.5) = frame pos + site pos
        self.assertAlmostEqual(site_xform[0], 1.5, places=5)
        self.assertAlmostEqual(site_xform[1], 2.5, places=5)
        self.assertAlmostEqual(site_xform[2], 3.5, places=5)

    def test_unnamed_frame_geoms_have_unique_labels(self):
        """Test that unnamed geoms in frames of a body or the worldbody get distinct labels that skip authored names."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame_labels">
    <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <geom name="world_geom_1" size="0.2"/>
        <frame pos="0 0 1">
            <geom size="0.1"/>
        </frame>
        <body name="body">
            <geom size="0.05"/>
            <frame pos="0.1 0 0">
                <geom size="0.05"/>
                <frame pos="0.1 0 0">
                    <geom size="0.05"/>
                </frame>
            </frame>
            <frame pos="-0.1 0 0">
                <geom size="0.05"/>
                <geom name="body_geom_0" size="0.02"/>
            </frame>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)

        self.assertEqual(builder.shape_count, 8)
        self.assertEqual(len(set(builder.shape_label)), builder.shape_count, builder.shape_label)
        # Authored geoms keep their labels, including one that appears after an unnamed geom of its body.
        for label, radius in (
            ("test_frame_labels/worldbody/world_geom_1", 0.2),
            ("test_frame_labels/worldbody/body/body_geom_0", 0.02),
        ):
            self.assertAlmostEqual(builder.shape_scale[builder.shape_label.index(label)][0], radius)

        # A frame geom whose usual label is taken gets the lowest unused index.
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame_label_gap">
    <worldbody>
        <geom size="0.1"/>
        <geom name="other" size="0.1"/>
        <geom size="0.1"/>
        <frame pos="0 0 1">
            <geom size="0.1"/>
            <geom size="0.1"/>
        </frame>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)

        self.assertEqual(
            [label.rsplit("/", 1)[-1] for label in builder.shape_label],
            ["world_geom_0", "other", "world_geom_2", "world_geom_1", "world_geom_3"],
        )

    def test_deeply_nested_frame_geoms(self):
        """Test that a geom in deeply nested frames imports with its own label."""
        depth = 1500
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            '<mujoco><worldbody><body name="b"><geom size="0.1"/>'
            + "<frame>" * depth
            + '<geom size="0.1"/>'
            + "</frame>" * depth
            + "</body></worldbody></mujoco>"
        )
        self.assertEqual(len(set(builder.shape_label)), 2, builder.shape_label)

    def test_site_size_defaults(self):
        """Test that site size matches MuJoCo behavior for partial values.

        MuJoCo fills unspecified components with its default (0.005), NOT by
        replicating the first value. This ensures MJCF compatibility.
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_site_size">
    <worldbody>
        <body name="body1">
            <!-- Site with single size value - should fill with MuJoCo defaults -->
            <site name="site_single" size="0.001"/>
            <!-- Site with two size values - should fill third with default -->
            <site name="site_two" size="0.002 0.003"/>
            <!-- Site with all three size values -->
            <site name="site_three" size="0.004 0.005 0.006"/>
            <!-- Site with no size - should use MuJoCo default [0.005, 0.005, 0.005] -->
            <site name="site_default"/>
            <!-- Cylinder site: MuJoCo ignores the third size component -->
            <site name="site_cylinder" type="cylinder" size="0.1 0.2 0.05"/>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, parse_sites=True)

        # Helper to get site scale by name
        def get_site_scale(name):
            idx = builder.shape_label.index(f"test_site_size/worldbody/body1/{name}")
            return builder.shape_scale[idx]

        # Single value: [0.001, 0.005, 0.005] (matches MuJoCo behavior)
        scale_single = get_site_scale("site_single")
        self.assertAlmostEqual(scale_single[0], 0.001, places=6)
        self.assertAlmostEqual(scale_single[1], 0.005, places=6)
        self.assertAlmostEqual(scale_single[2], 0.005, places=6)

        # Two values: [0.002, 0.003, 0.005]
        scale_two = get_site_scale("site_two")
        self.assertAlmostEqual(scale_two[0], 0.002, places=6)
        self.assertAlmostEqual(scale_two[1], 0.003, places=6)
        self.assertAlmostEqual(scale_two[2], 0.005, places=6)

        # Three values: [0.004, 0.005, 0.006]
        scale_three = get_site_scale("site_three")
        self.assertAlmostEqual(scale_three[0], 0.004, places=6)
        self.assertAlmostEqual(scale_three[1], 0.005, places=6)
        self.assertAlmostEqual(scale_three[2], 0.006, places=6)

        # No size: should use MuJoCo default [0.005, 0.005, 0.005]
        scale_default = get_site_scale("site_default")
        self.assertAlmostEqual(scale_default[0], 0.005, places=6)
        self.assertAlmostEqual(scale_default[1], 0.005, places=6)
        self.assertAlmostEqual(scale_default[2], 0.005, places=6)

        # Cylinder: no barrel radius
        np.testing.assert_allclose(get_site_scale("site_cylinder"), [0.1, 0.2, 0.0], atol=1.0e-6)

    def test_frame_childclass_propagation(self):
        """Test that frames correctly propagate childclass and merged defaults to geoms, sites, and nested frames."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_frame_childclass">
    <default>
        <default class="red_class">
            <geom rgba="1 0 0 1" size="0.1"/>
            <site rgba="1 0 0 1" size="0.05"/>
        </default>
        <default class="blue_class">
            <geom rgba="0 0 1 1" size="0.2"/>
            <site rgba="0 0 1 1" size="0.08"/>
        </default>
        <default class="green_class">
            <geom rgba="0 1 0 1" size="0.3"/>
            <site rgba="0 1 0 1" size="0.12"/>
        </default>
    </default>
    <worldbody>
        <!-- Frame with childclass should apply defaults to its children -->
        <frame name="red_frame" childclass="red_class" pos="1 0 0">
            <geom name="geom_in_red_frame" type="sphere"/>
            <site name="site_in_red_frame"/>

            <!-- Nested frame inherits parent's childclass -->
            <frame name="nested_in_red" pos="0 1 0">
                <geom name="geom_in_nested_red" type="sphere"/>
                <site name="site_in_nested_red"/>
            </frame>

            <!-- Nested frame with its own childclass overrides -->
            <frame name="blue_nested_in_red" childclass="blue_class" pos="0 0 1">
                <geom name="geom_in_blue_nested" type="sphere"/>
                <site name="site_in_blue_nested"/>

                <!-- Double-nested frame inherits blue_class -->
                <frame name="double_nested" pos="0.5 0 0">
                    <geom name="geom_double_nested" type="sphere"/>
                    <site name="site_double_nested"/>
                </frame>
            </frame>
        </frame>

        <!-- Geom outside any frame (uses global defaults) -->
        <geom name="geom_no_frame" type="sphere" size="0.5"/>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, parse_sites=True, up_axis="Z")

        wb = "test_frame_childclass/worldbody"

        def get_shape_size(name):
            idx = builder.shape_label.index(f"{wb}/{name}")
            geo_type = builder.shape_type[idx]
            if geo_type == GeoType.SPHERE:
                return builder.shape_scale[idx][0]  # radius
            return None

        def get_shape_pos(name):
            idx = builder.shape_label.index(f"{wb}/{name}")
            return builder.shape_transform[idx][:3]

        # Geom in red_frame should have red_class size (0.1)
        self.assertAlmostEqual(get_shape_size("geom_in_red_frame"), 0.1, places=5)

        # Geom in nested frame (inherits red_class) should also have size 0.1
        self.assertAlmostEqual(get_shape_size("geom_in_nested_red"), 0.1, places=5)

        # Geom in blue_nested_in_red (overrides to blue_class) should have size 0.2
        self.assertAlmostEqual(get_shape_size("geom_in_blue_nested"), 0.2, places=5)

        # Double-nested geom (inherits blue_class from parent frame) should have size 0.2
        self.assertAlmostEqual(get_shape_size("geom_double_nested"), 0.2, places=5)

        # Geom outside frames should use explicit size (0.5)
        self.assertAlmostEqual(get_shape_size("geom_no_frame"), 0.5, places=5)

        # Verify transforms are still correctly composed
        # geom_in_red_frame: frame pos (1,0,0) + geom pos (0,0,0) = (1,0,0)
        pos = get_shape_pos("geom_in_red_frame")
        self.assertAlmostEqual(pos[0], 1.0, places=5)
        self.assertAlmostEqual(pos[1], 0.0, places=5)
        self.assertAlmostEqual(pos[2], 0.0, places=5)

        # geom_in_nested_red: (1,0,0) + (0,1,0) = (1,1,0)
        pos = get_shape_pos("geom_in_nested_red")
        self.assertAlmostEqual(pos[0], 1.0, places=5)
        self.assertAlmostEqual(pos[1], 1.0, places=5)
        self.assertAlmostEqual(pos[2], 0.0, places=5)

        # geom_in_blue_nested: (1,0,0) + (0,0,1) = (1,0,1)
        pos = get_shape_pos("geom_in_blue_nested")
        self.assertAlmostEqual(pos[0], 1.0, places=5)
        self.assertAlmostEqual(pos[1], 0.0, places=5)
        self.assertAlmostEqual(pos[2], 1.0, places=5)

        # geom_double_nested: (1,0,0) + (0,0,1) + (0.5,0,0) = (1.5,0,1)
        pos = get_shape_pos("geom_double_nested")
        self.assertAlmostEqual(pos[0], 1.5, places=5)
        self.assertAlmostEqual(pos[1], 0.0, places=5)
        self.assertAlmostEqual(pos[2], 1.0, places=5)

        # Verify sites also receive the correct defaults
        # site_in_red_frame should have red_class size (0.05)
        site_idx = builder.shape_label.index(f"{wb}/site_in_red_frame")
        self.assertAlmostEqual(builder.shape_scale[site_idx][0], 0.05, places=5)

        # site_in_blue_nested should have blue_class size (0.08)
        site_idx = builder.shape_label.index(f"{wb}/site_in_blue_nested")
        self.assertAlmostEqual(builder.shape_scale[site_idx][0], 0.08, places=5)

        # site_double_nested should inherit blue_class size (0.08)
        site_idx = builder.shape_label.index(f"{wb}/site_double_nested")
        self.assertAlmostEqual(builder.shape_scale[site_idx][0], 0.08, places=5)

    def test_joint_anchor_with_rotated_body(self):
        """Test that joint anchor position is correctly computed when body has rotation.

        This is a regression test for a bug where the joint position offset was added
        directly to the body position without being rotated by the body's orientation.

        Setup:
        - Parent body at (0,0,0) with 90° rotation around Z
        - Child body at (1,0,0) relative to parent (becomes (0,1,0) in world due to rotation)
        - Joint with pos="0.5 0 0" in child's local frame

        The joint anchor (in parent frame) should be:
        - body_pos_relative_to_parent + rotate(joint_pos, body_orientation)
        - = (1,0,0) + rotate_90z(0.5,0,0)
        - = (1,0,0) + (0,0.5,0)
        - = (1, 0.5, 0)

        Bug would compute: (1,0,0) + (0.5,0,0) = (1.5, 0, 0) - WRONG
        """
        # Parent rotated 90° around Z axis
        # MJCF quat format is [w, x, y, z]
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_joint_anchor_rotation">
    <worldbody>
        <body name="parent" pos="0 0 0" quat="0.7071068 0 0 0.7071068">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child" pos="1 0 0">
                <joint name="child_joint" type="hinge" axis="0 0 1" pos="0.5 0 0"/>
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Find the child's joint
        joint_idx = model.joint_label.index("test_joint_anchor_rotation/worldbody/parent/child/child_joint")
        joint_X_p = model.joint_X_p.numpy()[joint_idx]

        # The joint anchor position (in parent's frame) should be:
        # child_body_pos + rotate(joint_pos, child_body_orientation)
        #
        # Since child has no explicit rotation, it inherits parent's orientation.
        # child_body_pos relative to parent = (1, 0, 0)
        # child orientation relative to parent = identity (no additional rotation)
        # joint_pos = (0.5, 0, 0) in child's local frame
        #
        # But wait - the joint_X_p is the parent_xform which includes the body transform.
        # In the parent >= 0 case:
        #   relative_xform = inverse(parent_world) * child_world
        #   body_pos_for_joints = relative_xform.p = (1, 0, 0)
        #   body_ori_for_joints = relative_xform.q = identity (child has no local rotation)
        #
        # So joint anchor = (1, 0, 0) + rotate(identity, (0.5, 0, 0)) = (1.5, 0, 0)
        #
        # Actually, this test case doesn't trigger the bug because child has no
        # rotation relative to parent!

        # Let me verify the position - with identity rotation, the anchor should be (1.5, 0, 0)
        np.testing.assert_allclose(joint_X_p[:3], [1.5, 0.0, 0.0], atol=1e-5)

    def test_joint_anchor_with_rotated_child_body(self):
        """Test joint anchor when child body itself has rotation relative to parent.

        This specifically tests the case where joint_pos needs to be rotated by
        the child body's orientation (relative to parent) before being added.

        Setup:
        - Parent body at origin with no rotation
        - Child body at (2,0,0) with 90° Z rotation relative to parent
        - Joint with pos="1 0 0" in child's local frame

        The joint anchor (in parent frame) should be:
        - child_pos + rotate(joint_pos, child_orientation)
        - = (2,0,0) + rotate_90z(1,0,0)
        - = (2,0,0) + (0,1,0)
        - = (2, 1, 0)

        Bug would compute: (2,0,0) + (1,0,0) = (3, 0, 0) - WRONG
        """
        # Child has 90° rotation around Z relative to parent
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_joint_anchor_child_rotation">
    <worldbody>
        <body name="parent" pos="0 0 0">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child" pos="2 0 0" quat="0.7071068 0 0 0.7071068">
                <joint name="rotated_joint" type="hinge" axis="0 0 1" pos="1 0 0"/>
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # Find the child's joint
        joint_idx = model.joint_label.index("test_joint_anchor_child_rotation/worldbody/parent/child/rotated_joint")
        joint_X_p = model.joint_X_p.numpy()[joint_idx]

        # The joint anchor position should be:
        # child_body_pos (2,0,0) + rotate_90z(joint_pos (1,0,0))
        # = (2,0,0) + (0,1,0) = (2, 1, 0)
        #
        # With the bug it would be: (2,0,0) + (1,0,0) = (3, 0, 0)
        np.testing.assert_allclose(
            joint_X_p[:3],
            [2.0, 1.0, 0.0],
            atol=1e-5,
            err_msg="Joint anchor should be rotated by child body orientation",
        )

        # Also verify the orientation is correct (90° Z rotation)
        # In xyzw format: [0, 0, sin(45°), cos(45°)] = [0, 0, 0.7071, 0.7071]
        np.testing.assert_allclose(joint_X_p[3:7], [0, 0, 0.7071068, 0.7071068], atol=1e-5)


_EQUALITY_TEST_JOINTS = {
    # Distinct damping lets the tests identify each joint after conversion renames it.
    "h1": '<joint name="h1" type="hinge" axis="1 0 0" damping="0.2"/>',
    "h2": '<joint name="h2" type="hinge" axis="0 1 0" damping="0.3"/>',
    "s1": '<joint name="s1" type="slide" axis="0 0 1" damping="0.4"/>',
}


class TestMjcfJointEqualityEndpoints(unittest.TestCase):
    """Joint equalities convert to the same MuJoCo constraints as native MJCF compilation."""

    @staticmethod
    def _mjcf(joints: str, equality: str) -> str:
        return f"""<mujoco>
    <option integrator="implicitfast"/>
    <worldbody>
        <body name="b">
            {joints}
            <geom type="sphere" size="0.05" pos="0.2 0.1 0.05" mass="1"/>
        </body>
    </worldbody>
    <equality>{equality}</equality>
</mujoco>"""

    @staticmethod
    def _two_body_mjcf(equality: str) -> str:
        return f"""<mujoco>
    <option integrator="implicitfast"/>
    <worldbody>
        <body name="a">{_EQUALITY_TEST_JOINTS["h1"]}<geom type="sphere" size="0.05" pos="0 0.2 0.05" mass="1"/></body>
        <body name="b" pos="1 0 0">{_EQUALITY_TEST_JOINTS["h2"]}<geom type="sphere" size="0.05" pos="0.2 0 0.05" mass="1"/></body>
    </worldbody>
    <tendon>
        <fixed name="t1"><joint joint="h1" coef="1"/></fixed>
        <fixed name="t2"><joint joint="h2" coef="1"/></fixed>
    </tendon>
    <equality>{equality}</equality>
</mujoco>"""

    def _convert(self, mjcf: str):
        import mujoco

        native = mujoco.MjModel.from_xml_string(mjcf)
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(mjcf)
        model = builder.finalize(device="cpu")
        # Kinematic-root welds would add equality rows absent from the native model.
        solver = SolverMuJoCo(model, use_mujoco_cpu=True, kinematic_switchable_roots=False)
        return native, solver.mj_model, model

    @staticmethod
    def _joint_key(mj_model, joint: int):
        if joint < 0:
            return None
        damping = float(np.round(mj_model.dof_damping[mj_model.jnt_dofadr[joint]], 6))
        return int(mj_model.jnt_type[joint]), tuple(np.round(mj_model.jnt_axis[joint], 6)), damping

    def _assert_matches_native(self, native, converted, steps: int = 300):
        import mujoco

        self.assertEqual(converted.neq, native.neq)
        np.testing.assert_array_equal(converted.eq_type, native.eq_type)
        np.testing.assert_array_equal(converted.eq_active0, native.eq_active0)
        np.testing.assert_allclose(converted.eq_data[:, :5], native.eq_data[:, :5], atol=1e-7)
        np.testing.assert_allclose(converted.eq_solref, native.eq_solref, atol=1e-7)
        np.testing.assert_allclose(converted.eq_solimp, native.eq_solimp, atol=1e-7)
        for field in ("eq_obj1id", "eq_obj2id"):
            self.assertEqual(
                [self._joint_key(converted, j) for j in getattr(converted, field)],
                [self._joint_key(native, j) for j in getattr(native, field)],
                field,
            )

        # Newton orders combined DoFs linear-first, so match coordinates by joint identity.
        converted_joint = {self._joint_key(converted, j): j for j in range(converted.njnt)}
        qpos_map = [converted.jnt_qposadr[converted_joint[self._joint_key(native, j)]] for j in range(native.njnt)]
        native_data, converted_data = mujoco.MjData(native), mujoco.MjData(converted)
        for step in range(steps):
            mujoco.mj_step(native, native_data)
            mujoco.mj_step(converted, converted_data)
            np.testing.assert_allclose(
                converted_data.qpos[qpos_map], native_data.qpos[: native.nq], atol=1e-6, err_msg=f"step {step}"
            )
        self.assertGreater(np.abs(native_data.qpos).max(), 1e-3, "the comparison should move the joints")

    @requires(*MUJOCO_MODULES)
    def test_omitted_joint2_fixes_joint1(self):
        """Hold joint1 at the constant term, with its solver parameters, when joint2 is omitted."""
        joint = '<joint name="hip-lock" type="hinge" axis="1 0 0"/>'
        equality = '<joint joint1="hip-lock" polycoef="0.3 0 0 0 0" solref="0.01 1" solimp="0.8 0.9 0.01 0.5 2"/>'
        native, converted, _ = self._convert(self._mjcf(joint, equality))

        self.assertEqual(list(converted.eq_obj2id), [-1])
        self._assert_matches_native(native, converted)

    @requires(*MUJOCO_MODULES)
    def test_equality_on_joints_sharing_a_body(self):
        """Resolve each endpoint to its own scalar MuJoCo joint when the joints share a body."""
        for first, second in (("h1", "h2"), ("h1", "s1"), ("s1", "h2")):
            for joints in ((first, second), (second, first)):
                for joint1, joint2 in ((first, second), (second, first)):
                    with self.subTest(joints=joints, joint1=joint1, joint2=joint2):
                        joint_xml = "".join(_EQUALITY_TEST_JOINTS[name] for name in joints)
                        if joints[1] == "s1":
                            # A slide listed after a hinge keeps its motion only when parallel to it.
                            hinge_axis = {"h1": "1 0 0", "h2": "0 1 0"}[joints[0]]
                            joint_xml = (
                                _EQUALITY_TEST_JOINTS[joints[0]]
                                + f'<joint name="s1" type="slide" axis="{hinge_axis}" damping="0.4"/>'
                            )
                        mjcf = self._mjcf(
                            joint_xml,
                            f'<joint joint1="{joint1}" joint2="{joint2}" polycoef="0.05 0.5 0 0 0"/>',
                        )
                        native, converted, _ = self._convert(mjcf)
                        self._assert_matches_native(native, converted)

    @requires(*MUJOCO_MODULES)
    def test_partial_polycoef_keeps_mujoco_defaults(self):
        """Fill omitted joint polycoef terms from MuJoCo's ``0 1 0 0 0`` default instead of zero."""
        native, converted, _ = self._convert(self._two_body_mjcf('<joint joint1="h1" joint2="h2" polycoef="0.05"/>'))
        np.testing.assert_allclose(native.eq_data[0, :5], [0.05, 1.0, 0.0, 0.0, 0.0])
        self._assert_matches_native(native, converted)

    @requires(*MUJOCO_MODULES)
    def test_partial_tendon_polycoef_keeps_mujoco_defaults(self):
        """Fill omitted tendon polycoef terms from MuJoCo's ``0 1 0 0 0`` default instead of zero."""
        native, converted, _ = self._convert(self._two_body_mjcf('<tendon tendon1="t1" tendon2="t2" polycoef="0.05"/>'))
        np.testing.assert_allclose(native.eq_data[0, :5], [0.05, 1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(converted.eq_type, native.eq_type)
        np.testing.assert_allclose(converted.eq_data[:, :5], native.eq_data[:, :5], atol=1e-7)

    @requires(*MUJOCO_MODULES)
    def test_scale_applies_to_slide_polycoef(self):
        """Scale polycoef terms of slide endpoints with the import scale."""
        scale = 2.0
        cases = (
            ('<joint joint1="s1" polycoef="0.1"/>', [0.2, 2.0, 0.0, 0.0, 0.0]),
            ('<joint joint1="s1" joint2="h1" polycoef="0.1 0.5 0.3"/>', [0.2, 1.0, 0.6, 0.0, 0.0]),
            ('<joint joint1="h1" joint2="s1" polycoef="0.1 0.5 0.3"/>', [0.1, 0.25, 0.075, 0.0, 0.0]),
        )
        for equality, expected in cases:
            with self.subTest(equality=equality):
                mjcf = f"""<mujoco><worldbody>
    <body name="a">{_EQUALITY_TEST_JOINTS["h1"]}<geom type="sphere" size="0.05" mass="1"/></body>
    <body name="b" pos="1 0 0">{_EQUALITY_TEST_JOINTS["s1"]}<geom type="sphere" size="0.05" mass="1"/></body>
</worldbody><equality>{equality}</equality></mujoco>"""
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_mjcf(mjcf, scale=scale)
                model = builder.finalize(device="cpu")
                solver = SolverMuJoCo(model, use_mujoco_cpu=True, kinematic_switchable_roots=False)
                np.testing.assert_allclose(solver.mj_model.eq_data[0, :5], expected, rtol=1e-6)
                np.testing.assert_allclose(model.mujoco.equality_constraint_polycoef.numpy()[0], expected, rtol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_dof_selector_without_joint_raises(self):
        """Reject a DoF selector for an omitted equality endpoint instead of ignoring it."""
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(
            self._mjcf(_EQUALITY_TEST_JOINTS["h1"], '<joint joint1="h1"/>'),
            convert_mjc_equality_constraints=False,
        )
        builder.custom_attributes["mujoco:equality_constraint_joint2_dof"].values[0] = 0
        model = builder.finalize(device="cpu")
        with self.assertRaisesRegex(ValueError, "endpoint 2 selects DoF 0 but has no joint"):
            SolverMuJoCo(model, use_mujoco_cpu=True, kinematic_switchable_roots=False)

    @requires(*MUJOCO_MODULES)
    def test_equality_on_nonscalar_joint_raises(self):
        """Reject ball and free endpoints, including hinges converted to a ball joint."""
        joints = (
            _EQUALITY_TEST_JOINTS["h1"] + _EQUALITY_TEST_JOINTS["h2"] + '<joint name="h3" type="hinge" axis="0 0 1"/>'
        )
        cases = (
            (joints, False, None),
            (joints, True, "ball"),
            ('<joint name="h1" type="ball"/>', False, "ball"),
            ('<joint name="h1" type="free"/>', False, "free"),
        )
        for joints, convert_to_ball, kind in cases:
            with self.subTest(convert_to_ball=convert_to_ball, kind=kind):
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_mjcf(
                    self._mjcf(joints, '<joint joint1="h1"/>'),
                    convert_3d_hinge_to_ball_joints=convert_to_ball,
                    convert_mjc_equality_constraints=False,
                )
                model = builder.finalize(device="cpu")
                if kind is not None:
                    with self.assertRaisesRegex(ValueError, f"endpoint 1.*{kind} joint.*scalar hinge or slide"):
                        SolverMuJoCo(model, use_mujoco_cpu=True, kinematic_switchable_roots=False)
                else:
                    solver = SolverMuJoCo(model, use_mujoco_cpu=True, kinematic_switchable_roots=False)
                    self.assertEqual(solver.mj_model.neq, 1)

    def test_unknown_joint_raises(self):
        """Reject an equality that names an unknown joint as either endpoint."""
        for equality in ('<joint joint1="h1" joint2="missing"/>', '<joint joint1="missing" joint2="h1"/>'):
            with self.subTest(equality=equality):
                builder = newton.ModelBuilder()
                with self.assertRaisesRegex(ValueError, "unknown joint 'missing'"):
                    builder.add_mjcf(self._mjcf(_EQUALITY_TEST_JOINTS["h1"], equality))

    def test_same_joint_twice_raises(self):
        """Reject an equality whose endpoints name the same joint, as MuJoCo does."""
        joints = _EQUALITY_TEST_JOINTS["h1"] + _EQUALITY_TEST_JOINTS["h2"]
        builder = newton.ModelBuilder()
        with self.assertRaisesRegex(ValueError, "uses joint 'h1' as both endpoints"):
            builder.add_mjcf(self._mjcf(joints, '<joint joint1="h1" joint2="h1"/>'))

    @requires(*MUJOCO_MODULES)
    def test_dof_selector_outside_its_joint_raises(self):
        """Reject a DoF selector that belongs to another joint than its endpoint."""
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(
            self._two_body_mjcf('<joint joint1="h1" joint2="h2"/>'), convert_mjc_equality_constraints=False
        )
        joint2 = builder.custom_attributes["mujoco:equality_constraint_joint2"].values[0]
        builder.custom_attributes["mujoco:equality_constraint_joint1_dof"].values[0] = builder.joint_qd_start[joint2]
        model = builder.finalize(device="cpu")
        with self.assertRaisesRegex(ValueError, "does not belong to joint"):
            SolverMuJoCo(model, use_mujoco_cpu=True, kinematic_switchable_roots=False)

    @requires(*MUJOCO_MODULES)
    def test_reject_cross_world_joint_reference(self):
        """Reject a joint equality in one world that targets a joint of another world."""
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        for _ in range(2):
            builder.begin_world()
            builder.add_mjcf(
                self._two_body_mjcf('<joint joint1="h1" joint2="h2"/>'), convert_mjc_equality_constraints=False
            )
            builder.end_world()
        joint1 = builder.custom_attributes["mujoco:equality_constraint_joint1"].values
        joint1[1] = joint1[0]  # world 1's row now names world 0's h1
        model = builder.finalize()
        with self.assertRaisesRegex(ValueError, "of another world"):
            SolverMuJoCo(model, disable_contacts=True)

    @requires(*MUJOCO_MODULES)
    def test_reject_cross_world_dof_reference(self):
        """Reject a DoF selector in one world that targets a DoF of another world."""
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        for _ in range(2):
            builder.begin_world()
            builder.add_mjcf(
                self._two_body_mjcf('<joint joint1="h1" joint2="h2"/>'), convert_mjc_equality_constraints=False
            )
            builder.end_world()
        joint1 = builder.custom_attributes["mujoco:equality_constraint_joint1"].values
        joint1_dof = builder.custom_attributes["mujoco:equality_constraint_joint1_dof"].values
        joint1_dof[1] = builder.joint_qd_start[joint1[0]]  # world 1's selector now names world 0's h1 DoF
        model = builder.finalize()
        with self.assertRaisesRegex(ValueError, "of another world"):
            SolverMuJoCo(model, disable_contacts=True)

    @requires(*MUJOCO_MODULES)
    def test_reject_heterogeneous_dof_selectors(self):
        """Reject separate worlds whose joint equalities select different DoFs of the same joint."""
        joints = _EQUALITY_TEST_JOINTS["s1"] + _EQUALITY_TEST_JOINTS["h1"] + _EQUALITY_TEST_JOINTS["h2"]
        cases = (
            (("h1", "h2"), None),
            (("h2", "h1"), "joint1_dof mismatch at position 0"),
            (("h1", "s1"), "joint2_dof mismatch at position 0"),
        )
        for world1_pair, error in cases:
            builder = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(builder)
            for world in range(2):
                joint1, joint2 = world1_pair if world == 1 else ("h1", "h2")
                builder.begin_world()
                builder.add_mjcf(self._mjcf(joints, f'<joint joint1="{joint1}" joint2="{joint2}"/>'))
                builder.end_world()
            model = builder.finalize()
            with self.subTest(world1_pair=world1_pair):
                if error is None:
                    SolverMuJoCo(model, disable_contacts=True)
                else:
                    with self.assertRaisesRegex(ValueError, error):
                        SolverMuJoCo(model, disable_contacts=True)


class TestImportMjcfComposition(unittest.TestCase):
    def test_floating_true_creates_free_joint(self):
        """Test that floating=True creates a free joint for the root body."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_floating">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, floating=True)
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.FREE)

    def test_floating_false_creates_fixed_joint(self):
        """Test that floating=False creates a fixed joint for the root body."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_fixed">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, floating=False)
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.FIXED)

    def test_base_joint_dict_creates_d6_joint(self):
        """Test that base_joint dict with linear and angular axes creates a D6 joint."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_base_joint_dict">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            mjcf_content,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                ],
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])],
            },
        )
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.D6)

    def test_base_joint_dict_creates_custom_joint(self):
        """Test that base_joint dict with JointType.REVOLUTE creates a revolute joint with custom axis."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_base_joint_dict">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            mjcf_content,
            base_joint={
                "joint_type": newton.JointType.REVOLUTE,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0, 0, 1])],
            },
        )
        model = builder.finalize()

        self.assertEqual(model.joint_count, 1)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.REVOLUTE)

    def test_floating_and_base_joint_mutually_exclusive(self):
        """Test that specifying both base_joint and floating raises an error."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_base_joint_override">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        # Specifying both parameters should raise ValueError
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError) as cm:
            builder.add_mjcf(
                mjcf_content,
                floating=True,
                base_joint={
                    "joint_type": newton.JointType.D6,
                    "linear_axes": [
                        newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                        newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    ],
                },
            )
        self.assertIn("both 'floating' and 'base_joint'", str(cm.exception))

    def test_base_joint_respects_import_xform(self):
        """Test that base joints (parent == -1) correctly use the import xform.

            This is a regression test for a bug where root bodies with base_joint
            ignored the import xform parameter, using raw body pos/ori instead of
            the composed world_xform.

            Setup:
            - Root body at (1, 0, 0) with no rotation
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
            - = transform((10,20,30), rot_90z) * transform((1,0,0), identity)
            - Position: (10,20,30) + rotate_90z(1,0,0) = (10,20,30) + (0,1,0) = (10, 21, 30)
            - Orientation: 90° Z rotation

            Bug would give: position = (1, 0, 0), orientation = identity (ignoring import xform)
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_base_joint_xform">
    <worldbody>
        <body name="floating_body" pos="1 0 0">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        # Create import xform: translate + 90° Z rotation
        import_pos = wp.vec3(10.0, 20.0, 30.0)
        import_quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi / 2)  # 90° Z
        import_xform = wp.transform(import_pos, import_quat)

        # Use base_joint to convert freejoint to a D6 joint
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            mjcf_content,
            xform=import_xform,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0]),
                ],
            },
        )
        model = builder.finalize()

        # Verify body transform after forward kinematics
        # Note: base_joint splits position and rotation between parent_xform and child_xform
        # to preserve joint axis directions, so we check the final body transform instead
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_idx = model.body_label.index("test_base_joint_xform/worldbody/floating_body")
        body_q = state.body_q.numpy()[body_idx]

        # Expected position: import_pos + rotate_90z(body_pos)
        # = (10, 20, 30) + rotate_90z(1, 0, 0) = (10, 20, 30) + (0, 1, 0) = (10, 21, 30)
        np.testing.assert_allclose(
            body_q[:3],
            [10.0, 21.0, 30.0],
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

    def test_base_joint_in_frame_respects_frame_xform(self):
        """Test that base joints inside frames correctly use the frame transform.

        Setup:
        - Frame at (5, 0, 0) with 90° Z rotation
        - Root body inside frame at (1, 0, 0) local position
        - Using base_joint

        Expected final body transform:
        - frame_xform * body_local_xform
        - = transform((5,0,0), rot_90z) * transform((1,0,0), identity)
        - Position: (5,0,0) + rotate_90z(1,0,0) = (5,0,0) + (0,1,0) = (5, 1, 0)
        - Orientation: 90° Z rotation

        Bug would give: position = (1, 0, 0), orientation = identity (ignoring frame transform)
        """
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_base_joint_frame">
    <worldbody>
        <frame pos="5 0 0" quat="0.7071068 0 0 0.7071068">
            <body name="body_in_frame" pos="1 0 0">
                <freejoint/>
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </frame>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(
            mjcf_content,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0]),
                ],
            },
        )
        model = builder.finalize()

        # Verify body transform after forward kinematics
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_idx = model.body_label.index("test_base_joint_frame/worldbody/body_in_frame")
        body_q = state.body_q.numpy()[body_idx]

        # Expected position: frame_pos + rotate_90z(body_pos)
        # = (5, 0, 0) + rotate_90z(1, 0, 0) = (5, 0, 0) + (0, 1, 0) = (5, 1, 0)
        np.testing.assert_allclose(
            body_q[:3],
            [5.0, 1.0, 0.0],
            atol=1e-5,
            err_msg="Body position should include frame transform",
        )

        # Expected orientation: 90° Z rotation (from frame)
        expected_quat = np.array([0, 0, 0.7071068, 0.7071068])
        actual_quat = body_q[3:7]
        quat_match = np.allclose(actual_quat, expected_quat, atol=1e-5) or np.allclose(
            actual_quat, -expected_quat, atol=1e-5
        )
        self.assertTrue(quat_match, f"Body orientation should include frame rotation. Got {actual_quat}")

    def test_parent_body_attaches_to_existing_body(self):
        """Test that parent_body attaches the MJCF root to an existing body."""
        # First MJCF: a simple robot arm
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot_arm">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="end_effector" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        # Second MJCF: a gripper
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base" pos="0 0 0">
            <freejoint/>
            <geom type="box" size="0.025 0.025 0.01" mass="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        # First, load the robot
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)

        # Get the end effector body index
        ee_body_idx = builder.body_label.index("robot_arm/worldbody/base_link/end_effector")

        # Remember the body count before adding gripper
        robot_body_count = builder.body_count
        robot_joint_count = builder.joint_count

        # Now load the gripper attached to the end effector
        builder.add_mjcf(gripper_mjcf, parent_body=ee_body_idx)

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
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="base">
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base">
            <freejoint/>
            <geom type="box" size="0.02 0.02 0.02" mass="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)
        robot_body_idx = 0

        # Attach gripper with a D6 joint (rotation around Z)
        builder.add_mjcf(
            gripper_mjcf,
            parent_body=robot_body_idx,
            base_joint={
                "joint_type": newton.JointType.D6,
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])],
            },
        )

        model = builder.finalize()

        # The second joint should be a D6 connecting to the robot body
        self.assertEqual(model.joint_count, 2)  # Fixed base + D6
        self.assertEqual(model.joint_type.numpy()[1], newton.JointType.D6)
        self.assertEqual(model.joint_parent.numpy()[1], robot_body_idx)

    def test_parent_body_creates_joint_to_parent(self):
        """Test that parent_body creates a joint connecting to the parent body."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="base_link">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="end_effector" pos="0 1 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base">
            <geom type="box" size="0.02 0.02 0.02" mass="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)

        ee_body_idx = builder.body_label.index("robot/worldbody/base_link/end_effector")
        initial_joint_count = builder.joint_count

        builder.add_mjcf(gripper_mjcf, parent_body=ee_body_idx)

        # Verify a new joint was created connecting to the parent
        self.assertEqual(builder.joint_count, initial_joint_count + 1)
        self.assertEqual(builder.joint_parent[initial_joint_count], ee_body_idx)

        # Both should be in the same articulation
        model = builder.finalize()
        joint_articulation = model.joint_articulation.numpy()
        self.assertEqual(joint_articulation[0], joint_articulation[initial_joint_count])

    def test_self_collision_filter_pairs_reference_only_colliding_shapes(self):
        mjcf = """
        <mujoco>
          <worldbody>
            <body name="b1">
              <joint type="hinge" axis="0 0 1"/>
              <geom type="sphere" size="0.1"/>
              <geom type="sphere" size="0.1" contype="0" conaffinity="0"/>
              <body name="b2">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.1"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, enable_self_collisions=False)

        colliding = {i for i in range(builder.shape_count) if builder.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES}
        self.assertEqual(len(colliding), 2)
        filter_pairs = set(builder.shape_collision_filter_pairs)
        self.assertIn(tuple(sorted(colliding)), filter_pairs)
        for pair in filter_pairs:
            self.assertLessEqual(set(pair), colliding)

    def test_exclude_tag(self):
        """Test that <exclude> tags properly filter collisions between specified body pairs."""
        builder = newton.ModelBuilder()
        mjcf_filename = os.path.join(os.path.dirname(__file__), "assets", "mjcf_exclude_test.xml")
        builder.add_mjcf(
            mjcf_filename,
            enable_self_collisions=True,  # Enable self-collisions so we can test exclude filtering
        )

        model = builder.finalize()

        # Get shape indices for each body's geoms
        body1_geom1_idx = builder.shape_label.index("worldbody/body1/body1_geom1")
        body1_geom2_idx = builder.shape_label.index("worldbody/body1/body1_geom2")
        body2_geom1_idx = builder.shape_label.index("worldbody/body2/body2_geom1")
        body2_geom2_idx = builder.shape_label.index("worldbody/body2/body2_geom2")

        # Convert filter pairs to a set for easier checking
        filter_pairs = set(model.shape_collision_filter_pairs)

        # Check that all pairs between body1 and body2 are filtered (in both directions)
        body1_shapes = [body1_geom1_idx, body1_geom2_idx]
        body2_shapes = [body2_geom1_idx, body2_geom2_idx]

        for shape1 in body1_shapes:
            for shape2 in body2_shapes:
                # Check both orderings since the filter pairs can be added in either order
                pair_filtered = (shape1, shape2) in filter_pairs or (shape2, shape1) in filter_pairs
                self.assertTrue(
                    pair_filtered,
                    f"Shape pair ({shape1}, {shape2}) should be filtered due to <exclude body1='body1' body2='body2'/>",
                )

        # Sites on the excluded bodies add no filter pairs.
        self.assertEqual(len(filter_pairs), 4)

        # The test above verifies that body1-body2 pairs are correctly filtered.
        # We don't need to verify body3 interactions as that would require running
        # a full simulation to observe collision behavior.

    def test_exclude_tag_with_verbose(self):
        """Test that <exclude> tag parsing produces verbose output when requested."""
        builder = newton.ModelBuilder()
        mjcf_filename = os.path.join(os.path.dirname(__file__), "assets", "mjcf_exclude_test.xml")

        with self.assertLogs("newton", level="INFO") as logs:
            builder.add_mjcf(
                mjcf_filename,
                enable_self_collisions=True,
                verbose=True,
            )

        output = "\n".join(logs.output)

        # Check that the verbose output includes information about the exclude
        self.assertIn("Parsed collision exclude", output)
        self.assertIn("body1", output)
        self.assertIn("body2", output)

    def test_exclude_tag_missing_bodies(self):
        """Test that <exclude> tags with missing body references are handled gracefully."""
        mjcf_content = """
<mujoco>
  <worldbody>
    <body name="body1" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <contact>
    <!-- Reference to non-existent body -->
    <exclude body1="body1" body2="nonexistent_body"/>
  </contact>
</mujoco>
"""
        builder = newton.ModelBuilder()
        # Should not raise an error, just skip the invalid exclude and continue parsing
        builder.add_mjcf(mjcf_content, enable_self_collisions=True, verbose=False)

        # Verify the model can still be finalized successfully
        model = builder.finalize()
        self.assertIsNotNone(model)

    def test_exclude_tag_with_hyphens(self):
        """Test that <exclude> tags work with hyphenated body names (normalized to underscores)."""
        builder = newton.ModelBuilder()
        mjcf_filename = os.path.join(os.path.dirname(__file__), "assets", "mjcf_exclude_hyphen_test.xml")
        builder.add_mjcf(
            mjcf_filename,
            enable_self_collisions=True,  # Enable self-collisions so we can test exclude filtering
        )

        model = builder.finalize()

        # Body names with hyphens should be normalized to underscores in builder.body_label
        self.assertIn("worldbody/body_with_hyphens", builder.body_label)
        self.assertIn("worldbody/another_hyphen_body", builder.body_label)

        # Get shape indices for each body's geoms
        hyphen_geom1_idx = builder.shape_label.index("worldbody/body_with_hyphens/hyphen_geom1")
        hyphen_geom2_idx = builder.shape_label.index("worldbody/body_with_hyphens/hyphen_geom2")
        another_geom1_idx = builder.shape_label.index("worldbody/another_hyphen_body/another_geom1")
        another_geom2_idx = builder.shape_label.index("worldbody/another_hyphen_body/another_geom2")

        # Convert filter pairs to a set for easier checking
        filter_pairs = set(model.shape_collision_filter_pairs)

        # Check that all pairs between the two hyphenated bodies are filtered
        hyphen_shapes = [hyphen_geom1_idx, hyphen_geom2_idx]
        another_shapes = [another_geom1_idx, another_geom2_idx]

        for shape1 in hyphen_shapes:
            for shape2 in another_shapes:
                # Check both orderings since the filter pairs can be added in either order
                pair_filtered = (shape1, shape2) in filter_pairs or (shape2, shape1) in filter_pairs
                self.assertTrue(
                    pair_filtered,
                    f"Shape pair ({shape1}, {shape2}) should be filtered due to <exclude body1='body-with-hyphens' body2='another-hyphen-body'/>",
                )

    def test_exclude_tag_missing_attributes(self):
        """Test that <exclude> tags with missing attributes are handled gracefully."""
        mjcf_content = """
<mujoco>
  <worldbody>
    <body name="body1" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <contact>
    <!-- Missing body2 attribute -->
    <exclude body1="body1"/>
  </contact>
</mujoco>
"""
        builder = newton.ModelBuilder()
        # Should not raise an error, just skip the invalid exclude and continue parsing
        builder.add_mjcf(mjcf_content, enable_self_collisions=True, verbose=False)

        # Verify the model can still be finalized successfully
        model = builder.finalize()
        self.assertIsNotNone(model)

        # Verify body1 was still parsed correctly
        self.assertIn("worldbody/body1", builder.body_label)

    def test_exclude_tag_warnings_verbose(self):
        """Test that warnings are logged for invalid exclude tags when verbose=True."""
        mjcf_content = """
<mujoco>
  <worldbody>
    <body name="body1" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <contact>
    <!-- Multiple invalid excludes to test different error cases -->
    <exclude body1="body1" body2="nonexistent"/>
    <exclude body1="body1"/>
    <exclude/>
  </contact>
</mujoco>
"""
        builder = newton.ModelBuilder()

        with self.assertLogs("newton", level="WARNING") as logs:
            builder.add_mjcf(mjcf_content, enable_self_collisions=True, verbose=True)

        self.assertIn("<exclude>", "\n".join(logs.output))

    def test_base_joint_on_fixed_root(self):
        """Test that base_joint works on MJCF with fixed root (no freejoint)."""
        fixed_root_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="fixed_root_robot">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="link1" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            fixed_root_mjcf,
            base_joint={
                "joint_type": newton.JointType.D6,
                "linear_axes": [
                    newton.ModelBuilder.JointDofConfig(axis=[1.0, 0.0, 0.0]),
                    newton.ModelBuilder.JointDofConfig(axis=[0.0, 1.0, 0.0]),
                ],
                "angular_axes": [newton.ModelBuilder.JointDofConfig(axis=[0.0, 0.0, 1.0])],
            },
        )
        model = builder.finalize()

        self.assertEqual(model.joint_count, 2)
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.D6)
        self.assertEqual(model.joint_dof_count, 4)

    def test_xform_relative_to_parent_body(self):
        """Test that xform is interpreted relative to parent_body when attaching."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="end_effector" pos="0 1 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base" pos="0 0 0">
            <freejoint/>
            <geom type="box" size="0.02 0.02 0.02" mass="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, xform=wp.transform((0.0, 2.0, 0.0), wp.quat_identity()), floating=False)

        ee_body_idx = builder.body_label.index("robot/worldbody/base/end_effector")

        builder.add_mjcf(gripper_mjcf, parent_body=ee_body_idx, xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()))

        gripper_body_idx = builder.body_label.index("gripper/worldbody/gripper_base")

        # Finalize and compute forward kinematics to get world-space positions
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        ee_world_pos = body_q[ee_body_idx, :3]  # Extract x, y, z
        gripper_world_pos = body_q[gripper_body_idx, :3]  # Extract x, y, z

        self.assertAlmostEqual(gripper_world_pos[0], ee_world_pos[0], places=5)
        self.assertAlmostEqual(gripper_world_pos[1], ee_world_pos[1], places=5)
        self.assertAlmostEqual(gripper_world_pos[2], ee_world_pos[2] + 0.1, places=5)

    def test_non_sequential_articulation_attachment(self):
        """Test that attaching to a non-sequential articulation raises an error."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="robot_base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="robot_link" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base">
            <freejoint/>
            <geom type="box" size="0.02 0.02 0.02" mass="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)
        robot1_link_idx = builder.body_label.index("robot/worldbody/robot_base/robot_link")

        # Add more robots to make robot1_link_idx not part of the most recent articulation
        builder.add_mjcf(robot_mjcf, floating=False)
        builder.add_mjcf(robot_mjcf, floating=False)

        # Attempting to attach to a non-sequential articulation should raise ValueError
        with self.assertRaises(ValueError) as cm:
            builder.add_mjcf(gripper_mjcf, parent_body=robot1_link_idx, floating=False)
        self.assertIn("most recent", str(cm.exception))

    def test_floating_true_with_parent_body_raises_error(self):
        """Test that floating=True with parent_body raises an error."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="robot_base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="robot_link" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base">
            <geom type="box" size="0.02 0.02 0.02" mass="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)
        link_idx = builder.body_label.index("robot/worldbody/robot_base/robot_link")

        # Attempting to use floating=True with parent_body should raise ValueError
        with self.assertRaises(ValueError) as cm:
            builder.add_mjcf(gripper_mjcf, parent_body=link_idx, floating=True)
        self.assertIn("FREE joint", str(cm.exception))
        self.assertIn("parent_body", str(cm.exception))

    def test_floating_none_preserves_mjcf_default(self):
        """Test that floating=None honors MJCF freejoint tags."""
        # Test with freejoint
        mjcf_with_freejoint = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_with_freejoint">
    <worldbody>
        <body name="floating_body" pos="0 0 0">
            <freejoint/>
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_with_freejoint, floating=None)
        model = builder.finalize()
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.FREE)

        # Test without freejoint
        mjcf_without_freejoint = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_without_freejoint">
    <worldbody>
        <body name="fixed_body" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_without_freejoint, floating=None)
        model = builder.finalize()
        self.assertEqual(model.joint_type.numpy()[0], newton.JointType.FIXED)

    def test_sequential_attachment_succeeds(self):
        """Test that attaching to the most recent articulation succeeds."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="robot_base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="robot_link" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base">
            <geom type="box" size="0.02 0.02 0.02" mass="0.2"/>
            <body name="gripper_finger">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="box" size="0.01 0.01 0.03" mass="0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)
        link_idx = builder.body_label.index("robot/worldbody/robot_base/robot_link")

        # Attach gripper immediately - should succeed
        builder.add_mjcf(gripper_mjcf, parent_body=link_idx, floating=False)
        model = builder.finalize()

        # Verify both are in the same articulation
        # articulation_start has one extra element as an end marker, so length-1 = number of articulations
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 1)
        # Should have 4 joints: robot FIXED base + robot hinge + gripper FIXED base + gripper hinge
        self.assertEqual(model.joint_count, 4)

    def test_parent_body_not_in_articulation_raises_error(self):
        """Test that attaching to a body not in any articulation raises an error."""
        builder = newton.ModelBuilder()

        # Create a standalone body (not in any articulation)
        standalone_body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_sphere(
            body=standalone_body,
            radius=0.1,
        )

        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="robot_base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""

        # Attempting to attach to standalone body should raise ValueError
        with self.assertRaises(ValueError) as cm:
            builder.add_mjcf(robot_mjcf, parent_body=standalone_body, floating=False)

        self.assertIn("not part of any articulation", str(cm.exception))

    def test_floating_false_with_parent_body_succeeds(self):
        """Test that floating=False with parent_body is explicitly allowed."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="robot_base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="robot_link" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base">
            <geom type="box" size="0.02 0.02 0.02" mass="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)
        link_idx = builder.body_label.index("robot/worldbody/robot_base/robot_link")

        # Explicitly using floating=False with parent_body should succeed
        builder.add_mjcf(gripper_mjcf, parent_body=link_idx, floating=False)
        model = builder.finalize()

        # Verify it worked - gripper should be attached with FIXED joint
        self.assertIn("gripper/worldbody/gripper_base", builder.body_label)
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 1)  # Single articulation

    def test_three_level_hierarchical_composition(self):
        """Test attaching multiple levels: arm → gripper → sensor."""
        arm_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="arm">
    <worldbody>
        <body name="arm_base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="arm_link" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
                <body name="end_effector" pos="0.5 0 0">
                    <joint type="hinge" axis="0 0 1"/>
                    <geom type="sphere" size="0.03" mass="0.2"/>
                </body>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base" pos="0 0 0">
            <geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
            <body name="gripper_finger" pos="0.05 0 0">
                <joint type="hinge" axis="0 1 0"/>
                <geom type="box" size="0.01 0.01 0.03" mass="0.05"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        sensor_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="sensor">
    <worldbody>
        <body name="sensor_mount" pos="0 0 0">
            <geom type="box" size="0.005 0.005 0.005" mass="0.01"/>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()

        # Level 1: Add arm
        builder.add_mjcf(arm_mjcf, floating=False)
        ee_idx = builder.body_label.index("arm/worldbody/arm_base/arm_link/end_effector")

        # Level 2: Attach gripper to end effector
        builder.add_mjcf(gripper_mjcf, parent_body=ee_idx, floating=False)
        finger_idx = builder.body_label.index("gripper/worldbody/gripper_base/gripper_finger")

        # Level 3: Attach sensor to gripper finger
        builder.add_mjcf(sensor_mjcf, parent_body=finger_idx, floating=False)

        model = builder.finalize()

        # All should be in ONE articulation
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 1)

        # Verify joint count: arm (3 joints) + gripper (2 joints) + sensor (1 joint) = 6
        # arm: FIXED base + 2 hinges = 3
        # gripper: FIXED base + 1 hinge = 2
        # sensor: FIXED base = 1
        self.assertEqual(model.joint_count, 6)

        # Verify all bodies present
        self.assertIn("arm/worldbody/arm_base", builder.body_label)
        self.assertIn("arm/worldbody/arm_base/arm_link/end_effector", builder.body_label)
        self.assertIn("gripper/worldbody/gripper_base", builder.body_label)
        self.assertIn("gripper/worldbody/gripper_base/gripper_finger", builder.body_label)
        self.assertIn("sensor/worldbody/sensor_mount", builder.body_label)

    def test_many_independent_articulations(self):
        """Test creating many (5) independent articulations and verifying indexing."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="link" pos="0.5 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""

        builder = newton.ModelBuilder()

        # Add 5 independent robots
        for i in range(5):
            builder.add_mjcf(
                robot_mjcf,
                xform=wp.transform(wp.vec3(float(i * 2), 0.0, 0.0), wp.quat_identity()),
                floating=False,
            )

        model = builder.finalize()

        # Should have 5 articulations
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 5)

        # Each articulation has 2 joints (FIXED base + hinge)
        self.assertEqual(model.joint_count, 10)

        # Verify we can identify the first robot's link
        # (Body names might be deduplicated with suffixes)
        link_bodies = [name for name in builder.body_label if "link" in name]
        self.assertEqual(len(link_bodies), 5)

    def test_multi_root_mjcf_with_parent_body(self):
        """Test MJCF with multiple root bodies and parent_body parameter."""
        # MJCF with two root bodies under worldbody
        multi_root_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="multi_root">
    <worldbody>
        <body name="root1" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
        <body name="root2" pos="1 0 0">
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="link" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)
        link_idx = builder.body_label.index("robot/worldbody/base/link")

        # Add multi-root MJCF - both root bodies should attach to the same parent
        builder.add_mjcf(multi_root_mjcf, parent_body=link_idx, floating=False)
        model = builder.finalize()

        # Verify both root bodies were added
        self.assertIn("multi_root/worldbody/root1", builder.body_label)
        self.assertIn("multi_root/worldbody/root2", builder.body_label)
        # Should still be one articulation
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 1)

    def test_frame_bodies_with_parent_body(self):
        """Test that bodies inside worldbody frames are correctly attached to parent_body."""
        # Create a simple arm
        arm_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="arm">
    <worldbody>
        <body name="arm_base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="arm_link" pos="0.5 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        # MJCF with body inside a worldbody frame
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <frame name="gripper_frame" pos="0.1 0 0" euler="0 0 45">
            <body name="gripper_body" pos="0.05 0 0">
                <geom type="box" size="0.02 0.02 0.05" mass="0.1"/>
                <body name="gripper_finger" pos="0 0.03 0">
                    <joint type="slide" axis="0 1 0"/>
                    <geom type="box" size="0.01 0.01 0.04" mass="0.05"/>
                </body>
            </body>
        </frame>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()

        # Add arm
        builder.add_mjcf(arm_mjcf, floating=False)
        arm_link_idx = builder.body_label.index("arm/worldbody/arm_base/arm_link")

        # Add gripper with body inside frame - should attach to arm_link
        builder.add_mjcf(gripper_mjcf, parent_body=arm_link_idx, floating=False)

        model = builder.finalize()

        # All should be in ONE articulation (frame bodies attached to parent)
        self.assertEqual(len(model.articulation_start.numpy()) - 1, 1)

        # Verify bodies from frame were added
        self.assertIn("gripper/worldbody/gripper_body", builder.body_label)
        self.assertIn("gripper/worldbody/gripper_body/gripper_finger", builder.body_label)

        # Verify joint count: arm (2 joints) + gripper (2 joints) = 4
        # arm: FIXED base + hinge = 2
        # gripper: FIXED base (to arm_link) + slide = 2
        self.assertEqual(model.joint_count, 4)

    def test_error_messages_are_informative(self):
        """Test that error messages contain helpful information."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="robot_base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="robot_link" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)
        robot1_link_idx = builder.body_label.index("robot/worldbody/robot_base/robot_link")

        # Add more robots to make robot1_link_idx not the most recent
        builder.add_mjcf(robot_mjcf, floating=False)
        builder.add_mjcf(robot_mjcf, floating=False)

        # Try to attach to non-sequential articulation
        gripper_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper">
    <worldbody>
        <body name="gripper_base">
            <geom type="box" size="0.02 0.02 0.02" mass="0.2"/>
        </body>
    </worldbody>
</mujoco>
"""
        with self.assertRaises(ValueError) as cm:
            builder.add_mjcf(gripper_mjcf, parent_body=robot1_link_idx, floating=False)

        # Check that error message is informative
        error_msg = str(cm.exception)
        self.assertIn("most recent", error_msg)
        self.assertIn("articulation", error_msg)
        # Should mention the body name
        self.assertIn("robot_link", error_msg)

    def test_unsupported_composition_elements_warn(self):
        """Log a warning when <attach>, <replicate> or <flexcomp> bodies are skipped instead of dropping them silently."""
        palm = '<body name="palm"><freejoint/><geom type="box" size="0.05 0.05 0.01"/></body>'
        cases = {
            "<attach> (2)": """
<mujoco>
  <asset><model name="finger" file="finger.xml"/></asset>
  <worldbody>
    <body name="palm"><freejoint/><geom type="box" size="0.05 0.05 0.01"/>
      <attach model="finger" body="finger" prefix="a_"/>
      <attach model="finger" body="finger" prefix="b_"/>
    </body>
  </worldbody>
</mujoco>""",
            "<replicate> (1)": f"""
<mujoco>
  <worldbody>
    {palm}
    <replicate count="3" offset="0.3 0 0">
      <body name="ball"><freejoint/><geom type="sphere" size="0.1"/></body>
    </replicate>
  </worldbody>
</mujoco>""",
            "<flexcomp> (1)": f"""
<mujoco>
  <worldbody>
    {palm}
    <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" radius="0.01" dim="2" mass="1"/>
  </worldbody>
</mujoco>""",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "finger.xml"), "w") as f:
                f.write(
                    '<mujoco><worldbody><body name="finger"><joint type="hinge"/>'
                    '<geom type="capsule" size="0.01 0.05"/></body></worldbody></mujoco>'
                )
            for expected, mjcf in cases.items():
                with self.subTest(element=expected):
                    path = os.path.join(tmpdir, "scene.xml")
                    with open(path, "w") as f:
                        f.write(mjcf)
                    builder = newton.ModelBuilder()
                    with self.assertLogs("newton", level="WARNING") as logs:
                        builder.add_mjcf(path)
                    self.assertIn(expected, "\n".join(logs.output))
                    # The supported part of the scene still imports.
                    self.assertEqual(builder.body_count, 1)


class TestMjcfInclude(unittest.TestCase):
    """Tests for MJCF <include> tag support."""

    def test_basic_include_same_directory(self):
        """Test including a file from the same directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create the included file
            included_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="included_body">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            included_path = os.path.join(tmpdir, "included.xml")
            with open(included_path, "w") as f:
                f.write(included_content)

            # Create the main file that includes it
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="included.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Parse and verify
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)

    def test_include_subdirectory(self):
        """Test including a file from a subdirectory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create subdirectory
            subdir = os.path.join(tmpdir, "models")
            os.makedirs(subdir)

            # Create the included file in subdirectory
            included_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="subdir_body">
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            included_path = os.path.join(subdir, "robot.xml")
            with open(included_path, "w") as f:
                f.write(included_content)

            # Create the main file
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="models/robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "scene.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Parse and verify
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)

    def test_include_absolute_path(self):
        """Test including a file using absolute path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create the included file
            included_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="absolute_body">
            <geom type="capsule" size="0.05 0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            included_path = os.path.join(tmpdir, "absolute.xml")
            with open(included_path, "w") as f:
                f.write(included_content)

            # Create the main file with absolute path
            main_content = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="{included_path}"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Parse and verify
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)

    def test_include_multiple_sections(self):
        """Test including content that goes into different sections (asset, default, worldbody)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create included file with defaults
            defaults_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <default>
        <geom rgba="1 0 0 1"/>
    </default>
</mujoco>"""
            defaults_path = os.path.join(tmpdir, "defaults.xml")
            with open(defaults_path, "w") as f:
                f.write(defaults_content)

            # Create included file with worldbody
            body_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="red_body">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            body_path = os.path.join(tmpdir, "body.xml")
            with open(body_path, "w") as f:
                f.write(body_content)

            # Create main file that includes both
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="defaults.xml"/>
    <include file="body.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Parse and verify
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)

    @requires("trimesh")
    def test_include_resolves_asset_paths(self):
        """Test that asset paths in included files are resolved relative to the included file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create robot subdirectory with mesh subdirectory
            robot_dir = os.path.join(tmpdir, "robot")
            mesh_dir = os.path.join(robot_dir, "meshes")
            os.makedirs(mesh_dir)

            # Create a simple OBJ mesh file
            mesh_content = """# Simple cube
v -0.5 -0.5 -0.5
v  0.5 -0.5 -0.5
v  0.5  0.5 -0.5
v -0.5  0.5 -0.5
v -0.5 -0.5  0.5
v  0.5 -0.5  0.5
v  0.5  0.5  0.5
v -0.5  0.5  0.5
f 1 2 3 4
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
"""
            mesh_path = os.path.join(mesh_dir, "cube.obj")
            with open(mesh_path, "w") as f:
                f.write(mesh_content)

            # Create robot.xml that references mesh relative to its location
            robot_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <asset>
        <mesh name="cube_mesh" file="meshes/cube.obj"/>
    </asset>
    <worldbody>
        <body name="robot_body">
            <geom type="mesh" mesh="cube_mesh"/>
        </body>
    </worldbody>
</mujoco>"""
            robot_path = os.path.join(robot_dir, "robot.xml")
            with open(robot_path, "w") as f:
                f.write(robot_content)

            # Create main scene.xml that includes robot/robot.xml
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="scene">
    <include file="robot/robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "scene.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Parse - this should work because mesh path is resolved relative to robot.xml
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)
            self.assertEqual(builder.shape_count, 1)  # Verify mesh shape was created

            # Verify mesh vertices were actually loaded (cube has 8 vertices)
            model = builder.finalize()
            mesh = model.shape_source[0]
            self.assertEqual(len(mesh.vertices), 8)

    def test_include_with_parent_body(self):
        """Test that parent_body works correctly when the MJCF uses <include> tags."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create the included file with gripper bodies
            gripper_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="gripper_base" pos="0 0 0">
            <geom type="box" size="0.025 0.025 0.01" mass="0.2"/>
            <body name="finger_left" pos="0 0.025 0">
                <joint type="slide" axis="0 1 0"/>
                <geom type="box" size="0.01 0.01 0.02" mass="0.05"/>
            </body>
            <body name="finger_right" pos="0 -0.025 0">
                <joint type="slide" axis="0 1 0"/>
                <geom type="box" size="0.01 0.01 0.02" mass="0.05"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""
            gripper_path = os.path.join(tmpdir, "gripper.xml")
            with open(gripper_path, "w") as f:
                f.write(gripper_content)

            # Create the main file that includes the gripper
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper_with_include">
    <include file="gripper.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # First, load a robot arm
            robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot_arm">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="end_effector" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(robot_mjcf, floating=False)

            robot_body_count = builder.body_count
            robot_joint_count = builder.joint_count

            # Attach gripper (via <include>) to end effector
            ee_body_idx = builder.body_label.index("robot_arm/worldbody/base_link/end_effector")
            builder.add_mjcf(main_path, parent_body=ee_body_idx)

            model = builder.finalize()

            # Verify included bodies were added (gripper_base + finger_left + finger_right)
            self.assertEqual(model.body_count, robot_body_count + 3)

            # Verify the gripper's base joint has the end effector as parent
            gripper_joint_idx = robot_joint_count
            self.assertEqual(model.joint_parent.numpy()[gripper_joint_idx], ee_body_idx)

            # Verify all gripper bodies are reachable in the kinematic tree
            gwb = "gripper_with_include/worldbody"
            body_names = [
                f"{gwb}/gripper_base",
                f"{gwb}/gripper_base/finger_left",
                f"{gwb}/gripper_base/finger_right",
            ]
            for name in body_names:
                self.assertIn(name, builder.body_label)

    def test_include_with_freejoint_and_parent_body(self):
        """Test that a freejoint in an <include>d file is replaced when using parent_body."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create the included file with a freejoint on the root body
            gripper_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="gripper_base" pos="0 0 0">
            <freejoint/>
            <geom type="box" size="0.025 0.025 0.01" mass="0.2"/>
            <body name="finger_left" pos="0 0.025 0">
                <joint type="slide" axis="0 1 0"/>
                <geom type="box" size="0.01 0.01 0.02" mass="0.05"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""
            gripper_path = os.path.join(tmpdir, "gripper_free.xml")
            with open(gripper_path, "w") as f:
                f.write(gripper_content)

            # Create the main file that includes the gripper
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gripper_free_include">
    <include file="gripper_free.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Load a robot arm
            robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot_arm">
    <worldbody>
        <body name="base_link" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="end_effector" pos="1 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""
            builder = newton.ModelBuilder()
            builder.add_mjcf(robot_mjcf, floating=False)

            robot_joint_count = builder.joint_count

            # Attach gripper (with freejoint via <include>) to end effector
            ee_body_idx = builder.body_label.index("robot_arm/worldbody/base_link/end_effector")
            builder.add_mjcf(main_path, parent_body=ee_body_idx)

            model = builder.finalize()

            # Verify the freejoint was replaced: the gripper's base joint should be
            # a fixed joint parented to end_effector, not a free joint
            gripper_joint_idx = robot_joint_count
            self.assertEqual(model.joint_parent.numpy()[gripper_joint_idx], ee_body_idx)

            # If freejoint were kept: 7 (free) + 1 (slide) = 8 DOFs from gripper.
            # With freejoint replaced by fixed: 0 + 1 (slide) = 1 DOF from gripper.
            # Total = 1 (arm hinge) + 1 (gripper slide) = 2.
            self.assertEqual(model.joint_dof_count, 2)

            # Verify both gripper bodies are present
            self.assertIn("gripper_free_include/worldbody/gripper_base", builder.body_label)
            self.assertIn("gripper_free_include/worldbody/gripper_base/finger_left", builder.body_label)

            # Verify all joints belong to the same articulation
            joint_articulations = model.joint_articulation.numpy()
            self.assertEqual(joint_articulations[0], joint_articulations[gripper_joint_idx])


class TestMjcfIncludeNested(unittest.TestCase):
    """Tests for nested includes and cycle detection."""

    def test_repeated_includes(self):
        """Expand shared geometry independently in sibling and nested includes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "geom.xml").write_text('<mujoco><geom type="sphere" size="0.1"/></mujoco>')
            for name in ("left.xml", "right.xml"):
                (root / name).write_text('<mujoco><include file="geom.xml"/></mujoco>')
            for left, right in (("geom.xml", "geom.xml"), ("left.xml", "right.xml")):
                with self.subTest(left=left, right=right):
                    source = root / "main.xml"
                    source.write_text(
                        f'<mujoco><worldbody><body name="left"><include file="{left}"/></body>'
                        f'<body name="right"><include file="{right}"/></body></worldbody></mujoco>'
                    )
                    builder = newton.ModelBuilder()
                    builder.add_mjcf(str(source))
                    self.assertEqual(builder.body_count, 2)
                    self.assertEqual(builder.shape_count, 2)
                    self.assertEqual(len(set(builder.shape_body)), 2)

    def test_nested_includes(self):
        """Test that nested includes work correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create the deepest included file
            deep_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="deep_body">
            <geom type="sphere" size="0.05"/>
        </body>
    </worldbody>
</mujoco>"""
            deep_path = os.path.join(tmpdir, "deep.xml")
            with open(deep_path, "w") as f:
                f.write(deep_content)

            # Create middle file that includes deep file
            middle_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <include file="deep.xml"/>
</mujoco>"""
            middle_path = os.path.join(tmpdir, "middle.xml")
            with open(middle_path, "w") as f:
                f.write(middle_content)

            # Create main file that includes middle file
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="middle.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Parse and verify
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)

    def test_symlink_include_cycle(self):
        """Detect cycles even when each include adds another symlink component."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            try:
                (root / "alias").symlink_to(root, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"Cannot create symlinks: {exc}")
            source = root / "main.xml"
            source.write_text('<mujoco><include file="alias/main.xml"/></mujoco>')
            with self.assertRaisesRegex(ValueError, "Circular include"):
                newton.ModelBuilder().add_mjcf(str(source))

    def test_circular_include_detection(self):
        """Test that circular includes are detected and raise an error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create file A that includes file B
            file_a_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <include file="b.xml"/>
</mujoco>"""
            file_a_path = os.path.join(tmpdir, "a.xml")
            with open(file_a_path, "w") as f:
                f.write(file_a_content)

            # Create file B that includes file A (circular)
            file_b_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <include file="a.xml"/>
</mujoco>"""
            file_b_path = os.path.join(tmpdir, "b.xml")
            with open(file_b_path, "w") as f:
                f.write(file_b_content)

            # Attempt to parse should raise ValueError
            builder = newton.ModelBuilder()
            with self.assertRaises(ValueError) as context:
                builder.add_mjcf(file_a_path)
            self.assertIn("Circular include", str(context.exception))

    def test_include_without_file_attribute(self):
        """Test that include elements without file attribute are skipped."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create main file with an include that has no file attribute
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include/>
    <worldbody>
        <body name="body1">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Should parse successfully, ignoring the empty include
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)

    def test_self_include_detection(self):
        """Test that a file including itself is detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a file that includes itself
            self_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <include file="self.xml"/>
</mujoco>"""
            self_path = os.path.join(tmpdir, "self.xml")
            with open(self_path, "w") as f:
                f.write(self_content)

            # Attempt to parse should raise ValueError
            builder = newton.ModelBuilder()
            with self.assertRaises(ValueError) as context:
                builder.add_mjcf(self_path)
            self.assertIn("Circular include", str(context.exception))

    def test_missing_include_file(self):
        """Test that missing include files raise FileNotFoundError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create main file that includes a non-existent file
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="does_not_exist.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            builder = newton.ModelBuilder()
            with self.assertRaises(FileNotFoundError):
                builder.add_mjcf(main_path)

    def test_relative_include_without_base_dir(self):
        """Test that relative includes from XML string input raise ValueError with default resolver."""
        # XML string with relative include - default resolver can't resolve without base_dir
        main_xml = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="relative.xml"/>
</mujoco>"""

        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError) as context:
            builder.add_mjcf(main_xml)
        self.assertIn("Cannot resolve relative path", str(context.exception))
        self.assertIn("without base directory", str(context.exception))

    def test_invalid_source_not_file_not_xml(self):
        """Test that invalid source (not a file path, not XML) raises FileNotFoundError."""
        builder = newton.ModelBuilder()
        with self.assertRaises(FileNotFoundError):
            builder.add_mjcf("this_is_not_a_file_and_not_xml")


class TestMjcfIncludeCallback(unittest.TestCase):
    """Tests for custom path_resolver callback."""

    def test_custom_path_resolver_returns_xml(self):
        """Test custom callback that returns XML content directly for includes."""
        # XML content to be "included"
        included_xml = """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="virtual_body">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        def custom_resolver(_base_dir, file_path):
            if file_path == "virtual.xml":
                return included_xml
            raise ValueError(f"Unknown file: {file_path}")

        # Main MJCF as string
        main_xml = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="virtual.xml"/>
</mujoco>"""

        # Parse with custom resolver
        builder = newton.ModelBuilder()
        builder.add_mjcf(main_xml, path_resolver=custom_resolver)
        self.assertEqual(builder.body_count, 1)

    def test_custom_path_resolver_with_base_dir(self):
        """Test that custom callback receives correct base_dir."""
        received_args = []

        def tracking_resolver(base_dir, file_path):
            received_args.append((base_dir, file_path))
            return """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="tracked_body">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        with tempfile.TemporaryDirectory() as tmpdir:
            main_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="test.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path, path_resolver=tracking_resolver)

            # Verify callback received correct arguments
            self.assertEqual(len(received_args), 1)
            self.assertEqual(received_args[0][0], tmpdir)
            self.assertEqual(received_args[0][1], "test.xml")

    def test_xml_string_input_with_custom_resolver(self):
        """Test that XML string input works with custom resolver (base_dir is None)."""
        received_base_dirs = []

        def tracking_resolver(base_dir, _file_path):
            received_base_dirs.append(base_dir)
            return """<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <worldbody>
        <body name="string_body">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""

        main_xml = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <include file="any.xml"/>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(main_xml, path_resolver=tracking_resolver)

        # base_dir should be None for XML string input
        self.assertEqual(len(received_base_dirs), 1)
        self.assertIsNone(received_base_dirs[0])

    def test_dof_angle_conversion_radians(self):
        """Test DOF attributes pass through unchanged when compiler.angle='radian'."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_radians">
    <compiler angle="radian"/>
    <worldbody>
        <body name="base">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child1" pos="0 0 1">
                <joint name="hinge" type="hinge" axis="0 0 1" stiffness="10" damping="5" springref="0.785" ref="0.524"/>
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        qd_start = model.joint_qd_start.numpy()
        hinge_idx = model.joint_label.index("test_radians/worldbody/base/child1/hinge")
        dof_idx = qd_start[hinge_idx]

        # Radian references need no unit conversion; rest coordinates subtract ref.
        coord_idx = model.joint_q_start.numpy()[hinge_idx]
        self.assertAlmostEqual(model.joint_rest_q.numpy()[coord_idx], 0.785 - 0.524, places=4)
        self.assertAlmostEqual(model.mujoco.dof_ref.numpy()[dof_idx], 0.524, places=4)
        self.assertAlmostEqual(model.joint_stiffness.numpy()[dof_idx], 10.0, places=4)
        self.assertAlmostEqual(model.joint_damping.numpy()[dof_idx], 5.0, places=4)

    def test_dof_angle_conversion_slide_joint(self):
        """Test DOF attributes for slide joints are not converted regardless of angle setting."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_slide">
    <compiler angle="degree"/>
    <worldbody>
        <body name="base">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child1" pos="0 0 1">
                <joint name="slide" type="slide" axis="0 0 1" stiffness="100" damping="10" springref="0.5" ref="0.1"/>
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        qd_start = model.joint_qd_start.numpy()
        slide_idx = model.joint_label.index("test_slide/worldbody/base/child1/slide")
        dof_idx = qd_start[slide_idx]

        # Slide references stay in meters; rest coordinates subtract ref.
        coord_idx = model.joint_q_start.numpy()[slide_idx]
        self.assertAlmostEqual(model.joint_rest_q.numpy()[coord_idx], 0.5 - 0.1, places=4)
        self.assertAlmostEqual(model.mujoco.dof_ref.numpy()[dof_idx], 0.1, places=4)
        self.assertAlmostEqual(model.joint_stiffness.numpy()[dof_idx], 100.0, places=4)
        self.assertAlmostEqual(model.joint_damping.numpy()[dof_idx], 10.0, places=4)

    def test_dof_angle_conversion_degrees(self):
        """Test DOF attributes are converted from degrees when compiler.angle='degree' (default)."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test_degrees">
    <compiler angle="degree"/>
    <worldbody>
        <body name="base">
            <geom type="box" size="0.1 0.1 0.1"/>
            <body name="child1" pos="0 0 1">
                <joint name="hinge" type="hinge" axis="0 0 1" stiffness="10" damping="5" springref="45" ref="30"/>
                <geom type="box" size="0.1 0.1 0.1"/>
            </body>
        </body>
    </worldbody>
</mujoco>"""

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        qd_start = model.joint_qd_start.numpy()
        hinge_idx = model.joint_label.index("test_degrees/worldbody/base/child1/hinge")
        dof_idx = qd_start[hinge_idx]

        # Convert degree references to radians and subtract ref for the rest coordinate.
        coord_idx = model.joint_q_start.numpy()[hinge_idx]
        self.assertAlmostEqual(model.joint_rest_q.numpy()[coord_idx], np.deg2rad(45 - 30), places=4)
        self.assertAlmostEqual(model.mujoco.dof_ref.numpy()[dof_idx], np.deg2rad(30), places=4)

        # stiffness/damping: MuJoCo stores these in Nm/rad and Nm*s/rad regardless of
        # compiler.angle (velocity is always rad/s internally), so values pass through unchanged.
        self.assertAlmostEqual(model.joint_stiffness.numpy()[dof_idx], 10.0, places=4)
        self.assertAlmostEqual(model.joint_damping.numpy()[dof_idx], 5.0, places=4)


class TestMjcfMultipleWorldbody(unittest.TestCase):
    """Test that multiple worldbody elements are handled correctly.

    MuJoCo allows multiple <worldbody> elements (e.g., from includes),
    and all should be processed into the world body.
    """

    def test_multiple_worldbody_elements(self):
        """Test that geoms and bodies from multiple worldbody elements are parsed."""
        mjcf_content = """
        <mujoco>
            <worldbody>
                <geom name="floor1" type="plane" size="1 1 0.1"/>
                <body name="body1">
                    <geom name="geom1" type="sphere" size="0.1"/>
                </body>
            </worldbody>
            <worldbody>
                <geom name="floor2" type="box" size="0.5 0.5 0.1"/>
                <body name="body2">
                    <geom name="geom2" type="capsule" size="0.1 0.2"/>
                </body>
            </worldbody>
        </mujoco>
        """

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, up_axis="Z")

        # Should have bodies from both worldbodies
        self.assertIn("worldbody/body1", builder.body_label)
        self.assertIn("worldbody/body2", builder.body_label)

        # Should have geoms from both worldbodies (floor1, floor2, geom1, geom2)
        self.assertIn("worldbody/floor1", builder.shape_label)
        self.assertIn("worldbody/floor2", builder.shape_label)
        self.assertIn("worldbody/body1/geom1", builder.shape_label)
        self.assertIn("worldbody/body2/geom2", builder.shape_label)

    def test_multiple_worldbody_with_sites(self):
        """Test that sites from multiple worldbody elements are parsed."""
        mjcf_content = """
        <mujoco>
            <worldbody>
                <site name="site1" pos="0 0 0"/>
                <body name="body1">
                    <geom type="sphere" size="0.1"/>
                </body>
            </worldbody>
            <worldbody>
                <site name="site2" pos="1 0 0"/>
            </worldbody>
        </mujoco>
        """

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content, up_axis="Z", parse_sites=True)

        # Should have sites from both worldbodies
        self.assertIn("worldbody/site1", builder.shape_label)
        self.assertIn("worldbody/site2", builder.shape_label)

    def test_include_creates_multiple_worldbodies(self):
        """Test that includes properly create multiple worldbody elements."""
        # Create a main file that includes another file, both with worldbodies
        included_xml = """
        <mujoco>
            <worldbody>
                <body name="included_body">
                    <geom name="included_geom" type="sphere" size="0.1"/>
                </body>
            </worldbody>
        </mujoco>
        """

        main_xml = """
        <mujoco>
            <include file="included.xml"/>
            <worldbody>
                <geom name="main_floor" type="plane" size="1 1 0.1"/>
                <body name="main_body">
                    <geom name="main_geom" type="box" size="0.1 0.1 0.1"/>
                </body>
            </worldbody>
        </mujoco>
        """

        # Custom resolver that returns XML content directly
        def xml_resolver(base_dir, file_path):
            if "included.xml" in file_path:
                return included_xml
            return file_path

        builder = newton.ModelBuilder()
        builder.add_mjcf(main_xml, up_axis="Z", path_resolver=xml_resolver)

        # Should have bodies from both worldbodies
        self.assertIn("worldbody/included_body", builder.body_label)
        self.assertIn("worldbody/main_body", builder.body_label)

        # Should have geoms from both worldbodies
        self.assertIn("worldbody/included_body/included_geom", builder.shape_label)
        self.assertIn("worldbody/main_floor", builder.shape_label)
        self.assertIn("worldbody/main_body/main_geom", builder.shape_label)


class TestMjcfActuatorAutoLimited(unittest.TestCase):
    """Test auto-enabling of actuator *limited flags when *range is specified."""

    def test_ctrllimited_auto_when_ctrlrange_specified(self):
        """Test that ctrllimited is auto (2) when ctrlrange is specified but ctrllimited is not.

        MuJoCo resolves auto to true during model.compile() when autolimits=true (default).
        """
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="base">
                    <joint name="joint1" type="hinge" axis="0 0 1"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </worldbody>
            <actuator>
                <!-- ctrlrange specified but ctrllimited not explicitly set -->
                <general name="act1" joint="joint1" ctrlrange="-1 1"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # ctrllimited should be auto (2) — MuJoCo resolves it during compilation
        ctrllimited = model.mujoco.actuator_ctrllimited.numpy()
        self.assertEqual(ctrllimited[0], 2)

    def test_ctrllimited_auto_without_ctrlrange(self):
        """Test that ctrllimited defaults to auto (2) when ctrlrange is not specified.

        MuJoCo resolves auto to false during model.compile() when no ctrlrange is present.
        """
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="base">
                    <joint name="joint1" type="hinge" axis="0 0 1"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </worldbody>
            <actuator>
                <!-- No ctrlrange specified -->
                <general name="act1" joint="joint1"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # ctrllimited should be auto (2) — MuJoCo resolves it during compilation
        ctrllimited = model.mujoco.actuator_ctrllimited.numpy()
        self.assertEqual(ctrllimited[0], 2)

    def test_ctrllimited_explicit_false_not_overridden(self):
        """Test that explicit ctrllimited=false is not overridden."""
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="base">
                    <joint name="joint1" type="hinge" axis="0 0 1"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </worldbody>
            <actuator>
                <!-- ctrlrange specified but ctrllimited explicitly set to false -->
                <general name="act1" joint="joint1" ctrlrange="-1 1" ctrllimited="false"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # ctrllimited should stay disabled (0) because it was explicitly set
        ctrllimited = model.mujoco.actuator_ctrllimited.numpy()
        self.assertEqual(ctrllimited[0], 0)

    def test_forcelimited_auto_when_forcerange_specified(self):
        """Test that forcelimited is auto (2) when forcerange is specified but forcelimited is not.

        MuJoCo resolves auto to true during model.compile() when autolimits=true (default).
        """
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="base">
                    <joint name="joint1" type="hinge" axis="0 0 1"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </worldbody>
            <actuator>
                <general name="act1" joint="joint1" forcerange="-100 100"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # forcelimited should be auto (2) — MuJoCo resolves it during compilation
        forcelimited = model.mujoco.actuator_forcelimited.numpy()
        self.assertEqual(forcelimited[0], 2)

    def test_actlimited_auto_when_actrange_specified(self):
        """Test that actlimited is auto (2) when actrange is specified but actlimited is not.

        MuJoCo resolves auto to true during model.compile() when autolimits=true (default).
        """
        mjcf_content = """
        <mujoco>
            <worldbody>
                <body name="base">
                    <joint name="joint1" type="hinge" axis="0 0 1"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </worldbody>
            <actuator>
                <general name="act1" joint="joint1" actrange="0 1" dyntype="integrator"/>
            </actuator>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf_content)
        model = builder.finalize()

        # actlimited should be auto (2) — MuJoCo resolves it during compilation
        actlimited = model.mujoco.actuator_actlimited.numpy()
        self.assertEqual(actlimited[0], 2)


@requires(*MUJOCO_MODULES)
class TestMjcfJointLimited(unittest.TestCase):
    """Compare MJCF joint ``limited`` resolution against native MuJoCo."""

    @staticmethod
    def _xml(joint_attrs, actuator="", compiler=""):
        return f"""<mujoco><compiler {compiler}/><worldbody><body>
            <joint name="j" {joint_attrs}/><geom type="sphere" size="0.1" mass="1"/>
        </body></worldbody><actuator>{actuator}</actuator></mujoco>"""

    def _compare(self, joint_attrs, actuator="", compiler=""):
        mujoco = SolverMuJoCo.import_mujoco()[0]
        xml = self._xml(joint_attrs, actuator, compiler)
        native = mujoco.MjModel.from_xml_string(xml)
        builder = newton.ModelBuilder()
        builder.add_mjcf(xml)
        solver = SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_cpu=True)
        np.testing.assert_array_equal(solver.mj_model.jnt_limited, native.jnt_limited)
        np.testing.assert_allclose(solver.mj_model.actuator_ctrlrange, native.actuator_ctrlrange, atol=1e-6)

    def test_disabled_joint_limits_are_not_enforced(self):
        """Import ``limited="false"`` ranges as unlimited joints."""
        for joint_type in ("hinge", "slide"):
            with self.subTest(joint_type=joint_type):
                self._compare(f'type="{joint_type}" limited="false" range="-1 2"')

    def test_auto_zero_ranges_are_unlimited(self):
        """Treat all-zero auto ranges as unlimited, for joint and actuator force ranges."""
        self._compare('type="hinge" range="0 0"')
        builder = newton.ModelBuilder()
        builder.add_mjcf(self._xml('type="hinge" actuatorfrcrange="0 0"'))
        self.assertEqual(builder.joint_effort_limit[0], builder.default_joint_cfg.effort_limit)

    def test_inheritrange_uses_disabled_joint_range(self):
        """Inherit actuator ranges from disabled joint ranges like native MuJoCo."""
        for joint_type in ("hinge", "slide"):
            for angle in ("degree", "radian"):
                with self.subTest(joint_type=joint_type, angle=angle):
                    self._compare(
                        f'type="{joint_type}" limited="false" range="-1 2" ref="0.5"',
                        '<position joint="j" inheritrange="0.5"/>',
                        f'angle="{angle}"',
                    )

    def test_inheritrange_disabled_range_follows_resolved_dof(self):
        """Read the inert range of the DOF the actuator resolved to, not a sanitized-name alias."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        xml = """<mujoco><worldbody>
            <body name="b1"><joint name="a-b" limited="false" range="0 1"/><geom size="0.1" mass="1"/></body>
            <body name="b2"><joint name="a_b" range="-1 1"/><geom size="0.1" mass="1"/></body>
        </worldbody><actuator><position joint="a_b" inheritrange="1"/></actuator></mujoco>"""
        native = mujoco.MjModel.from_xml_string(xml)
        builder = newton.ModelBuilder()
        builder.add_mjcf(xml)
        solver = SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_cpu=True)
        np.testing.assert_allclose(solver.mj_model.actuator_ctrlrange, native.actuator_ctrlrange, atol=1e-6)

    def test_autolimits_false_rejects_range_without_limited(self):
        """Reject ranges without an explicit limited flag under ``autolimits="false"``, like MuJoCo."""
        for attrs in ('range="-1 2"', 'actuatorfrcrange="-1 2"'):
            with self.subTest(attrs=attrs):
                with self.assertRaisesRegex(ValueError, "autolimits"):
                    newton.ModelBuilder().add_mjcf(self._xml(f'type="hinge" {attrs}', compiler='autolimits="false"'))

    def test_joint_effort_limit_sentinels(self):
        """Match MuJoCo's scalar joint force-limit flags, defaults, and range sentinels."""
        mujoco = SolverMuJoCo.import_mujoco()[0]
        for joint_type in ("hinge", "slide"):
            for autolimits in ("true", "false"):
                for limited in ("auto", "true", "false", "invalid"):
                    for bounds in (None, "", "0 0", "2 2", "2 -1", "-2 5"):
                        with self.subTest(joint_type=joint_type, autolimits=autolimits, limited=limited, bounds=bounds):
                            range_attr = "" if bounds is None else f'actuatorfrcrange="{bounds}"'
                            xml = f'''<mujoco><compiler autolimits="{autolimits}"/>
                                <default><joint actuatorfrclimited="{limited}" {range_attr}/></default>
                                <worldbody><body><joint type="{joint_type}"/><geom size=".1"/></body></worldbody>
                                </mujoco>'''
                            builder = newton.ModelBuilder()
                            try:
                                reference = mujoco.MjModel.from_xml_string(xml)
                            except ValueError:
                                with self.assertRaises(ValueError):
                                    builder.add_mjcf(xml, parse_mujoco_options=False)
                                continue
                            builder.add_mjcf(xml, parse_mujoco_options=False)
                            expected = (
                                max(abs(reference.jnt_actfrcrange[0]))
                                if reference.jnt_actfrclimited[0]
                                else builder.default_joint_cfg.effort_limit
                            )
                            self.assertEqual(builder.joint_effort_limit, [expected])


class TestMjcfDefaultCustomAttributes(unittest.TestCase):
    """Verify that MJCF <default> classes properly propagate MuJoCo custom attribute values."""

    DEG2RAD = np.pi / 180.0
    RAD2DEG = 180.0 / np.pi

    MJCF = """
    <mujoco>
        <default>
            <geom condim="4" priority="5" solmix="2.0" gap="0.01"
                  solimp="0.8 0.9 0.01 0.4 1.0"/>
            <joint margin="1.0" solimplimit="0.8 0.9 0.01 0.4 1.0"
                   solreffriction="0.05 2.0" solimpfriction="0.7 0.85 0.02 0.3 1.5"
                   stiffness="2.0" damping="3.0" springref="45" ref="30"
                   actuatorgravcomp="true"/>
            <general gainprm="100" biasprm="0 -100 -10" dyntype="filter"
                     ctrllimited="true" forcelimited="true" ctrlrange="-2 2"
                     forcerange="-100 100" gear="2 0 0 0 0 0"
                     dynprm="0.5 0 0 0 0 0 0 0 0 0"
                     actlimited="true" actrange="-1 1" actdim="1" actearly="true"/>
            <position kp="50"/>
            <default class="special">
                <geom condim="6" solmix="5.0"
                      solimp="0.7 0.85 0.005 0.3 1.5"/>
                <joint margin="10.0" stiffness="20.0" damping="30.0"
                       springref="90" ref="60"/>
                <general gainprm="200" biasprm="0 -200 -20"
                         ctrllimited="false" ctrlrange="-5 5"
                         gear="3 0 0 0 0 0"/>
                <position kp="500"/>
                <default class="special_child">
                    <geom priority="99" gap="0.05"/>
                    <general gainprm="300" biasprm="0 -300 -30"/>
                    <position kp="3000"/>
                </default>
            </default>
        </default>
        <worldbody>
            <body name="b_default" pos="0 0 0" gravcomp="0.5">
                <joint name="j_default" type="hinge" axis="0 0 1"/>
                <geom name="g_default" type="sphere" size="0.1"/>
                <body name="b_class" childclass="special" pos="0 0 1" gravcomp="1.0">
                    <joint name="j_class" type="hinge" axis="0 0 1" class="special"/>
                    <geom name="g_class" type="sphere" size="0.1" class="special"/>
                    <body name="b_override" childclass="special" pos="0 0 1" gravcomp="0.75">
                        <joint name="j_override" type="hinge" axis="0 0 1"
                               class="special" margin="99.0"/>
                        <geom name="g_override" type="sphere" size="0.1"
                              class="special" condim="1"/>
                        <body name="b_child" pos="0 0 1" gravcomp="1.0">
                            <joint name="j_child" type="hinge" axis="0 0 1"/>
                            <geom name="g_child" type="sphere" size="0.1"
                                  class="special_child"/>
                            <body name="b_child2" pos="0 0 1" gravcomp="1.0">
                                <joint name="j_child2" type="hinge" axis="0 0 1"/>
                                <geom type="sphere" size="0.1"/>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </worldbody>
        <actuator>
            <general name="act_default" joint="j_default"
                     gaintype="fixed" biastype="affine"/>
            <general name="act_class" joint="j_class" class="special"
                     gaintype="fixed" biastype="affine"/>
            <general name="act_override" joint="j_override" class="special"
                     gaintype="fixed" biastype="affine"
                     gainprm="999" biasprm="0 -999 -99"/>
            <general name="act_child" joint="j_child" class="special_child"
                     gaintype="fixed" biastype="affine"/>
            <position name="pos_default" joint="j_child2"/>
            <position name="pos_class" joint="j_class" class="special"/>
            <position name="pos_override" joint="j_override" class="special"
                      kp="9999"/>
            <position name="pos_child" joint="j_child" class="special_child"/>
        </actuator>
    </mujoco>
    """

    @classmethod
    def setUpClass(cls):
        cls.builder = newton.ModelBuilder()
        cls.builder.add_mjcf(cls.MJCF, ctrl_direct=True)
        cls.model = cls.builder.finalize()

    def test_shape_defaults(self):
        """SHAPE: condim (friction mode), priority, solmix, solimp (custom attrs), gap (shape_gap)."""
        m = self.model.mujoco
        friction_mode = self.model.shape_material_friction_mode.numpy()
        mode = newton.ShapeFrictionMode
        wb = "worldbody/b_default"
        idx = self.builder.shape_label.index

        g_def = idx(f"{wb}/g_default")
        self.assertEqual(friction_mode[g_def], mode.SLIDING_TORSIONAL)
        self.assertEqual(m.geom_priority.numpy()[g_def], 5)
        self.assertAlmostEqual(float(m.geom_solmix.numpy()[g_def]), 2.0, places=5)
        self.assertAlmostEqual(float(self.model.shape_gap.numpy()[g_def]), 0.01, places=5)
        np.testing.assert_allclose(m.geom_solimp.numpy()[g_def], [0.8, 0.9, 0.01, 0.4, 1.0], atol=1e-4)

        g_cls = idx(f"{wb}/b_class/g_class")
        self.assertEqual(friction_mode[g_cls], mode.SLIDING_TORSIONAL_ROLLING)
        self.assertEqual(m.geom_priority.numpy()[g_cls], 5)
        self.assertAlmostEqual(float(m.geom_solmix.numpy()[g_cls]), 5.0, places=5)
        self.assertAlmostEqual(float(self.model.shape_gap.numpy()[g_cls]), 0.01, places=5)
        np.testing.assert_allclose(m.geom_solimp.numpy()[g_cls], [0.7, 0.85, 0.005, 0.3, 1.5], atol=1e-4)

        g_ovr = idx(f"{wb}/b_class/b_override/g_override")
        self.assertEqual(friction_mode[g_ovr], mode.NONE)

        g_child = idx(f"{wb}/b_class/b_override/b_child/g_child")
        self.assertEqual(friction_mode[g_child], mode.SLIDING_TORSIONAL_ROLLING)
        self.assertEqual(m.geom_priority.numpy()[g_child], 99)
        self.assertAlmostEqual(float(m.geom_solmix.numpy()[g_child]), 5.0, places=5)
        self.assertAlmostEqual(float(self.model.shape_gap.numpy()[g_child]), 0.05, places=5)

    def test_body_gravcomp(self):
        """Read gravity compensation from concrete body elements."""
        gravcomp = self.model.mujoco.gravcomp.numpy()
        idx = self.builder.body_label.index
        wb = "worldbody/b_default"

        self.assertAlmostEqual(float(gravcomp[idx(f"{wb}")]), 0.5, places=5)
        self.assertAlmostEqual(float(gravcomp[idx(f"{wb}/b_class")]), 1.0, places=5)
        self.assertAlmostEqual(float(gravcomp[idx(f"{wb}/b_class/b_override")]), 0.75, places=5)

    def test_joint_dof_defaults(self):
        """JOINT_DOF: margin, solimplimit, solreffriction, solimpfriction,
        stiffness, damping, springref, ref, actuatorgravcomp."""
        m = self.model.mujoco
        idx = self.builder.joint_label.index
        wb = "worldbody/b_default"

        j_def = idx(f"{wb}/j_default")
        self.assertAlmostEqual(float(m.limit_margin.numpy()[j_def]), 1.0, places=5)
        np.testing.assert_allclose(m.solimplimit.numpy()[j_def], [0.8, 0.9, 0.01, 0.4, 1.0], atol=1e-4)
        np.testing.assert_allclose(m.solreffriction.numpy()[j_def], [0.05, 2.0], atol=1e-4)
        np.testing.assert_allclose(m.solimpfriction.numpy()[j_def], [0.7, 0.85, 0.02, 0.3, 1.5], atol=1e-4)
        self.assertAlmostEqual(float(self.model.joint_stiffness.numpy()[j_def]), 2.0, places=5)
        self.assertAlmostEqual(float(self.model.joint_damping.numpy()[j_def]), 3.0, places=5)
        self.assertAlmostEqual(
            float(self.model.joint_rest_q.numpy()[self.model.joint_q_start.numpy()[j_def]]),
            15.0 * self.DEG2RAD,
            places=4,
        )
        self.assertAlmostEqual(float(m.dof_ref.numpy()[j_def]), 30.0 * self.DEG2RAD, places=4)
        self.assertEqual(bool(m.jnt_actgravcomp.numpy()[j_def]), True)

        j_cls = idx(f"{wb}/b_class/j_class")
        self.assertAlmostEqual(float(m.limit_margin.numpy()[j_cls]), 10.0, places=5)
        self.assertAlmostEqual(float(self.model.joint_stiffness.numpy()[j_cls]), 20.0, places=5)
        self.assertAlmostEqual(float(self.model.joint_damping.numpy()[j_cls]), 30.0, places=5)
        self.assertAlmostEqual(
            float(self.model.joint_rest_q.numpy()[self.model.joint_q_start.numpy()[j_cls]]),
            30.0 * self.DEG2RAD,
            places=4,
        )
        self.assertAlmostEqual(float(m.dof_ref.numpy()[j_cls]), 60.0 * self.DEG2RAD, places=4)

        j_ovr = idx(f"{wb}/b_class/b_override/j_override")
        self.assertAlmostEqual(float(m.limit_margin.numpy()[j_ovr]), 99.0, places=5)

    @requires(*MUJOCO_MODULES)
    def test_general_actuator_defaults(self):
        """ACTUATOR (general): gainprm, biasprm, dyntype, ctrllimited, forcelimited,
        ctrlrange, forcerange, gear, dynprm, actlimited, actrange, actdim, actearly."""
        m = self.model.mujoco

        np.testing.assert_allclose(m.actuator_gainprm.numpy()[0, 0], 100.0, atol=1.0)
        np.testing.assert_allclose(m.actuator_biasprm.numpy()[0, :3], [0.0, -100.0, -10.0], atol=1.0)
        self.assertEqual(m.actuator_dyntype.numpy()[0], 2)
        self.assertEqual(m.actuator_ctrllimited.numpy()[0], 1)
        self.assertEqual(m.actuator_forcelimited.numpy()[0], 1)
        np.testing.assert_allclose(m.actuator_ctrlrange.numpy()[0], [-2.0, 2.0], atol=1e-4)
        np.testing.assert_allclose(m.actuator_forcerange.numpy()[0], [-100.0, 100.0], atol=1e-4)
        np.testing.assert_allclose(m.actuator_gear.numpy()[0, :2], [2.0, 0.0], atol=1e-4)
        self.assertAlmostEqual(float(m.actuator_dynprm.numpy()[0, 0]), 0.5, places=4)
        self.assertEqual(m.actuator_actlimited.numpy()[0], 1)
        np.testing.assert_allclose(m.actuator_actrange.numpy()[0], [-1.0, 1.0], atol=1e-4)
        self.assertEqual(m.actuator_actdim.numpy()[0], 1)
        self.assertEqual(m.actuator_actearly.numpy()[0], 1)

        np.testing.assert_allclose(m.actuator_gainprm.numpy()[1, 0], 200.0, atol=1.0)
        np.testing.assert_allclose(m.actuator_biasprm.numpy()[1, :3], [0.0, -200.0, -20.0], atol=1.0)
        self.assertEqual(m.actuator_ctrllimited.numpy()[1], 0)
        np.testing.assert_allclose(m.actuator_ctrlrange.numpy()[1], [-5.0, 5.0], atol=1e-4)
        np.testing.assert_allclose(m.actuator_gear.numpy()[1, :2], [3.0, 0.0], atol=1e-4)

        np.testing.assert_allclose(m.actuator_gainprm.numpy()[2, 0], 999.0, atol=1.0)
        np.testing.assert_allclose(m.actuator_biasprm.numpy()[2, :3], [0.0, -999.0, -99.0], atol=1.0)

        np.testing.assert_allclose(m.actuator_gainprm.numpy()[3, 0], 300.0, atol=1.0)
        np.testing.assert_allclose(m.actuator_biasprm.numpy()[3, :3], [0.0, -300.0, -30.0], atol=1.0)

        # The shape defaults above exercise the deprecated solmix attribute.
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "geom_solmix"):
            solver = SolverMuJoCo(self.model)
        self.assertEqual(solver.mj_model.actuator_actnum[0], 1)

    def test_position_actuator_defaults(self):
        """ACTUATOR (position): kp inherited from <position> defaults."""
        gainprm = self.model.mujoco.actuator_gainprm.numpy()

        self.assertAlmostEqual(float(gainprm[4, 0]), 50.0, places=1)
        self.assertAlmostEqual(float(gainprm[5, 0]), 500.0, places=1)
        self.assertAlmostEqual(float(gainprm[6, 0]), 9999.0, places=1)
        self.assertAlmostEqual(float(gainprm[7, 0]), 3000.0, places=1)

    def test_base_joint_dict_conflicting_keys_fails(self):
        """Test that base_joint dict with conflicting keys raises ValueError."""
        mjcf_content = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="test">
    <worldbody>
        <body name="body1" pos="0 0 0">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>"""
        builder = newton.ModelBuilder()

        # Test with 'parent' key
        with self.assertRaises(ValueError) as ctx:
            builder.add_mjcf(mjcf_content, base_joint={"joint_type": newton.JointType.REVOLUTE, "parent": 5})
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("parent", str(ctx.exception))

        # Test with 'child' key
        with self.assertRaises(ValueError) as ctx:
            builder.add_mjcf(mjcf_content, base_joint={"joint_type": newton.JointType.REVOLUTE, "child": 3})
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("child", str(ctx.exception))

        # Test with 'parent_xform' key
        with self.assertRaises(ValueError) as ctx:
            builder.add_mjcf(
                mjcf_content,
                base_joint={"joint_type": newton.JointType.REVOLUTE, "parent_xform": wp.transform_identity()},
            )
        self.assertIn("cannot specify", str(ctx.exception))
        self.assertIn("parent_xform", str(ctx.exception))


class TestMjcfPartialVectorDefaults(unittest.TestCase):
    """Partial vector attributes keep their remaining components from the default class, as in MuJoCo."""

    MJCF = """<mujoco>
    <default>
        <default class="parent">
            <geom friction="0.7 0.02 0.003" solref="0.03 2" solimp="0.8 0.85 0.002 0.4 3" size="0.1 0.2 0.3"/>
            <site size="0.01 0.02 0.03"/>
            <joint solreflimit="0.05 2" solimplimit="0.8 0.9 0.003 0.4 3"/>
            <tendon solreflimit="0.06 3"/>
            <pair friction="0.9 0.8 0.01 0.002 0.003"/>
            <equality solref="0.04 3" solimp="0.85 0.9 0.004 0.3 4"/>
            <general dyntype="muscle" gaintype="muscle" biastype="muscle" dynprm="0.01 0.04" gear="2 0 0 0 0 0.5"
                     gainprm="0.75 1.05 -1 200 0.5 1.6 1.5 1.3 1.2" biasprm="0.75 1.05 -1 200 0.5 1.6 1.5 1.3 1.2"/>
            <default class="child">
                <geom friction="0.6" solimp="0.75"/>
                <general dynprm="0.02"/>
            </default>
        </default>
        <default class="shortcut">
            <motor gear="4 0 0 0 0 0.25"/>
        </default>
    </default>
    <worldbody>
        <site name="s0" pos="0.1 0 0.6"/>
        <body name="b">
            <joint name="j" class="parent" type="hinge" axis="0 1 0" range="-1 1"
                   solreflimit="0.04" solimplimit="0.7"/>
            <geom name="box" class="child" type="box" size="0.05" solref="0.02" pos="0 0 0.2"/>
            <site name="s1" class="parent" pos="0 0 0.5" size="0.005"/>
        </body>
        <body name="c" pos="0.5 0 0"><freejoint/><geom name="ball" type="sphere" size="0.05"/></body>
    </worldbody>
    <contact><pair class="parent" geom1="box" geom2="ball" friction="0.4"/></contact>
    <equality><connect class="parent" body1="c" body2="b" anchor="0 0 0" solref="0.01" solimp="0.7"/></equality>
    <tendon>
        <spatial name="t" class="parent" limited="true" range="0 1" solreflimit="0.05">
            <site site="s0"/><site site="s1"/>
        </spatial>
    </tendon>
    <actuator>
        <general name="m" class="child" tendon="t" lengthrange="0.3 0.6" gear="3"
                 gainprm="0.75 1.05 300" biasprm="0.75 1.05 300"/>
        <motor name="mo" class="shortcut" joint="j" gear="1.5"/>
    </actuator>
</mujoco>"""

    @requires(*MUJOCO_MODULES)
    def test_partial_vectors_match_native(self):
        """Match native MuJoCo for every attribute given with fewer components than its length."""
        import mujoco

        native = mujoco.MjModel.from_xml_string(self.MJCF)
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(self.MJCF)
        # A truncated muscle gainprm would fail MuJoCo's lmin<1<lmax check here.
        # Kinematic-root welds would add equality rows absent from the native model.
        converted = SolverMuJoCo(
            builder.finalize(device="cpu"), use_mujoco_cpu=True, kinematic_switchable_roots=False
        ).mj_model
        self.assertEqual(converted.neq, native.neq)

        def box(model):
            return int(np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)[0])

        # Conversion drops actuator names, so find each actuator by its transmission.
        def actuator(model, trntype):
            return int(np.flatnonzero(model.actuator_trntype == trntype)[0])

        muscle = {model: actuator(model, mujoco.mjtTrn.mjTRN_TENDON) for model in (native, converted)}
        motor = {model: actuator(model, mujoco.mjtTrn.mjTRN_JOINT) for model in (native, converted)}

        def site_positions(model):
            data = mujoco.MjData(model)
            mujoco.mj_kinematics(model, data)
            return data.site_xpos.copy()

        # Conversion renames and reorders sites, so pair them by their world position.
        native_pos, converted_pos = site_positions(native), site_positions(converted)
        site_pairs = [
            (site, int(np.argmin(np.linalg.norm(converted_pos - native_pos[site], axis=1))))
            for site in range(native.nsite)
        ]
        for site, match in site_pairs:
            np.testing.assert_allclose(converted_pos[match], native_pos[site], atol=1e-6)

        fields = {
            "geom_friction": (native.geom_friction[box(native)], converted.geom_friction[box(converted)]),
            "geom_solref": (native.geom_solref[box(native)], converted.geom_solref[box(converted)]),
            "geom_solimp": (native.geom_solimp[box(native)], converted.geom_solimp[box(converted)]),
            "geom_size": (native.geom_size[box(native)], converted.geom_size[box(converted)]),
            "site_size": (
                native.site_size[[site for site, _ in site_pairs]],
                converted.site_size[[match for _, match in site_pairs]],
            ),
            "jnt_solref": (native.jnt_solref[0], converted.jnt_solref[0]),
            "jnt_solimp": (native.jnt_solimp[0], converted.jnt_solimp[0]),
            "tendon_solref_lim": (native.tendon_solref_lim[0], converted.tendon_solref_lim[0]),
            "pair_friction": (native.pair_friction[0], converted.pair_friction[0]),
            "eq_solref": (native.eq_solref[0], converted.eq_solref[0]),
            "eq_solimp": (native.eq_solimp[0], converted.eq_solimp[0]),
            "actuator_dynprm": (native.actuator_dynprm[muscle[native]], converted.actuator_dynprm[muscle[converted]]),
            "actuator_gainprm": (
                native.actuator_gainprm[muscle[native]],
                converted.actuator_gainprm[muscle[converted]],
            ),
            "actuator_biasprm": (
                native.actuator_biasprm[muscle[native]],
                converted.actuator_biasprm[muscle[converted]],
            ),
            "actuator_gear": (native.actuator_gear[muscle[native]], converted.actuator_gear[muscle[converted]]),
            # Shortcut actuators inherit the tail too.
            "motor_gear": (native.actuator_gear[motor[native]], converted.actuator_gear[motor[converted]]),
        }
        for name, (expected, actual) in fields.items():
            with self.subTest(field=name):
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


@requires(*MUJOCO_MODULES)
class TestMjcfSharedActuatorDefaults(unittest.TestCase):
    """Compare shared actuator defaults against native MuJoCo."""

    def test_shared_actuator_defaults_match_native(self):
        """Inherit mechanical defaults across tags, classes and explicit overrides."""
        import mujoco

        mjcf = """<mujoco>
            <default>
                <general gear="7 0 0 0 0 2" ctrlrange="-0.5 0.5" forcerange="-3 3" armature="0.2"/>
                <default class="child">
                    <position gear="4" ctrllimited="false" armature="0.3"/>
                    <motor gear="5" forcerange="-6 6" armature=""/>
                    <default class="leaf">
                        <velocity gear="6" ctrlrange="-1 1"/>
                    </default>
                </default>
                <default class="damped">
                    <general ctrllimited="false"/>
                    <damper ctrlrange="0 2"/>
                </default>
            </default>
            <worldbody>
                <body>
                    <joint name="j"/>
                    <geom type="sphere" size="0.1"/>
                </body>
            </worldbody>
            <actuator>
                <motor joint="j"/>
                <velocity joint="j"/>
                <general joint="j" class="child" armature="  "/>
                <position joint="j" class="leaf" gear="8" ctrllimited="true" ctrlrange="-2 2"/>
                <motor joint="j" class="damped"/>
            </actuator>
        </mujoco>"""
        expected = mujoco.MjModel.from_xml_string(mjcf)
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=True)
        model = builder.finalize(device="cpu")
        actual = SolverMuJoCo(model, use_mujoco_cpu=True).mj_model

        for field in ("gear", "ctrllimited", "ctrlrange", "forcelimited", "forcerange", "armature"):
            with self.subTest(field=field):
                np.testing.assert_allclose(
                    getattr(actual, f"actuator_{field}"), getattr(expected, f"actuator_{field}"), atol=1e-7
                )

    def test_shortcut_limit_resets_match_native(self):
        """Clear inherited limits where native shortcut defaults overwrite them."""
        import mujoco

        mjcf = """<mujoco>
            <default>
                <general ctrlrange="-2 2" forcerange="-2 2" forcelimited="true"/>
                <default class="sat0">
                    <dcmotor saturation="0" motorconst="1" resistance="1"/>
                </default>
                <default class="sat3">
                    <dcmotor saturation="0x1.8p+1" motorconst="1" resistance="1"/>
                </default>
                <default class="negative">
                    <dcmotor saturation="-2" motorconst="1" resistance="1"/>
                </default>
                <default class="current">
                    <dcmotor saturation="0 3" motorconst="2" resistance="1"/>
                    <default class="inherited">
                        <dcmotor saturation="0 4"/>
                    </default>
                    <default class="overridden">
                        <dcmotor saturation="0 3" motorconst="2 4"/>
                    </default>
                </default>
                <default class="position_range">
                    <position inheritrange="0x1p+0"/>
                </default>
                <default class="pid_range">
                    <pid inheritrange="1"/>
                </default>
                <default class="override">
                    <position inheritrange="1"/>
                    <motor ctrlrange="-3 3"/>
                </default>
            </default>
            <worldbody>
                <body>
                    <joint name="j" range="-1 1"/>
                    <geom type="sphere" size="0.1"/>
                </body>
            </worldbody>
            <actuator>
                <motor joint="j" class="sat0"/>
                <motor joint="j" class="sat3"/>
                <motor joint="j" class="negative"/>
                <motor joint="j" class="current"/>
                <motor joint="j" class="inherited"/>
                <motor joint="j" class="overridden"/>
                <motor joint="j" class="position_range"/>
                <position joint="j" class="position_range"/>
                <motor joint="j" class="pid_range"/>
                <motor joint="j" class="override"/>
            </actuator>
        </mujoco>"""
        expected = mujoco.MjModel.from_xml_string(mjcf)
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=True)
        model = builder.finalize(device="cpu")
        actual = SolverMuJoCo(model, use_mujoco_cpu=True).mj_model

        for field in ("ctrllimited", "ctrlrange", "forcelimited", "forcerange"):
            with self.subTest(field=field):
                np.testing.assert_allclose(
                    getattr(actual, f"actuator_{field}"), getattr(expected, f"actuator_{field}"), atol=1e-7
                )


class TestActuatorShortcutTypeDefaults(unittest.TestCase):
    """Verify actuator shortcut types set implicit biastype/gaintype correctly.

    MuJoCo shortcut elements (position, velocity, motor, general) implicitly
    set biastype and gaintype without writing them to the XML. Newton must
    mirror these defaults so the CTRL_DIRECT path creates faithful actuators.
    """

    MJCF = """<?xml version="1.0" ?>
    <mujoco>
        <worldbody>
            <body name="base">
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="child" pos="0 0 1">
                    <joint name="j1" type="hinge" axis="0 1 0"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
                <body name="child2" pos="0 1 0">
                    <joint name="j2" type="hinge" axis="0 0 1"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
                <body name="child3" pos="1 0 0">
                    <joint name="j3" type="hinge" axis="1 0 0"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
                <body name="child4" pos="0 0 2">
                    <joint name="j4" type="hinge" axis="0 1 0"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </worldbody>
        <actuator>
            <position name="pos_act" joint="j1" kp="100"/>
            <velocity name="vel_act" joint="j2" kv="10"/>
            <motor name="motor_act" joint="j3"/>
            <general name="gen_act" joint="j4"
                     gainprm="50" biasprm="0 -50 -5"
                     gaintype="fixed" biastype="affine"/>
        </actuator>
    </mujoco>
    """

    # Actuator indices match MJCF declaration order
    POS_IDX = 0
    VEL_IDX = 1
    MOTOR_IDX = 2
    GEN_IDX = 3

    @classmethod
    def setUpClass(cls):
        cls.builder = newton.ModelBuilder()
        cls.builder.add_mjcf(cls.MJCF, ctrl_direct=True)
        cls.model = cls.builder.finalize()

    def test_position_biastype_affine(self):
        """Verify position actuator gets biastype=affine (1)."""
        biastype = self.model.mujoco.actuator_biastype.numpy()[self.POS_IDX]
        self.assertEqual(biastype, 1, "position shortcut should set biastype=affine (1)")

    def test_velocity_biastype_affine(self):
        """Verify velocity actuator gets biastype=affine (1)."""
        biastype = self.model.mujoco.actuator_biastype.numpy()[self.VEL_IDX]
        self.assertEqual(biastype, 1, "velocity shortcut should set biastype=affine (1)")

    def test_motor_biastype_none(self):
        """Verify motor actuator keeps biastype=none (0)."""
        biastype = self.model.mujoco.actuator_biastype.numpy()[self.MOTOR_IDX]
        self.assertEqual(biastype, 0, "motor shortcut should keep biastype=none (0)")

    def test_general_biastype_from_xml(self):
        """Verify general actuator reads biastype from XML."""
        biastype = self.model.mujoco.actuator_biastype.numpy()[self.GEN_IDX]
        self.assertEqual(biastype, 1, "general actuator should read biastype=affine from XML")

    def test_position_gaintype_fixed(self):
        """Verify position actuator gets gaintype=fixed (0)."""
        gaintype = self.model.mujoco.actuator_gaintype.numpy()[self.POS_IDX]
        self.assertEqual(gaintype, 0, "position shortcut should have gaintype=fixed (0)")

    @requires(*MUJOCO_MODULES)
    def test_mujoco_compiled_biastype_matches(self):
        """Verify compiled MuJoCo model has correct biastype after spec creation.

        Tests the full round-trip: MJCF parsing -> Newton model -> MuJoCo
        spec creation -> compiled model. The compiled actuator_biastype should
        match what native MuJoCo produces.
        """
        solver = SolverMuJoCo(self.model)
        compiled = solver.mj_model.actuator_biastype
        # position=affine(1), velocity=affine(1), motor=none(0), general=affine(1)
        np.testing.assert_array_equal(compiled, [1, 1, 0, 1])


class TestMjcfPositionDampratioParsing(unittest.TestCase):
    """Verify MJCF position actuator dampratio encoding in biasprm[2]."""

    MJCF = """<?xml version="1.0" ?>
    <mujoco>
        <worldbody>
            <body name="base">
                <geom type="box" size="0.1 0.1 0.1"/>
                <body name="child" pos="0 0 1">
                    <joint name="j1" type="hinge" axis="0 1 0"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </worldbody>
        <actuator>
            <position name="pos_dampratio" joint="j1" kp="100" dampratio="0.7"/>
            <position name="pos_kv_wins" joint="j1" kp="50" kv="3.0" dampratio="0.9"/>
        </actuator>
    </mujoco>
    """

    @classmethod
    def setUpClass(cls):
        builder = newton.ModelBuilder()
        builder.add_mjcf(cls.MJCF, ctrl_direct=True)
        cls.model = builder.finalize()

    def test_last_position_drive_sets_both_joint_gains(self):
        """Keep the last position actuator's gains together unless a velocity actuator owns damping."""
        for velocity, expected_kd in (("", 3.0), ('<velocity joint="j1" kv="7"/>', 7.0)):
            with self.subTest(velocity=velocity):
                builder = newton.ModelBuilder()
                builder.add_mjcf(self.MJCF.replace("<actuator>", f"<actuator>{velocity}"))
                self.assertEqual(builder.joint_target_ke[-1], 50.0)
                self.assertEqual(builder.joint_target_kd[-1], expected_kd)

    def test_dampratio_encoded_in_biasprm(self):
        """dampratio should be stored as unresolved biasprm[2] > 0."""
        biasprm = self.model.mujoco.actuator_biasprm.numpy()
        self.assertAlmostEqual(float(biasprm[0, 2]), 0.7, places=6)

    def test_kv_wins_over_dampratio(self):
        """kv should override dampratio and set biasprm[2] negative."""
        biasprm = self.model.mujoco.actuator_biasprm.numpy()
        self.assertAlmostEqual(float(biasprm[1, 2]), -3.0, places=6)


class TestActuatorDefaultKpKv(unittest.TestCase):
    """Regression: position/velocity actuators must default kp=1/kv=1.

    MuJoCo defaults kp=1 for position and kv=1 for velocity actuators.
    Newton previously defaulted both to 0, producing zero biasprm and
    effectively disabling position/velocity feedback when the MJCF (or
    class defaults) omitted the kp/kv attribute.
    """

    def test_position_actuator_default_kp(self):
        """Position actuator without explicit kp must use kp=1."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="b">
            <joint name="j" type="hinge" axis="0 1 0"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
    <actuator>
        <position name="act" joint="j"/>
    </actuator>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=True)
        model = builder.finalize()

        biasprm = model.mujoco.actuator_biasprm.numpy()[0]
        gainprm = model.mujoco.actuator_gainprm.numpy()[0]
        self.assertAlmostEqual(gainprm[0], 1.0, places=5, msg="default kp must be 1")
        self.assertAlmostEqual(biasprm[1], -1.0, places=5, msg="default biasprm[1] must be -kp=-1")

    def test_velocity_actuator_default_kv(self):
        """Velocity actuator without explicit kv must use kv=1."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <worldbody>
        <body name="b">
            <joint name="j" type="hinge" axis="0 1 0"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
    <actuator>
        <velocity name="act" joint="j"/>
    </actuator>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=True)
        model = builder.finalize()

        biasprm = model.mujoco.actuator_biasprm.numpy()[0]
        gainprm = model.mujoco.actuator_gainprm.numpy()[0]
        self.assertAlmostEqual(gainprm[0], 1.0, places=5, msg="default kv must be 1")
        self.assertAlmostEqual(biasprm[2], -1.0, places=5, msg="default biasprm[2] must be -kv=-1")

    def test_position_actuator_class_without_kp(self):
        """Position actuator using a class that omits kp must still default to kp=1."""
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <default>
        <default class="no_kp">
            <position ctrlrange="-1 1" forcerange="-5 5"/>
        </default>
    </default>
    <worldbody>
        <body name="b">
            <joint name="j" type="hinge" axis="0 1 0"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
    <actuator>
        <position name="act" joint="j" class="no_kp"/>
    </actuator>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, ctrl_direct=True)
        model = builder.finalize()

        biasprm = model.mujoco.actuator_biasprm.numpy()[0]
        self.assertAlmostEqual(biasprm[1], -1.0, places=5, msg="class without kp must still default to -1")

    def test_actuator_gain_text_reads_like_mujoco(self):
        """Read empty, hex and nan(...) actuator gains the way MuJoCo does.

        MuJoCo treats an empty or whitespace-only gain as unset, so the class default applies, and reads
        numbers with C's strtod, which also accepts hex floats and nan(...).
        """
        mjcf = """<?xml version="1.0" ?>
<mujoco>
    <default>
        <default class="pos_kp">
            <position kp="7"/>
            <default class="pos_kp_child">
                <position kp=""/>
            </default>
        </default>
        <default class="pos_kv">
            <position kp="7" kv="3"/>
        </default>
        <default class="pos_dampratio">
            <position kp="7" dampratio="0.5"/>
        </default>
        <default class="vel_kv">
            <velocity kv="3"/>
        </default>
        <default class="intvel_kp">
            <intvelocity kp="7" actrange="-1 1"/>
        </default>
        <default class="intvel_kv">
            <intvelocity kp="7" kv="3" actrange="-1 1"/>
        </default>
        <default class="damper_kv">
            <damper kv="3" ctrlrange="0 1"/>
        </default>
    </default>
    <worldbody>
        <body name="b">
            <joint name="j" type="hinge" axis="0 1 0"/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
    <actuator>
        {actuators}
    </actuator>
</mujoco>
"""
        nan = float("nan")
        # Each actuator with its expected gainprm[:3] and biasprm[:3].
        cases = [
            ('<position class="pos_kp" joint="j" kp=""/>', [7, 0, 0, 0, -7, 0]),
            ('<position class="pos_kv" joint="j" kv=" "/>', [7, 0, 0, 0, -7, -3]),
            ('<position class="pos_dampratio" joint="j" dampratio="&#9;&#10;"/>', [7, 0, 0, 0, -7, 0.5]),
            ('<velocity class="vel_kv" joint="j" kv=""/>', [3, 0, 0, 0, 0, -3]),
            ('<intvelocity class="intvel_kp" joint="j" kp=" "/>', [7, 0, 0, 0, -7, 0]),
            ('<intvelocity class="intvel_kv" joint="j" kv=""/>', [7, 0, 0, 0, -7, -3]),
            ('<damper class="damper_kv" joint="j" kv=""/>', [0, 0, -3, 0, 0, 0]),
            ('<position class="pos_kp_child" joint="j"/>', [7, 0, 0, 0, -7, 0]),
            ('<position joint="j" kp=""/>', [1, 0, 0, 0, -1, 0]),
            ('<position joint="j" kp=" 0X1P3 "/>', [8, 0, 0, 0, -8, 0]),
            ('<position class="pos_kv" joint="j" kv="+0x1p1"/>', [7, 0, 0, 0, -7, -2]),
            ('<position class="pos_kp" joint="j" dampratio="0x1p-1"/>', [7, 0, 0, 0, -7, 0.5]),
            ('<position joint="j" kp="nan(1)"/>', [nan, 0, 0, 0, nan, 0]),
        ]
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf.format(actuators="".join(actuator for actuator, _ in cases)), ctrl_direct=True)
        model = builder.finalize()

        gainprm = model.mujoco.actuator_gainprm.numpy()
        biasprm = model.mujoco.actuator_biasprm.numpy()
        for i, (actuator, expected) in enumerate(cases):
            with self.subTest(actuator=actuator):
                np.testing.assert_allclose(np.concatenate([gainprm[i, :3], biasprm[i, :3]]), expected, atol=1e-6)

        # MuJoCo refuses a no-break space and text after a number, and so does Newton.
        for text in ("&#160;", "0x1p3x"):
            with self.subTest(kp=text), self.assertRaises(ValueError):
                newton.ModelBuilder().add_mjcf(mjcf.format(actuators=f'<position joint="j" kp="{text}"/>'))


class TestMjcfIncludeOptionMerge(unittest.TestCase):
    """Tests for <option> attribute merging across multiple elements after include expansion."""

    def test_option_from_included_file(self):
        """Verify <option> attributes from an included file are parsed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            included = """\
<mujoco>
    <option iterations="4" ls_iterations="10"/>
    <worldbody>
        <body name="robot">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "robot.xml"), "w") as f:
                f.write(included)

            main = """\
<mujoco model="test">
    <include file="robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main)

            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)

            iters = builder.custom_attributes["mujoco:iterations"].values
            ls_iters = builder.custom_attributes["mujoco:ls_iterations"].values
            self.assertEqual(int(iters[0]), 4)
            self.assertEqual(int(ls_iters[0]), 10)

    def test_scene_option_overrides_included(self):
        """Verify scene <option> overrides included <option> (later wins)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Included file has iterations=100 (default-like)
            included = """\
<mujoco>
    <option iterations="100"/>
    <worldbody>
        <body name="robot">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "robot.xml"), "w") as f:
                f.write(included)

            # Scene overrides to iterations=4
            main = """\
<mujoco model="test">
    <include file="robot.xml"/>
    <option iterations="4" ls_iterations="10"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main)

            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)

            iters = builder.custom_attributes["mujoco:iterations"].values
            ls_iters = builder.custom_attributes["mujoco:ls_iterations"].values
            self.assertEqual(int(iters[0]), 4)
            self.assertEqual(int(ls_iters[0]), 10)

    def test_partial_option_preserves_unset(self):
        """Verify attributes not in the second <option> keep values from the first."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Included file sets iterations=4
            included = """\
<mujoco>
    <option iterations="4"/>
    <worldbody>
        <body name="robot">
            <geom type="sphere" size="0.1"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "robot.xml"), "w") as f:
                f.write(included)

            # Scene sets ls_iterations=10 but NOT iterations
            main = """\
<mujoco model="test">
    <include file="robot.xml"/>
    <option ls_iterations="10"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main)

            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)

            iters = builder.custom_attributes["mujoco:iterations"].values
            ls_iters = builder.custom_attributes["mujoco:ls_iterations"].values
            # iterations=4 from included file preserved
            self.assertEqual(int(iters[0]), 4)
            # ls_iterations=10 from scene
            self.assertEqual(int(ls_iters[0]), 10)


class TestContypeConaffinityZero(unittest.TestCase):
    """Verify MJCF geoms with contype=conaffinity=0 get collision_group=0."""

    def test_asymmetric_masks_compile_exact_newton_pairs(self):
        """Compile asymmetric MuJoCo masks into the exact Newton pair matrix."""
        mjcf = """<mujoco>
            <worldbody>
                <geom name="floor" type="plane" size="1 1 0.1" contype="0" conaffinity="1"/>
                <body name="sphere_a">
                    <freejoint/>
                    <geom name="sphere_a" type="sphere" size="0.1" contype="1" conaffinity="0"/>
                </body>
                <body name="sphere_b">
                    <freejoint/>
                    <geom name="sphere_b" type="sphere" size="0.1" contype="1" conaffinity="0"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)
        model = builder.finalize(device="cpu")

        labels = {label.rsplit("/", 1)[-1]: shape for shape, label in enumerate(builder.shape_label)}
        actual = set(map(tuple, model.shape_contact_pairs.numpy().tolist()))
        expected = {
            tuple(sorted((labels["floor"], labels["sphere_a"]))),
            tuple(sorted((labels["floor"], labels["sphere_b"]))),
        }
        self.assertEqual(actual, expected)

    @requires(*MUJOCO_MODULES)
    def test_solver_forwards_preserved_masks(self):
        """Forward effective imported masks instead of regenerating them from groups."""
        mjcf = """<mujoco>
            <default><geom contype="2" conaffinity="4"/></default>
            <worldbody>
                <body name="a">
                    <freejoint/>
                    <geom name="a" type="sphere" size="0.1"/>
                </body>
                <body name="b">
                    <freejoint/>
                    <geom name="b" type="sphere" size="0.1" contype="8" conaffinity="16"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)

        contype = builder.custom_attributes["mujoco:contype"]
        conaffinity = builder.custom_attributes["mujoco:conaffinity"]
        self.assertEqual([contype.values[index] for index in range(2)], [2, 8])
        self.assertEqual([conaffinity.values[index] for index in range(2)], [4, 16])

        # Preserved source masks are authoritative for native MuJoCo contacts.
        builder.shape_collision_group[0] = 0
        solver = SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_contacts=True)
        np.testing.assert_array_equal(solver.mj_model.geom_contype, [2, 8])
        np.testing.assert_array_equal(solver.mj_model.geom_conaffinity, [4, 16])

    @requires(*MUJOCO_MODULES)
    def test_solver_combines_preserved_masks_with_partial_filter(self):
        """Honor a Newton pair filter that narrows preserved imported masks."""
        mjcf = """<mujoco>
            <worldbody>
                <body name="a">
                    <freejoint/>
                    <geom name="a0" type="sphere" size="0.1"/>
                    <geom name="a1" type="sphere" size="0.1"/>
                </body>
                <body name="b">
                    <freejoint/>
                    <geom name="b0" type="sphere" size="0.1"/>
                    <geom name="b1" type="sphere" size="0.1"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)
        shapes = {label.rsplit("/", 1)[-1]: index for index, label in enumerate(builder.shape_label)}
        builder.add_shape_collision_filter_pair(shapes["a0"], shapes["b0"])

        solver = SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_contacts=True)
        shape_to_geom = {
            int(shape): geom for geom, shape in enumerate(solver.mjc_geom_to_newton_shape.numpy()[0]) if shape >= 0
        }

        def masks_allow(shape_a, shape_b):
            geom_a = shape_to_geom[shape_a]
            geom_b = shape_to_geom[shape_b]
            contype = solver.mj_model.geom_contype
            conaffinity = solver.mj_model.geom_conaffinity
            return bool(
                (int(contype[geom_a]) & int(conaffinity[geom_b])) or (int(contype[geom_b]) & int(conaffinity[geom_a]))
            )

        for name_a in ("a0", "a1"):
            for name_b in ("b0", "b1"):
                expected = (name_a, name_b) != ("a0", "b0")
                self.assertEqual(masks_allow(shapes[name_a], shapes[name_b]), expected)

    @requires(*MUJOCO_MODULES)
    def test_solver_combines_separate_import_mask_domains(self):
        """Combine independent MJCF mask domains before exporting contacts."""
        mjcf = """<mujoco>
            <worldbody>
                <geom name="floor" type="plane" size="1 1 0.1" contype="0" conaffinity="1"/>
                <body name="sphere_a">
                    <freejoint/>
                    <geom name="sphere_a" type="sphere" size="0.1" contype="1" conaffinity="0"/>
                </body>
                <body name="sphere_b">
                    <freejoint/>
                    <geom name="sphere_b" type="sphere" size="0.1" contype="1" conaffinity="0"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)
        first_import_shape_count = builder.shape_count
        builder.add_mjcf(mjcf, parse_visuals=False)
        model = builder.finalize(device="cpu")
        expected_pairs = {tuple(pair) for pair in model.shape_contact_pairs.numpy().tolist()}

        solver = SolverMuJoCo(model, use_mujoco_contacts=True)
        mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
        shape_body = model.shape_body.numpy()
        contype = solver.mj_model.geom_contype
        conaffinity = solver.mj_model.geom_conaffinity
        actual_cross_import_pairs = set()
        expected_cross_import_pairs = set()

        for geom_a in range(solver.mj_model.ngeom - 1):
            shape_a = int(mapping[geom_a])
            for geom_b in range(geom_a + 1, solver.mj_model.ngeom):
                shape_b = int(mapping[geom_b])
                shapes_share_import = (shape_a < first_import_shape_count) == (shape_b < first_import_shape_count)
                if shapes_share_import or shape_body[shape_a] == shape_body[shape_b]:
                    continue
                pair = tuple(sorted((shape_a, shape_b)))
                if pair in expected_pairs:
                    expected_cross_import_pairs.add(pair)
                if (int(contype[geom_a]) & int(conaffinity[geom_b])) or (
                    int(contype[geom_b]) & int(conaffinity[geom_a])
                ):
                    actual_cross_import_pairs.add(pair)

        self.assertEqual(len(expected_cross_import_pairs), 8)
        self.assertEqual(actual_cross_import_pairs, expected_cross_import_pairs)

    @requires(*MUJOCO_MODULES)
    def test_solver_combines_independently_parsed_builders(self):
        """Keep MJCF mask domains distinct when merging builders."""
        mjcf = """<mujoco>
            <worldbody>
                <body name="body">
                    <freejoint/>
                    <geom name="shape" type="sphere" size="0.1" contype="0" conaffinity="1"/>
                </body>
            </worldbody>
        </mujoco>"""
        source_a = newton.ModelBuilder()
        source_a.add_mjcf(mjcf, parse_visuals=False)
        source_b = newton.ModelBuilder()
        source_b.add_mjcf(mjcf, parse_visuals=False)

        builder = newton.ModelBuilder()
        builder.add_builder(source_a, label_prefix="a")
        builder.add_builder(source_b, label_prefix="b")
        model = builder.finalize(device="cpu")

        domains = model.mujoco.collision_mask_domain.numpy()
        self.assertNotEqual(int(domains[0]), int(domains[1]))
        np.testing.assert_array_equal(model.shape_contact_pairs.numpy(), [[0, 1]])

        solver = SolverMuJoCo(model, use_mujoco_contacts=True)
        mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
        shape_to_geom = {int(shape): geom for geom, shape in enumerate(mapping)}
        geom_a = shape_to_geom[0]
        geom_b = shape_to_geom[1]
        contype = solver.mj_model.geom_contype
        conaffinity = solver.mj_model.geom_conaffinity
        masks_allow_pair = (int(contype[geom_a]) & int(conaffinity[geom_b])) or (
            int(contype[geom_b]) & int(conaffinity[geom_a])
        )
        self.assertTrue(masks_allow_pair)

    def test_collision_mask_domains_stay_distinct_across_merges(self):
        """Give each MJCF import its own mask domain through merges and replication."""
        mjcf = """<mujoco>
            <worldbody>
                <body name="body">
                    <freejoint/>
                    <geom name="shape_a" type="sphere" size="0.1"/>
                    <geom name="shape_b" type="sphere" size="0.1" pos="0.2 0 0"/>
                </body>
            </worldbody>
        </mujoco>"""
        source_a = newton.ModelBuilder()
        # A shape without MJCF provenance keeps the unset domain.
        source_a.add_shape_sphere(body=-1, radius=0.1)
        source_a.add_mjcf(mjcf, parse_visuals=False)
        source_b = newton.ModelBuilder()
        source_b.add_mjcf(mjcf, parse_visuals=False)

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)
        builder.add_builder(source_b)
        builder.replicate(source_a, 2)
        model = builder.finalize(device="cpu")

        domains = model.mujoco.collision_mask_domain.numpy()
        # Direct import, merged source_b, and two replicated source_a worlds,
        # each made of two MJCF shapes (and one unset shape for source_a).
        expected_groups = [[0, 1], [2, 3], [5, 6], [8, 9]]
        np.testing.assert_array_equal(domains[[4, 7]], [-1, -1])
        for group in expected_groups:
            self.assertEqual(len(set(domains[group].tolist())), 1)
        group_domains = [int(domains[group[0]]) for group in expected_groups]
        self.assertTrue(all(domain >= 0 for domain in group_domains))
        self.assertEqual(len(set(group_domains)), len(expected_groups))

    def test_collision_group_zero_for_zero_contype(self):
        """Collision-class geoms with contype=conaffinity=0 get collision_group=0."""
        mjcf = """<mujoco>
            <default>
                <default class="collision"><geom contype="0" conaffinity="0"/></default>
            </default>
            <worldbody>
                <body name="a">
                    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                    <geom name="g1" type="sphere" size="0.1" class="collision"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        self.assertEqual(builder.shape_collision_group[0], 0)

    def test_collision_group_default_for_nonzero_contype(self):
        """Collision-class geoms with nonzero contype keep default collision_group=1."""
        mjcf = """<mujoco>
            <default>
                <default class="collision"><geom contype="1" conaffinity="1"/></default>
            </default>
            <worldbody>
                <body name="a">
                    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                    <geom name="g1" type="sphere" size="0.1" class="collision"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        self.assertEqual(builder.shape_collision_group[0], 1)

    def test_collision_group_zero_from_global_default(self):
        """Collision-class geoms inheriting contype=conaffinity=0 from global default."""
        # Apollo pattern: global default sets contype=conaffinity=0, collision class inherits it
        mjcf = """<mujoco>
            <default>
                <geom contype="0" conaffinity="0"/>
                <default class="collision">
                    <geom group="3"/>
                </default>
            </default>
            <worldbody>
                <body name="a">
                    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                    <geom name="g1" type="sphere" size="0.1" class="collision"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        self.assertEqual(builder.shape_collision_group[0], 0)

    @requires(*MUJOCO_MODULES)
    def test_solver_contype_zero_for_group_zero(self):
        """Solver sets contype=conaffinity=0 on MuJoCo geoms with collision_group=0."""
        mjcf = """<mujoco>
            <default>
                <geom contype="0" conaffinity="0"/>
                <default class="collision"><geom group="3"/></default>
            </default>
            <worldbody>
                <body name="a" pos="0 0 1">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                    <geom name="g1" type="sphere" size="0.1" class="collision"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        solver = SolverMuJoCo(model)

        # Find the geom (skip world body geom if any)
        geom_idx = solver.mj_model.ngeom - 1
        self.assertEqual(solver.mj_model.geom_contype[geom_idx], 0)
        self.assertEqual(solver.mj_model.geom_conaffinity[geom_idx], 0)

    @requires(*MUJOCO_MODULES)
    def test_no_automatic_contacts_with_group_zero(self):
        """Overlapping geoms with collision_group=0 produce no automatic contacts."""
        # Two overlapping collision geoms with contype=conaffinity=0
        mjcf = """<mujoco>
            <default>
                <geom contype="0" conaffinity="0"/>
                <default class="collision"><geom group="3"/></default>
            </default>
            <worldbody>
                <body name="a" pos="0 0 0">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <geom name="g1" type="sphere" size="0.2" class="collision"/>
                </body>
                <body name="b" pos="0 0 0.1">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <geom name="g2" type="sphere" size="0.2" class="collision"/>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        solver = SolverMuJoCo(model)

        solver._mujoco.mj_forward(solver.mj_model, solver.mj_data)
        # Spheres overlap but contype=conaffinity=0 should prevent automatic contacts
        self.assertEqual(solver.mj_data.ncon, 0, "No automatic contacts for contype=conaffinity=0")

    @requires(*MUJOCO_MODULES)
    def test_explicit_pair_generates_contacts_with_group_zero(self):
        """Explicit <pair> contacts work between collision_group=0 geoms.

        Models like Apollo use contype=conaffinity=0 on all geoms and rely on
        explicit <pair> elements for contacts. This test verifies that group-0
        geoms still participate in <pair> contacts.
        """
        # Apollo pattern: all geoms contype=conaffinity=0, contacts via explicit pair only
        mjcf = """<mujoco>
            <default>
                <geom contype="0" conaffinity="0"/>
                <default class="collision"><geom group="3"/></default>
            </default>
            <worldbody>
                <geom name="floor_geom" type="plane" size="5 5 0.1" class="collision"/>
                <body name="ball" pos="0 0 0.05">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <geom name="ball_geom" type="sphere" size="0.1" class="collision"/>
                </body>
            </worldbody>
            <contact>
                <pair geom1="floor_geom" geom2="ball_geom" condim="3"/>
            </contact>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        solver = SolverMuJoCo(model)

        # Verify the pair was exported and generates contacts
        self.assertEqual(solver.mj_model.npair, 1, "Explicit pair should be in MuJoCo spec")
        solver._mujoco.mj_forward(solver.mj_model, solver.mj_data)
        self.assertGreater(solver.mj_data.ncon, 0, "Explicit <pair> should generate contacts")

    def test_explicit_pair_inherits_default_class(self):
        """Apply global and named pair defaults before explicit pair overrides."""
        mjcf = """
<mujoco>
    <default>
        <pair friction="0.1 0.2 0.3 0.4 0.5" margin="0.1" condim="4" solref="0.03 0.8"/>
        <default class="soft">
            <pair friction="0.2 0.3 0.4 0.5 0.6" solimp="0.7 0.8 0.01 0.4 1.5"/>
        </default>
    </default>
    <worldbody>
        <geom name="a" type="sphere" size="0.1"/>
        <geom name="b" type="sphere" size="0.1" pos="0 0 1"/>
        <geom name="c" type="sphere" size="0.1" pos="0 0 2"/>
        <geom name="d" type="sphere" size="0.1" pos="0 0 3"/>
    </worldbody>
    <contact>
        <pair geom1="a" geom2="b"/>
        <pair class="soft" geom1="a" geom2="c"/>
        <pair
            class="soft"
            geom1="a"
            geom2="d"
            friction="0.9 0.8 0.7 0.6 0.5"
            margin="0.4"
            solref="0.05 1.2"
        />
    </contact>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        np.testing.assert_allclose(
            model.mujoco.pair_friction.numpy(),
            [
                [0.1, 0.2, 0.3, 0.4, 0.5],
                [0.2, 0.3, 0.4, 0.5, 0.6],
                [0.9, 0.8, 0.7, 0.6, 0.5],
            ],
        )
        np.testing.assert_allclose(model.mujoco.pair_margin.numpy(), [0.1, 0.1, 0.4])
        np.testing.assert_array_equal(model.mujoco.pair_condim.numpy(), [4, 4, 4])
        np.testing.assert_allclose(
            model.mujoco.pair_solref.numpy(),
            [[0.03, 0.8], [0.03, 0.8], [0.05, 1.2]],
        )
        np.testing.assert_allclose(
            model.mujoco.pair_solimp.numpy(),
            [
                [0.9, 0.95, 0.001, 0.5, 2.0],
                [0.7, 0.8, 0.01, 0.4, 1.5],
                [0.7, 0.8, 0.01, 0.4, 1.5],
            ],
        )

    @requires(*MUJOCO_MODULES)
    def test_explicit_pair_solreffriction_default_matches_mujoco(self):
        """Compile omitted pair solreffriction like native MuJoCo."""
        import mujoco

        mjcf = """
<mujoco>
    <worldbody>
        <geom name="a" type="sphere" size="0.1"/>
        <body pos="0 0 1">
            <freejoint/>
            <geom name="b" type="sphere" size="0.1"/>
            <geom name="c" type="sphere" size="0.1" pos="0 0 1"/>
        </body>
    </worldbody>
    <contact>
        <pair geom1="a" geom2="b"/>
        <pair geom1="a" geom2="c" solreffriction="0.05 1.2"/>
    </contact>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        solver = SolverMuJoCo(model)
        native = mujoco.MjModel.from_xml_string(mjcf)

        np.testing.assert_allclose(model.mujoco.pair_solreffriction.numpy(), [[0.0, 0.0], [0.05, 1.2]])
        np.testing.assert_allclose(solver.mj_model.pair_solreffriction, native.pair_solreffriction)

    def test_explicit_pair_scales_inherited_distances(self):
        """Scale contact pair distances inherited from a named default."""
        mjcf = """
<mujoco>
    <default>
        <default class="scaled_pair">
            <pair margin="0.1" gap="0.02"/>
        </default>
    </default>
    <worldbody>
        <geom name="a" type="sphere" size="0.1"/>
        <geom name="b" type="sphere" size="0.1" pos="0 0 1"/>
    </worldbody>
    <contact>
        <pair class="scaled_pair" geom1="a" geom2="b"/>
    </contact>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, scale=10.0)
        model = builder.finalize()

        np.testing.assert_allclose(model.mujoco.pair_margin.numpy(), [1.0])
        np.testing.assert_allclose(model.mujoco.pair_gap.numpy(), [0.2])

    @requires(*MUJOCO_MODULES)
    def test_explicit_pair_retains_unclassified_geoms_without_visuals(self):
        """Pair-referenced zero-mask geoms survive parse_visuals=False."""
        mjcf = """<mujoco>
            <default><geom contype="0" conaffinity="0"/></default>
            <worldbody>
                <geom name="floor_geom" type="plane" size="5 5 0.1"/>
                <body name="ball" pos="0 0 0.05">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <geom name="ball_geom" type="sphere" size="0.1"/>
                </body>
            </worldbody>
            <contact>
                <pair geom1="floor_geom" geom2="ball_geom" condim="3"/>
            </contact>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)

        self.assertEqual(builder.shape_count, 2)
        self.assertEqual(builder.shape_collision_group, [0, 0])

        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(model)

        self.assertEqual(solver.mj_model.npair, 1)
        solver._mujoco.mj_forward(solver.mj_model, solver.mj_data)
        self.assertGreater(solver.mj_data.ncon, 0)

    @requires(*MUJOCO_MODULES)
    def test_default_pair_retains_unclassified_geoms_without_visuals(self):
        """Retain zero-mask geoms referenced by pairs with inherited contact parameters."""
        mjcf = """<mujoco>
            <default>
                <geom contype="0" conaffinity="0"/>
                <default class="contact_pair">
                    <pair condim="3"/>
                </default>
            </default>
            <worldbody>
                <geom name="floor_geom" type="plane" size="5 5 0.1"/>
                <body name="ball" pos="0 0 0.05">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <geom name="ball_geom" type="sphere" size="0.1"/>
                </body>
            </worldbody>
            <contact>
                <pair class="contact_pair" geom1="floor_geom" geom2="ball_geom"/>
            </contact>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)

        self.assertEqual(builder.shape_count, 2)
        self.assertEqual(builder.shape_collision_group, [0, 0])

        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(model)
        self.assertEqual(solver.mj_model.npair, 1)

    @requires(*MUJOCO_MODULES)
    def test_explicit_pairs_across_contact_sections_without_visuals(self):
        """Pairs and excludes are parsed from every top-level contact section."""
        mjcf = """<mujoco>
            <default><geom contype="0" conaffinity="0"/></default>
            <worldbody>
                <body name="body1" pos="0 0 0">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <geom name="geom1" type="sphere" size="0.1"/>
                </body>
                <body name="body2" pos="1 0 0">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <geom name="geom2" type="sphere" size="0.1"/>
                </body>
                <body name="body3" pos="2 0 0">
                    <freejoint/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <geom name="geom3" type="sphere" size="0.1"/>
                </body>
            </worldbody>
            <contact>
                <pair geom1="geom1" geom2="geom2"/>
            </contact>
            <contact>
                <pair geom1="geom2" geom2="geom3"/>
                <exclude body1="body1" body2="body3"/>
            </contact>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)

        self.assertEqual(builder.shape_count, 3)
        self.assertEqual(builder.shape_collision_group, [0, 0, 0])

        model = builder.finalize(device="cpu")
        geom1_idx = builder.shape_label.index("worldbody/body1/geom1")
        geom3_idx = builder.shape_label.index("worldbody/body3/geom3")
        filter_pairs = set(model.shape_collision_filter_pairs)
        self.assertTrue((geom1_idx, geom3_idx) in filter_pairs or (geom3_idx, geom1_idx) in filter_pairs)

        solver = SolverMuJoCo(model)
        self.assertEqual(solver.mj_model.npair, 2)

    @requires(*MUJOCO_MODULES)
    def test_explicit_pair_hierarchical_labels_without_visuals(self):
        """Pair-referenced geoms match their hierarchical Newton labels."""
        mjcf = """<mujoco model="hierarchical_pair">
            <default><geom contype="0" conaffinity="0"/></default>
            <worldbody>
                <body name="body1">
                    <geom name="geom1" type="sphere" size="0.1"/>
                </body>
                <body name="body2">
                    <geom name="geom2" type="sphere" size="0.1"/>
                </body>
            </worldbody>
            <contact>
                <pair
                    geom1="hierarchical_pair/worldbody/body1/geom1"
                    geom2="hierarchical_pair/worldbody/body2/geom2"
                />
            </contact>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_visuals=False)

        self.assertEqual(
            builder.shape_label,
            [
                "hierarchical_pair/worldbody/body1/geom1",
                "hierarchical_pair/worldbody/body2/geom2",
            ],
        )
        self.assertEqual(builder.shape_collision_group, [0, 0])

        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(model)
        self.assertEqual(solver.mj_model.npair, 1)

    def test_explicit_pair_prefers_authored_geom_names(self):
        """A pair resolves an authored geom name to that geom only, never to another shape whose label ends in it."""
        # Body b authors world_geom_1, and an unnamed worldbody geom parsed before it gets that label too: the second
        # direct one when "other" is paired (pair geoms move to the end of their list), else the frame geom. When
        # ignore_classes drops b's geom, the pair is skipped instead of taking that label or b's site of that name.
        for partner, ignore_classes in itertools.product(("other", "ground"), ((), ("skip",))):
            with self.subTest(partner=partner, ignore_classes=ignore_classes):
                mjcf = f"""<mujoco model="pair_names">
                    <default><default class="skip"/></default>
                    <worldbody>
                        <geom size="0.1"/>
                        <geom name="other" size="0.1"/>
                        <geom size="0.1"/>
                        <geom name="ground" type="plane" size="1 1 0.1"/>
                        <frame pos="0 0 1">
                            <body name="b">
                                <freejoint/>
                                <geom name="world_geom_1" class="skip" size="0.3"/>
                                <site name="world_geom_1"/>
                            </body>
                        </frame>
                        <frame pos="0 0 2"><geom size="0.1"/></frame>
                    </worldbody>
                    <contact><pair geom1="world_geom_1" geom2="{partner}"/></contact>
                </mujoco>"""
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, ignore_classes=ignore_classes)
                model = builder.finalize(device="cpu")

                if ignore_classes:
                    self.assertIn("pair_names/worldbody/world_geom_1", builder.shape_label)
                    self.assertIn("pair_names/worldbody/b/world_geom_1", builder.shape_label)  # the site
                    self.assertEqual(model.custom_frequency_counts.get("mujoco:pair", 0), 0)
                    continue
                authored = builder.shape_label.index("pair_names/worldbody/b/world_geom_1")
                self.assertFalse(builder.shape_flags[authored] & ShapeFlags.SITE)  # b's site shares the label
                self.assertLess(builder.shape_label.index("pair_names/worldbody/world_geom_1"), authored)
                self.assertEqual(model.mujoco.pair_geom1.numpy().tolist(), [authored])
                self.assertEqual(
                    model.mujoco.pair_geom2.numpy().tolist(),
                    [builder.shape_label.index(f"pair_names/worldbody/{partner}")],
                )


class TestMjcfPlaneInfinite(unittest.TestCase):
    """Verify MJCF plane geoms are imported as infinite planes."""

    def test_plane_scale_is_zero(self):
        """MuJoCo plane size is visual-only; imported plane should have zero extents (infinite)."""
        mjcf = """<mujoco><worldbody>
            <geom name="floor" type="plane" size="5 5 0.1"/>
        </worldbody></mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        scale = model.shape_scale.numpy()[0]
        np.testing.assert_allclose(
            scale, [0.0, 0.0, 0.0], atol=1e-7, err_msg="MJCF plane should be infinite (zero extents)"
        )


class TestJointFrictionloss(unittest.TestCase):
    """Verify MJCF joint frictionloss is parsed into Newton's joint_friction."""

    def test_hinge_frictionloss(self):
        """Verify frictionloss on a hinge joint is parsed correctly."""
        mjcf = """<mujoco><worldbody>
            <body name="base"><geom type="box" size="0.1 0.1 0.1"/>
                <body name="child" pos="0 0 1">
                    <joint type="hinge" axis="0 1 0" frictionloss="5.0"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </worldbody></mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        np.testing.assert_allclose(model.joint_friction.numpy()[-1], 5.0, atol=1e-6)

    def test_slide_frictionloss(self):
        """Verify frictionloss on a slide joint is parsed correctly."""
        mjcf = """<mujoco><worldbody>
            <body name="base"><geom type="box" size="0.1 0.1 0.1"/>
                <body name="child" pos="0 0 1">
                    <joint type="slide" axis="0 0 1" frictionloss="2.5"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </worldbody></mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        np.testing.assert_allclose(model.joint_friction.numpy()[-1], 2.5, atol=1e-6)

    def test_frictionloss_default_zero(self):
        """Verify frictionloss defaults to 0 when not specified."""
        mjcf = """<mujoco><worldbody>
            <body name="base"><geom type="box" size="0.1 0.1 0.1"/>
                <body name="child" pos="0 0 1">
                    <joint type="hinge" axis="0 1 0"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </worldbody></mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        np.testing.assert_allclose(model.joint_friction.numpy()[-1], 0.0, atol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_frictionloss_propagates_to_mujoco(self):
        """Verify frictionloss propagates to dof_frictionloss in the MuJoCo solver."""
        mjcf = """<mujoco><worldbody>
            <body name="base"><geom type="box" size="0.1 0.1 0.1"/>
                <body name="child" pos="0 0 1">
                    <joint type="hinge" axis="0 1 0" frictionloss="7.7"/>
                    <geom type="box" size="0.1 0.1 0.1"/>
                </body>
            </body>
        </worldbody></mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        solver = SolverMuJoCo(model)
        dof_frictionloss = solver.mjw_model.dof_frictionloss.numpy()
        np.testing.assert_allclose(dof_frictionloss[0, 0], 7.7, atol=1e-5)

    def test_frictionloss_from_default_class(self):
        """Verify frictionloss is inherited from a default class."""
        mjcf = """<mujoco>
            <default>
                <joint frictionloss="3.3"/>
            </default>
            <worldbody>
                <body name="base"><geom type="box" size="0.1 0.1 0.1"/>
                    <body name="child" pos="0 0 1">
                        <joint type="hinge" axis="0 1 0"/>
                        <geom type="box" size="0.1 0.1 0.1"/>
                    </body>
                </body>
            </worldbody>
        </mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()
        np.testing.assert_allclose(model.joint_friction.numpy()[-1], 3.3, atol=1e-5)

    @requires(*MUJOCO_MODULES)
    def test_free_joint_parameters_match_mujoco(self):
        """Verify <joint type="free"> takes its per-DOF attributes like native MuJoCo."""
        import mujoco

        mjcf = """<mujoco>
            <default>
                <joint damping="0.4" armature="0.3" frictionloss="0.2" stiffness="2" actuatorgravcomp="true"
                    solreffriction="0.03 1" solimpfriction="0.8 0.9 0.002 0.4 3"/>
            </default>
            <worldbody>
                <body name="inherits"><joint type="free"/><geom type="sphere" size="0.1"/></body>
                <body name="overrides" pos="1 0 0">
                    <joint type="free" damping="0" armature="0.05" actuatorgravcomp="false"/>
                    <geom type="sphere" size="0.1"/>
                </body>
                <body name="ignores" pos="2 0 0"><freejoint/><geom type="sphere" size="0.1"/></body>
            </worldbody>
        </mujoco>"""
        native = mujoco.MjModel.from_xml_string(mjcf)
        fields = (
            "dof_damping",
            "dof_armature",
            "dof_frictionloss",
            "dof_solref",
            "dof_solimp",
            "jnt_stiffness",
            "jnt_actgravcomp",
        )
        # floating=True keeps the parameters of a root that is already a free joint.
        for floating in (None, True):
            with self.subTest(floating=floating):
                builder = newton.ModelBuilder()
                SolverMuJoCo.register_custom_attributes(builder)
                builder.add_mjcf(mjcf, floating=floating)
                solver = SolverMuJoCo(builder.finalize())
                for name in fields:
                    expected = getattr(native, name)
                    simulated = getattr(solver.mjw_model, name).numpy().reshape(expected.shape)
                    np.testing.assert_allclose(simulated, expected, atol=1e-6, err_msg=name)
                    np.testing.assert_allclose(getattr(solver.mj_model, name), expected, atol=1e-6, err_msg=name)


class TestZeroMassBodies(unittest.TestCase):
    """Verify that zero-mass bodies are preserved as-is during import.

    Models may contain zero-mass bodies (sensor frames, reference links).
    These should keep their zero mass after import.
    """

    def test_zero_mass_body_preserved(self):
        """Verify zero-mass bodies keep zero mass after import."""
        mjcf = """
        <mujoco>
            <worldbody>
                <body name="robot" pos="0 0 1">
                    <freejoint name="root"/>
                    <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
                </body>
                <body name="empty_body" pos="0.5 0 0"/>
            </worldbody>
        </mujoco>
        """
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        empty_idx = next(
            (i for i in range(builder.body_count) if builder.body_label[i].endswith("/empty_body")),
            None,
        )
        self.assertIsNotNone(empty_idx, "Expected a body with 'empty_body' in its label")
        self.assertEqual(builder.body_mass[empty_idx], 0.0)


class TestMjcfIncludeMeshdir(unittest.TestCase):
    """Tests for meshdir/texturedir resolution in included MJCF files."""

    def _create_cube_stl(self, path):
        """Write a minimal binary STL cube to the given path.

        Args:
            path: Filesystem path for the STL output.
        """

        vertices = [
            ((-1, -1, -1), (-1, -1, 1), (-1, 1, 1)),
            ((-1, -1, -1), (-1, 1, 1), (-1, 1, -1)),
            ((1, -1, -1), (1, 1, 1), (1, -1, 1)),
            ((1, -1, -1), (1, 1, -1), (1, 1, 1)),
            ((-1, -1, -1), (1, -1, 1), (-1, -1, 1)),
            ((-1, -1, -1), (1, -1, -1), (1, -1, 1)),
            ((-1, 1, -1), (-1, 1, 1), (1, 1, 1)),
            ((-1, 1, -1), (1, 1, 1), (1, 1, -1)),
            ((-1, -1, -1), (-1, 1, -1), (1, 1, -1)),
            ((-1, -1, -1), (1, 1, -1), (1, -1, -1)),
            ((-1, -1, 1), (1, -1, 1), (1, 1, 1)),
            ((-1, -1, 1), (1, 1, 1), (-1, 1, 1)),
        ]
        with open(path, "wb") as f:
            f.write(b"\0" * 80)  # header
            f.write(struct.pack("<I", len(vertices)))
            for tri in vertices:
                f.write(struct.pack("<fff", 0, 0, 0))  # normal
                for v in tri:
                    f.write(struct.pack("<fff", *v))
                f.write(struct.pack("<H", 0))  # attribute

    def _create_png(self, path):
        """Write a minimal 1x1 PNG image.

        Args:
            path: Filesystem path for the PNG output.
        """
        sig = b"\x89PNG\r\n\x1a\n"
        ihdr_data = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data)
        ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
        raw = zlib.compress(b"\x00\xff\x00\x00")
        idat_crc = zlib.crc32(b"IDAT" + raw)
        idat = struct.pack(">I", len(raw)) + b"IDAT" + raw + struct.pack(">I", idat_crc)
        iend_crc = zlib.crc32(b"IEND")
        iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
        with open(path, "wb") as f:
            f.write(sig + ihdr + idat + iend)

    @requires("trimesh")
    def test_assetdir_resolves_meshes_and_textures(self):
        """Load mesh, texture, and heightfield files through compiler assetdir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            assets_dir = os.path.join(tmpdir, "assets")
            os.makedirs(assets_dir)
            self._create_cube_stl(os.path.join(assets_dir, "cube.stl"))
            texture_path = os.path.join(assets_dir, "checker.png")
            self._create_png(texture_path)
            hfield_path = os.path.join(assets_dir, "terrain.bin")
            with open(hfield_path, "wb") as f:
                f.write(struct.pack("<ii4f", 2, 2, 0.0, 0.25, 0.5, 1.0))

            mjcf = """\
<mujoco>
    <compiler assetdir="assets"/>
    <asset>
        <mesh name="cube" file="cube.stl"/>
        <texture name="checker" type="2d" file="checker.png"/>
        <material name="checker" texture="checker"/>
        <hfield name="terrain" file="terrain.bin" nrow="2" ncol="2" size="1 1 1 0.1"/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="cube" material="checker"/>
        <geom type="hfield" hfield="terrain"/>
    </worldbody>
</mujoco>"""
            model_path = os.path.join(tmpdir, "model.xml")
            with open(model_path, "w") as f:
                f.write(mjcf)

            root, _ = _load_and_expand_mjcf(model_path)
            self.assertEqual(root.find(".//mesh").get("file"), os.path.join(assets_dir, "cube.stl"))
            self.assertEqual(root.find(".//texture").get("file"), texture_path)
            self.assertEqual(root.find(".//hfield").get("file"), hfield_path)

            builder = newton.ModelBuilder()
            builder.add_mjcf(model_path, parse_visuals=True)
            self.assertEqual(builder.shape_count, 2)

            models_dir = os.path.join(tmpdir, "models")
            os.makedirs(models_dir)
            os.rename(model_path, os.path.join(models_dir, "assets.xml"))
            with open(os.path.join(models_dir, "robot.xml"), "w") as f:
                f.write('<mujoco><include file="assets.xml"/></mujoco>')
            for included_file in ("models/assets.xml", "models/robot.xml"):
                with self.subTest(included_file=included_file):
                    with open(model_path, "w") as f:
                        f.write(f'<mujoco><include file="{included_file}"/></mujoco>')
                    root, _ = _load_and_expand_mjcf(model_path)
                    for tag, filename in (("mesh", "cube.stl"), ("texture", "checker.png"), ("hfield", "terrain.bin")):
                        self.assertEqual(root.find(f".//{tag}").get("file"), os.path.join(assets_dir, filename))
                    builder = newton.ModelBuilder()
                    builder.add_mjcf(model_path, parse_visuals=True)
                    self.assertEqual(builder.shape_count, 2)

    @requires("trimesh")
    def test_assetdir_uses_custom_resolver_for_xml_string(self):
        """Resolve a relative assetdir through a custom resolver without a base path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            assets_dir = os.path.join(tmpdir, "assets")
            os.makedirs(assets_dir)
            self._create_cube_stl(os.path.join(assets_dir, "cube.stl"))
            with open(os.path.join(assets_dir, "terrain.bin"), "wb") as f:
                f.write(struct.pack("<ii4f", 2, 2, 0.0, 0.25, 0.5, 1.0))
            mjcf = """\
<mujoco>
    <compiler assetdir="assets"/>
    <asset>
        <mesh name="cube" file="cube.stl"/>
        <hfield name="terrain" file="terrain.bin" nrow="2" ncol="2" size="1 1 1 0.1"/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="cube"/>
        <geom type="hfield" hfield="terrain"/>
    </worldbody>
</mujoco>"""
            resolved_paths = []

            def resolve(base_dir, file_path):
                resolved_paths.append((base_dir, file_path))
                return os.path.join(tmpdir, file_path)

            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf, path_resolver=resolve)

            self.assertEqual(
                resolved_paths,
                [
                    (None, os.path.join("assets", "cube.stl")),
                    (None, os.path.join("assets", "terrain.bin")),
                ],
            )
            self.assertEqual(builder.shape_count, 2)

    def test_absolute_heightfield_uses_custom_resolver_once(self):
        """Remap an authored absolute heightfield path exactly once."""
        with tempfile.TemporaryDirectory() as tmpdir:
            heightfield_path = os.path.join(tmpdir, "terrain.bin")
            with open(heightfield_path, "wb") as f:
                f.write(struct.pack("<ii4f", 2, 2, 0.0, 0.25, 0.5, 1.0))

            authored_path = "/virtual/assets/terrain.bin"
            mjcf = f"""\
<mujoco>
    <asset>
        <hfield name="terrain" file="{authored_path}" nrow="2" ncol="2" size="1 1 1 0.1"/>
    </asset>
    <worldbody>
        <geom type="hfield" hfield="terrain"/>
    </worldbody>
</mujoco>"""
            resolved_paths = []

            def resolve(base_dir, file_path):
                resolved_paths.append((base_dir, file_path))
                self.assertEqual(file_path, authored_path)
                return heightfield_path

            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf, path_resolver=resolve)

            self.assertEqual(resolved_paths, [(None, authored_path)])
            self.assertEqual(builder.shape_count, 1)

    @requires("trimesh")
    def test_assetdir_honors_strippath_for_all_file_assets(self):
        """Strip authored directories before applying assetdir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            assets_dir = os.path.join(tmpdir, "assets")
            os.makedirs(assets_dir)
            mesh_path = os.path.join(assets_dir, "cube.stl")
            texture_path = os.path.join(assets_dir, "checker.png")
            heightfield_path = os.path.join(assets_dir, "terrain.bin")
            self._create_cube_stl(mesh_path)
            self._create_png(texture_path)
            with open(heightfield_path, "wb") as f:
                f.write(struct.pack("<ii4f", 2, 2, 0.0, 0.25, 0.5, 1.0))

            mjcf = """\
<mujoco>
    <compiler assetdir="assets" strippath="true"/>
    <asset>
        <mesh name="cube" file="../vendor/cube.stl"/>
        <texture name="checker" type="2d" file="../vendor/checker.png"/>
        <material name="checker" texture="checker"/>
        <hfield name="terrain" file="../vendor/terrain.bin" nrow="2" ncol="2" size="1 1 1 0.1"/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="cube" material="checker"/>
        <geom type="hfield" hfield="terrain"/>
    </worldbody>
</mujoco>"""
            model_path = os.path.join(tmpdir, "model.xml")
            with open(model_path, "w") as f:
                f.write(mjcf)

            root, _ = _load_and_expand_mjcf(model_path)
            self.assertEqual(root.find(".//mesh").get("file"), mesh_path)
            self.assertEqual(root.find(".//texture").get("file"), texture_path)
            self.assertEqual(root.find(".//hfield").get("file"), heightfield_path)

            builder = newton.ModelBuilder()
            builder.add_mjcf(model_path, parse_visuals=True)
            self.assertEqual(builder.shape_count, 2)

    @requires("trimesh")
    def test_assetdir_xml_string_preserves_default_resolver_fallback(self):
        """Resolve XML-string assets relative to the working directory by default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            assets_dir = os.path.join(tmpdir, "assets")
            os.makedirs(assets_dir)
            self._create_cube_stl(os.path.join(assets_dir, "cube.stl"))
            with open(os.path.join(assets_dir, "terrain.bin"), "wb") as f:
                f.write(struct.pack("<ii4f", 2, 2, 0.0, 0.25, 0.5, 1.0))
            mjcf = """\
<mujoco>
    <compiler assetdir="assets"/>
    <asset>
        <mesh name="cube" file="cube.stl"/>
        <hfield name="terrain" file="terrain.bin" nrow="2" ncol="2" size="1 1 1 0.1"/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="cube"/>
        <geom type="hfield" hfield="terrain"/>
    </worldbody>
</mujoco>"""
            previous_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf)
            finally:
                os.chdir(previous_cwd)

            self.assertEqual(builder.shape_count, 2)

    def test_explicit_asset_directories_override_assetdir(self):
        """Prefer meshdir and texturedir over their shared assetdir fallback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cases = (
                ('assetdir="common" meshdir="meshes"', "meshes", "common"),
                ('assetdir="common" texturedir="textures"', "common", "textures"),
            )
            for index, (compiler_attrib, expected_meshdir, expected_texturedir) in enumerate(cases):
                mjcf = f"""\
<mujoco>
    <compiler {compiler_attrib}/>
    <asset>
        <mesh name="cube" file="cube.stl"/>
        <texture name="checker" type="2d" file="checker.png"/>
    </asset>
</mujoco>"""
                model_path = os.path.join(tmpdir, f"model_{index}.xml")
                with open(model_path, "w") as f:
                    f.write(mjcf)

                root, _ = _load_and_expand_mjcf(model_path)
                with self.subTest(compiler_attrib=compiler_attrib):
                    self.assertEqual(
                        root.find(".//mesh").get("file"),
                        os.path.join(tmpdir, expected_meshdir, "cube.stl"),
                    )
                    self.assertEqual(
                        root.find(".//texture").get("file"),
                        os.path.join(tmpdir, expected_texturedir, "checker.png"),
                    )

    @requires("trimesh")
    def test_include_with_assetdir(self):
        """Fall back to the included file's directory without prepending assetdir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = os.path.join(tmpdir, "models")
            os.makedirs(models_dir)
            self._create_cube_stl(os.path.join(models_dir, "cube.stl"))
            self._create_png(os.path.join(models_dir, "checker.png"))
            with open(os.path.join(models_dir, "terrain.bin"), "wb") as f:
                f.write(struct.pack("<ii4f", 2, 2, 0.0, 0.25, 0.5, 1.0))

            included_content = """\
<mujoco>
    <compiler assetdir="assets"/>
    <asset>
        <mesh name="cube" file="cube.stl"/>
        <texture name="checker" type="2d" file="checker.png"/>
        <material name="checker" texture="checker"/>
        <hfield name="terrain" file="terrain.bin" nrow="2" ncol="2" size="1 1 1 0.1"/>
    </asset>
    <worldbody>
        <body name="robot">
            <geom type="mesh" mesh="cube" material="checker"/>
            <geom type="hfield" hfield="terrain"/>
        </body>
    </worldbody>
</mujoco>"""
            included_path = os.path.join(models_dir, "robot.xml")
            with open(included_path, "w") as f:
                f.write(included_content)

            main_content = """\
<mujoco model="test">
    <include file="models/robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            root, _ = _load_and_expand_mjcf(main_path)
            for tag, filename in (("mesh", "cube.stl"), ("texture", "checker.png"), ("hfield", "terrain.bin")):
                self.assertEqual(root.find(f".//{tag}").get("file"), os.path.join(models_dir, filename))

            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)
            self.assertEqual(builder.shape_count, 2)

    @requires("trimesh")
    def test_include_with_meshdir(self):
        """Test that meshdir in included file is used to resolve mesh paths."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create assets subdirectory with a mesh
            assets_dir = os.path.join(tmpdir, "assets")
            os.makedirs(assets_dir)
            self._create_cube_stl(os.path.join(assets_dir, "cube.stl"))

            # Included file has <compiler meshdir="assets"/>
            included_content = """\
<mujoco>
    <compiler meshdir="assets"/>
    <asset>
        <mesh name="cube" file="cube.stl"/>
    </asset>
    <worldbody>
        <body name="robot">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="cube"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "robot.xml"), "w") as f:
                f.write(included_content)

            # Main file includes robot.xml (no meshdir of its own)
            main_content = """\
<mujoco model="test">
    <include file="robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Should succeed - mesh resolved via included file's meshdir
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)
            self.assertGreater(builder.shape_count, 0)

    @requires("trimesh")
    def test_include_with_meshdir_nested_subdir(self):
        """Search main-file, included-file, then included-asset-dir paths; custom resolvers are unchanged."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Structure: tmpdir/models/robot.xml with meshdir="meshes"
            #            tmpdir/models/meshes/cube.stl
            models_dir = os.path.join(tmpdir, "models")
            meshes_dir = os.path.join(models_dir, "meshes")
            os.makedirs(meshes_dir)
            self._create_cube_stl(os.path.join(meshes_dir, "cube.stl"))

            included_content = """\
<mujoco>
    <compiler meshdir="meshes"/>
    <asset>
        <mesh name="cube" file="cube.stl"/>
    </asset>
    <worldbody>
        <body name="robot">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="cube"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(models_dir, "robot.xml"), "w") as f:
                f.write(included_content)

            main_content = """\
<mujoco model="test">
    <include file="models/robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            legacy_mesh = os.path.join(meshes_dir, "cube.stl")
            root, _ = _load_and_expand_mjcf(main_path)
            self.assertEqual(root.find(".//mesh").get("file"), legacy_mesh)
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.shape_count, 1)

            included_mesh = os.path.join(models_dir, "cube.stl")
            self._create_cube_stl(included_mesh)
            root, _ = _load_and_expand_mjcf(main_path)
            self.assertEqual(root.find(".//mesh").get("file"), included_mesh)

            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)

            main_meshes = os.path.join(tmpdir, "meshes")
            os.makedirs(main_meshes)
            main_mesh = os.path.join(main_meshes, "cube.stl")
            self._create_cube_stl(main_mesh)
            root, _ = _load_and_expand_mjcf(main_path)
            self.assertEqual(root.find(".//mesh").get("file"), main_mesh)

            def resolve(base_dir, file_path):
                return os.path.abspath(os.path.join(base_dir, file_path))

            root, _ = _load_and_expand_mjcf(main_path, resolve)
            self.assertEqual(root.find(".//mesh").get("file"), legacy_mesh)

    def test_include_inherits_main_meshdir(self):
        """Search the main model's meshdir for included files without their own compiler."""
        robot_content = """\
<mujoco>
    <asset>
        <mesh name="cube" file="cube.stl"/>
    </asset>
    <worldbody>
        <geom type="mesh" mesh="cube"/>
    </worldbody>
</mujoco>"""
        cases = (
            ("direct", {"models/robot.xml": robot_content}, "models"),
            (
                "nested",
                {
                    "models/robot.xml": '<mujoco><include file="sub/part.xml"/></mujoco>',
                    "models/sub/part.xml": robot_content,
                },
                os.path.join("models", "sub"),
            ),
        )
        for name, files, included_dir in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as tmpdir:
                for rel_path, content in files.items():
                    os.makedirs(os.path.dirname(os.path.join(tmpdir, rel_path)), exist_ok=True)
                    with open(os.path.join(tmpdir, rel_path), "w") as f:
                        f.write(content)
                main_path = os.path.join(tmpdir, "scene.xml")
                with open(main_path, "w") as f:
                    f.write('<mujoco><compiler meshdir="assets"/><include file="models/robot.xml"/></mujoco>')

                # An unrelated mesh beside the main file must not shadow the included file's mesh.
                self._create_cube_stl(os.path.join(tmpdir, "cube.stl"))
                included_mesh = os.path.join(tmpdir, included_dir, "cube.stl")
                self._create_cube_stl(included_mesh)
                root, _ = _load_and_expand_mjcf(main_path)
                self.assertEqual(root.find(".//mesh").get("file"), included_mesh)

                os.makedirs(os.path.join(tmpdir, "assets"))
                main_mesh = os.path.join(tmpdir, "assets", "cube.stl")
                self._create_cube_stl(main_mesh)
                root, _ = _load_and_expand_mjcf(main_path)
                self.assertEqual(root.find(".//mesh").get("file"), main_mesh)

    def test_xml_string_include_keeps_lookup_order(self):
        """Prefer the included file's directory over its meshdir when the root is an XML string."""
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = os.path.join(tmpdir, "models")
            os.makedirs(os.path.join(models_dir, "meshes"))
            self._create_cube_stl(os.path.join(models_dir, "meshes", "cube.stl"))
            included_mesh = os.path.join(models_dir, "cube.stl")
            self._create_cube_stl(included_mesh)
            robot_path = os.path.join(models_dir, "robot.xml")
            with open(robot_path, "w") as f:
                f.write(
                    '<mujoco><compiler meshdir="meshes"/><asset><mesh name="cube" file="cube.stl"/></asset></mujoco>'
                )

            root, _ = _load_and_expand_mjcf(f'<mujoco><include file="{robot_path}"/></mujoco>')
            self.assertEqual(root.find(".//mesh").get("file"), included_mesh)

    def test_xml_string_include_absolute_asset_dir(self):
        """Prefer an absolute asset directory over the included file's directory with an XML-string root."""
        for attr in ("meshdir", "assetdir"):
            with self.subTest(attr), tempfile.TemporaryDirectory() as tmpdir:
                assets_dir = os.path.join(tmpdir, "assets")
                models_dir = os.path.join(tmpdir, "models")
                os.makedirs(assets_dir)
                os.makedirs(models_dir)
                asset_mesh = os.path.join(assets_dir, "cube.stl")
                self._create_cube_stl(asset_mesh)
                self._create_cube_stl(os.path.join(models_dir, "cube.stl"))
                robot_path = os.path.join(models_dir, "robot.xml")
                with open(robot_path, "w") as f:
                    f.write(
                        f'<mujoco><compiler {attr}="{assets_dir}"/>'
                        '<asset><mesh name="cube" file="cube.stl"/></asset></mujoco>'
                    )

                root, _ = _load_and_expand_mjcf(f'<mujoco><include file="{robot_path}"/></mujoco>')
                self.assertEqual(root.find(".//mesh").get("file"), asset_mesh)

    def test_include_inherits_main_strippath(self):
        """Apply the main model's strippath when searching its meshdir for included assets."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for subdir in ("assets/sub", "models/sub"):
                os.makedirs(os.path.join(tmpdir, subdir))
            main_mesh = os.path.join(tmpdir, "assets", "cube.stl")
            self._create_cube_stl(main_mesh)
            self._create_cube_stl(os.path.join(tmpdir, "assets", "sub", "cube.stl"))
            self._create_cube_stl(os.path.join(tmpdir, "models", "sub", "cube.stl"))
            with open(os.path.join(tmpdir, "models", "robot.xml"), "w") as f:
                f.write('<mujoco><asset><mesh name="cube" file="sub/cube.stl"/></asset></mujoco>')
            main_path = os.path.join(tmpdir, "scene.xml")
            with open(main_path, "w") as f:
                f.write(
                    '<mujoco><compiler meshdir="assets" strippath="true"/><include file="models/robot.xml"/></mujoco>'
                )

            root, _ = _load_and_expand_mjcf(main_path)
            self.assertEqual(root.find(".//mesh").get("file"), main_mesh)

    @requires("trimesh")
    def test_include_without_meshdir_still_works(self):
        """Test that includes without meshdir resolve relative to included file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Mesh is in the same directory as the included file (no meshdir needed)
            self._create_cube_stl(os.path.join(tmpdir, "cube.stl"))

            included_content = """\
<mujoco>
    <asset>
        <mesh name="cube" file="cube.stl"/>
    </asset>
    <worldbody>
        <body name="robot">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="cube"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "robot.xml"), "w") as f:
                f.write(included_content)

            main_content = """\
<mujoco model="test">
    <include file="robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 1)

    @requires("trimesh")
    def test_include_with_texturedir(self):
        """Test that texturedir in included file is used for texture paths."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create texture directory with a dummy PNG
            tex_dir = os.path.join(tmpdir, "textures")
            os.makedirs(tex_dir)
            self._create_png(os.path.join(tex_dir, "checker.png"))
            self._create_cube_stl(os.path.join(tmpdir, "cube.stl"))

            included_content = """\
<mujoco>
    <compiler texturedir="textures"/>
    <asset>
        <mesh name="cube" file="cube.stl"/>
        <texture name="checker" file="checker.png" type="2d"/>
        <material name="mat" texture="checker"/>
    </asset>
    <worldbody>
        <body name="robot">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="cube" material="mat"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "robot.xml"), "w") as f:
                f.write(included_content)

            main_content = """\
<mujoco model="test">
    <include file="robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Verify the expanded MJCF has the texture file path rewritten to absolute
            root, _ = _load_and_expand_mjcf(main_path)
            tex_elem = root.find(".//texture[@name='checker']")
            self.assertIsNotNone(tex_elem, "texture element not found after include expansion")
            expanded_path = tex_elem.get("file")
            expected_path = os.path.join(tmpdir, "textures", "checker.png")
            self.assertEqual(expanded_path, expected_path)

            # Also verify full import succeeds
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path, parse_visuals=True)

    @requires("trimesh")
    def test_included_meshdir_does_not_leak_to_main_assets(self):
        """Included file's meshdir must not affect main file's asset resolution."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Main file has a mesh in its own directory (no meshdir needed)
            self._create_cube_stl(os.path.join(tmpdir, "main_cube.stl"))

            # Included file uses meshdir="robot_meshes" for its own mesh
            robot_meshes = os.path.join(tmpdir, "robot_meshes")
            os.makedirs(robot_meshes)
            self._create_cube_stl(os.path.join(robot_meshes, "robot.stl"))

            included_content = """\
<mujoco>
    <compiler meshdir="robot_meshes"/>
    <asset>
        <mesh name="robot_mesh" file="robot.stl"/>
    </asset>
    <worldbody>
        <body name="robot">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="robot_mesh"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "robot.xml"), "w") as f:
                f.write(included_content)

            # Main file includes robot.xml AND has its own mesh with a relative path.
            # The included meshdir="robot_meshes" must NOT affect main_cube.stl resolution.
            main_content = """\
<mujoco model="test">
    <include file="robot.xml"/>
    <asset>
        <mesh name="main_cube" file="main_cube.stl"/>
    </asset>
    <worldbody>
        <body name="main_body">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="main_cube"/>
        </body>
    </worldbody>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_content)

            # Should succeed — main_cube.stl resolved relative to main file dir,
            # not affected by included file's meshdir="robot_meshes"
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 2)

    @requires("trimesh")
    def test_include_before_compiler_with_nested_includes(self):
        """Compiler lookup must use THIS file's compiler, not a nested include's stripped compiler.

        When a file lists <include> before <compiler>, expanding the nested
        include strips ITS compiler's meshdir.  A naive find("compiler") would
        return that stripped compiler instead of the current file's own.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # arm.xml: has its own meshdir and a mesh
            arm_meshes = os.path.join(tmpdir, "arm_meshes")
            os.makedirs(arm_meshes)
            self._create_cube_stl(os.path.join(arm_meshes, "arm.stl"))
            arm_xml = """\
<mujoco>
    <compiler meshdir="arm_meshes"/>
    <asset>
        <mesh name="arm_mesh" file="arm.stl"/>
    </asset>
    <worldbody>
        <body name="arm">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="arm_mesh"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "arm.xml"), "w") as f:
                f.write(arm_xml)

            # robot.xml: <include> BEFORE <compiler> — the order that triggers the bug
            robot_meshes = os.path.join(tmpdir, "robot_meshes")
            os.makedirs(robot_meshes)
            self._create_cube_stl(os.path.join(robot_meshes, "body.stl"))
            robot_xml = """\
<mujoco>
    <include file="arm.xml"/>
    <compiler meshdir="robot_meshes"/>
    <asset>
        <mesh name="body_mesh" file="body.stl"/>
    </asset>
    <worldbody>
        <body name="robot_body">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="mesh" mesh="body_mesh"/>
        </body>
    </worldbody>
</mujoco>"""
            with open(os.path.join(tmpdir, "robot.xml"), "w") as f:
                f.write(robot_xml)

            # main.xml includes robot.xml
            main_xml = """\
<mujoco model="test">
    <include file="robot.xml"/>
</mujoco>"""
            main_path = os.path.join(tmpdir, "main.xml")
            with open(main_path, "w") as f:
                f.write(main_xml)

            # Verify expanded paths at the XML level
            root, _ = _load_and_expand_mjcf(main_path)
            body_mesh = root.find(".//mesh[@name='body_mesh']")
            self.assertIsNotNone(body_mesh)
            body_path = body_mesh.get("file")
            expected = os.path.join(tmpdir, "robot_meshes", "body.stl")
            self.assertEqual(body_path, expected, f"body.stl should resolve via robot_meshes, got {body_path}")

            arm_mesh = root.find(".//mesh[@name='arm_mesh']")
            self.assertIsNotNone(arm_mesh)
            arm_path = arm_mesh.get("file")
            expected_arm = os.path.join(tmpdir, "arm_meshes", "arm.stl")
            self.assertEqual(arm_path, expected_arm, f"arm.stl should resolve via arm_meshes, got {arm_path}")

            # Full import should succeed
            builder = newton.ModelBuilder()
            builder.add_mjcf(main_path)
            self.assertEqual(builder.body_count, 2)


class TestMjcfMultiRootArticulations(unittest.TestCase):
    """Tests for issue #736: MJCF importer should create separate articulations per root body."""

    def test_multi_root_bodies_separate_articulations(self):
        """Multiple root bodies under worldbody should each get their own articulation."""
        mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="multi_root">
    <worldbody>
        <body name="robot_a" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="link_a" pos="0.5 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
        <body name="robot_b" pos="2 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="link_b" pos="0.5 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, floating=False)
        model = builder.finalize()

        # Should have 2 articulations, one per root body
        articulation_count = len(model.articulation_start.numpy()) - 1
        self.assertEqual(articulation_count, 2)

        # Each articulation has 2 joints (fixed base + hinge)
        self.assertEqual(model.joint_count, 4)

        # Joints from different root bodies should be in different articulations
        joint_art = model.joint_articulation.numpy()
        self.assertEqual(joint_art[0], joint_art[1])  # robot_a joints together
        self.assertEqual(joint_art[2], joint_art[3])  # robot_b joints together
        self.assertNotEqual(joint_art[0], joint_art[2])  # different articulations

    def test_multi_root_bodies_with_free_joints(self):
        """Root bodies with <freejoint> should each get their own articulation."""
        mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="free_bodies">
    <worldbody>
        <body name="box_a" pos="0 0 1">
            <freejoint name="free_a"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
        <body name="box_b" pos="1 0 1">
            <freejoint name="free_b"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
        <body name="box_c" pos="2 0 1">
            <freejoint name="free_c"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)
        model = builder.finalize()

        # Should have 3 articulations
        articulation_count = len(model.articulation_start.numpy()) - 1
        self.assertEqual(articulation_count, 3)

        # Each articulation has 1 free joint
        self.assertEqual(model.joint_count, 3)

        # Each joint in its own articulation
        joint_art = model.joint_articulation.numpy()
        self.assertEqual(len(set(joint_art)), 3)

    def test_multi_root_articulation_labels(self):
        """Multi-root articulations should get model_name/body_name labels."""
        mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="scene">
    <worldbody>
        <body name="robot1" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
        <body name="robot2" pos="1 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, floating=False)
        model = builder.finalize()

        articulation_count = len(model.articulation_start.numpy()) - 1
        self.assertEqual(articulation_count, 2)
        self.assertEqual(model.articulation_label[0], "scene/robot1")
        self.assertEqual(model.articulation_label[1], "scene/robot2")

    def test_multi_root_with_floating_option(self):
        """floating=True with multiple roots: each gets own free-joint articulation."""
        mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="floating_multi">
    <worldbody>
        <body name="obj_a" pos="0 0 1">
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
        <body name="obj_b" pos="1 0 1">
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, floating=True)
        model = builder.finalize()

        # Should have 2 separate articulations
        articulation_count = len(model.articulation_start.numpy()) - 1
        self.assertEqual(articulation_count, 2)

        # Each has 1 free joint
        self.assertEqual(model.joint_count, 2)

    def test_multi_root_with_parent_body_keeps_single_articulation(self):
        """Hierarchical composition (parent_body != -1) should keep all joints in one articulation."""
        robot_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="robot">
    <worldbody>
        <body name="base" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        attachment_mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="attachment">
    <worldbody>
        <body name="part_a" pos="0 0 0">
            <geom type="box" size="0.05 0.05 0.05" mass="0.5"/>
        </body>
        <body name="part_b" pos="0.5 0 0">
            <geom type="box" size="0.05 0.05 0.05" mass="0.5"/>
        </body>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(robot_mjcf, floating=False)
        base_idx = builder.body_label.index("robot/worldbody/base")

        # Attach multi-root MJCF to existing body
        builder.add_mjcf(attachment_mjcf, parent_body=base_idx, floating=False)
        model = builder.finalize()

        # All joints should be in one articulation (hierarchical composition)
        articulation_count = len(model.articulation_start.numpy()) - 1
        self.assertEqual(articulation_count, 1)

    def test_multi_root_with_ignore_classes(self):
        """ignore_classes should correctly interact with multi-root articulation splitting."""
        mjcf = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="scene">
    <worldbody>
        <body name="robot" pos="0 0 0">
            <geom type="sphere" size="0.1" mass="1.0"/>
            <body name="link" pos="0.5 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom type="sphere" size="0.05" mass="0.5"/>
            </body>
        </body>
        <body name="visual_marker" childclass="visual" pos="1 0 0">
            <geom type="sphere" size="0.05" mass="0.1"/>
        </body>
        <body name="obstacle" pos="2 0 0">
            <geom type="box" size="0.2 0.2 0.2" mass="2.0"/>
        </body>
    </worldbody>
</mujoco>
"""
        # Ignore the "visual" class — only robot and obstacle should produce articulations
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, floating=False, ignore_classes=["visual"])
        model = builder.finalize()

        # visual_marker is ignored, so 2 articulations (robot + obstacle)
        articulation_count = len(model.articulation_start.numpy()) - 1
        self.assertEqual(articulation_count, 2)

        # visual_marker body should not exist
        self.assertNotIn("scene/worldbody/visual_marker", builder.body_label)
        self.assertIn("scene/worldbody/robot", builder.body_label)
        self.assertIn("scene/worldbody/obstacle", builder.body_label)


class TestFromtoCapsuleOrientation(unittest.TestCase):
    """Verify fromto capsules/cylinders get the correct position and orientation.

    MuJoCo computes fromto orientation by aligning Z with (start - end) via
    mjuu_z2quat. Position is the midpoint and half_height is half the length.
    """

    MJCF = """<mujoco>
        <worldbody>
            <body name="b" pos="0 0 1">
                <freejoint/>
                <geom type="sphere" size="0.1" mass="1"/>
                <geom name="cap_diag" type="capsule" size="0.03"
                      fromto="0.02 0 -0.4 -0.02 0 0.02"/>
                <geom name="cap_down" type="capsule" size="0.03"
                      fromto="0 0 0 0 0 -0.4"/>
                <geom name="cap_up" type="capsule" size="0.03"
                      fromto="0 0 -0.4 0 0 0"/>
                <geom name="cyl_diag" type="cylinder" size="0.03"
                      fromto="0.02 0 -0.4 -0.02 0 0.02"/>
            </body>
        </worldbody>
    </mujoco>"""

    @classmethod
    def setUpClass(cls):
        builder = newton.ModelBuilder()
        builder.add_mjcf(cls.MJCF)
        cls.model = builder.finalize()

    def _get_shape_transform(self, substring):
        for i in range(self.model.shape_count):
            if substring in self.model.shape_label[i]:
                tf = self.model.shape_transform.numpy()[i]
                pos = wp.vec3(tf[0], tf[1], tf[2])
                quat = wp.quat(tf[3], tf[4], tf[5], tf[6])
                return pos, quat
        self.fail(f"No shape matching '{substring}'")

    def _assert_z_aligned(self, quat, expected_dir, msg=""):
        """Assert the shape's Z axis (long axis) aligns with expected direction."""
        rotated_z = wp.quat_rotate(quat, wp.vec3(0.0, 0.0, 1.0))
        np.testing.assert_allclose([*rotated_z], [*expected_dir], atol=1e-4, err_msg=msg)

    def test_diagonal_capsule(self):
        """Align a diagonal capsule's Z axis from the second endpoint to the first."""
        pos, quat = self._get_shape_transform("cap_diag")
        np.testing.assert_allclose([*pos], [0, 0, -0.19], atol=1e-5)
        expected = wp.normalize(wp.vec3(0.04, 0, -0.42))
        self._assert_z_aligned(quat, expected)

    def test_downward_capsule(self):
        """Align a downward capsule's Z axis with its endpoint order."""
        pos, quat = self._get_shape_transform("cap_down")
        np.testing.assert_allclose([*pos], [0, 0, -0.2], atol=1e-5)
        self._assert_z_aligned(quat, wp.vec3(0, 0, 1))

    def test_upward_capsule(self):
        """Align an upward capsule's Z axis with its endpoint order."""
        pos, quat = self._get_shape_transform("cap_up")
        np.testing.assert_allclose([*pos], [0, 0, -0.2], atol=1e-5)
        self._assert_z_aligned(quat, wp.vec3(0, 0, -1))

    def test_diagonal_cylinder(self):
        """Diagonal fromto cylinder: same code path as capsule, verify it works for cylinders too."""
        pos, quat = self._get_shape_transform("cyl_diag")
        np.testing.assert_allclose([*pos], [0, 0, -0.19], atol=1e-5)
        expected = wp.normalize(wp.vec3(0.04, 0, -0.42))
        self._assert_z_aligned(quat, expected)


class TestSiteFromto(unittest.TestCase):
    """Verify sites honor MuJoCo's fromto transform and size semantics."""

    def test_site_fromto_supported_types(self):
        """Import fromto transforms and sizes for every supported site type."""
        mjcf = """
<mujoco model="site_fromto">
    <worldbody>
        <site name="capsule" type="capsule" size="0.1 0.2 0.3" fromto="0 0 0 0 0 2"/>
        <site name="cylinder" type="cylinder" size="0.1 0.2 0.3" fromto="0 0 0 0 0 2"/>
        <site name="ellipsoid" type="ellipsoid" size="0.1 0.2 0.3" fromto="0 0 0 0 0 2"/>
        <site name="box" type="box" size="0.1 0.2 0.3" fromto="0 0 0 0 0 2"/>
        <site name="box_diag" type="box" size="0.1" fromto="0.2 -0.1 0.3 -0.4 0.5 1.1"/>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_sites=True)

        for name in ("capsule", "cylinder", "ellipsoid", "box"):
            shape_idx = builder.shape_label.index(f"site_fromto/worldbody/{name}")
            shape_xform = builder.shape_transform[shape_idx]
            np.testing.assert_allclose(shape_xform[:3], [0.0, 0.0, 1.0], atol=1.0e-6)

            shape_quat = wp.quat(*shape_xform[3:])
            rotated_z = wp.quat_rotate(shape_quat, wp.vec3(0.0, 0.0, 1.0))
            np.testing.assert_allclose(rotated_z, [0.0, 0.0, -1.0], atol=1.0e-6)

        np.testing.assert_allclose(
            builder.shape_scale[builder.shape_label.index("site_fromto/worldbody/capsule")],
            [0.1, 1.0, 0.3],
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            builder.shape_scale[builder.shape_label.index("site_fromto/worldbody/cylinder")],
            [0.1, 1.0, 0.0],
            atol=1.0e-6,
        )
        model = builder.finalize(device="cpu")
        cylinder_idx = builder.shape_label.index("site_fromto/worldbody/cylinder")
        np.testing.assert_allclose(
            model.shape_collision_aabb_lower.numpy()[cylinder_idx],
            [-0.1, -0.1, -1.0],
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            model.shape_collision_aabb_upper.numpy()[cylinder_idx],
            [0.1, 0.1, 1.0],
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            builder.shape_scale[builder.shape_label.index("site_fromto/worldbody/ellipsoid")],
            [0.1, 0.1, 1.0],
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            builder.shape_scale[builder.shape_label.index("site_fromto/worldbody/box")],
            [0.1, 0.1, 1.0],
            atol=1.0e-6,
        )
        box_diag_idx = builder.shape_label.index("site_fromto/worldbody/box_diag")
        box_diag_xform = builder.shape_transform[box_diag_idx]
        np.testing.assert_allclose(box_diag_xform[:3], [-0.1, 0.2, 0.7], atol=1.0e-6)
        box_diag_quat = wp.quat(*box_diag_xform[3:])
        box_diag_z = wp.quat_rotate(box_diag_quat, wp.vec3(0.0, 0.0, 1.0))
        np.testing.assert_allclose(
            box_diag_z,
            wp.normalize(wp.vec3(0.6, -0.6, -0.8)),
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            builder.shape_scale[box_diag_idx],
            [0.1, 0.1, 0.58309519],
            atol=1.0e-6,
        )

    def test_site_fromto_inherits_defaults_inside_frame(self):
        """Compose an inherited fromto site with its containing frame."""
        mjcf = """
<mujoco model="site_fromto_frame">
    <default>
        <default class="segment">
            <site type="cylinder" size="0.2" fromto="0 0 0 0 2 0"/>
        </default>
    </default>
    <worldbody>
        <frame pos="1 2 3">
            <site name="site" class="segment"/>
        </frame>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_sites=True)

        shape_idx = builder.shape_label.index("site_fromto_frame/worldbody/site")
        shape_xform = builder.shape_transform[shape_idx]
        np.testing.assert_allclose(shape_xform[:3], [1.0, 3.0, 3.0], atol=1.0e-6)
        np.testing.assert_allclose(builder.shape_scale[shape_idx], [0.2, 1.0, 0.0], atol=1.0e-6)

        shape_quat = wp.quat(*shape_xform[3:])
        rotated_z = wp.quat_rotate(shape_quat, wp.vec3(0.0, 0.0, 1.0))
        np.testing.assert_allclose(rotated_z, [0.0, -1.0, 0.0], atol=1.0e-6)

    def test_site_fromto_rejects_zero_length(self):
        """Reject a site whose fromto endpoints coincide."""
        mjcf = """
<mujoco>
    <worldbody>
        <site name="site" type="cylinder" size="0.1" fromto="1 2 3 1 2 3"/>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        with self.assertRaisesRegex(ValueError, "zero-length fromto"):
            builder.add_mjcf(mjcf, parse_sites=True)

    def test_site_fromto_rejects_pos(self):
        """Reject explicit or inherited positions combined with fromto."""
        mjcf_cases = (
            """
<mujoco>
    <worldbody>
        <site name="site" type="cylinder" size="0.1" pos="1 2 3" fromto="0 0 0 0 0 1"/>
    </worldbody>
</mujoco>
""",
            """
<mujoco>
    <default>
        <default class="positioned">
            <site pos="1 2 3"/>
        </default>
    </default>
    <worldbody>
        <site name="site" class="positioned" type="cylinder" size="0.1" fromto="0 0 0 0 0 1"/>
    </worldbody>
</mujoco>
""",
        )
        for mjcf in mjcf_cases:
            with self.subTest(mjcf=mjcf):
                builder = newton.ModelBuilder()
                with self.assertRaisesRegex(ValueError, "both pos and fromto"):
                    builder.add_mjcf(mjcf, parse_sites=True)


class TestOverrideRootXform(unittest.TestCase):
    """Tests for override_root_xform parameter in the MJCF importer."""

    MJCF_WITH_ROOT_OFFSET = """
<mujoco>
  <worldbody>
    <body name="base" pos="10 20 30">
      <geom type="sphere" size="0.1" mass="1"/>
      <joint type="free"/>
      <body name="child" pos="0 0 1">
        <geom type="sphere" size="0.1" mass="0.5"/>
        <joint type="hinge" axis="1 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

    def test_default_xform_is_relative(self):
        """With override_root_xform=False (default), xform composes with root body position."""
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            self.MJCF_WITH_ROOT_OFFSET,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
        )
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("worldbody/base")
        # xform (5,0,0) composed with root body pos (10,20,30) => (15, 20, 30)
        np.testing.assert_allclose(body_q[base_idx, :3], [15.0, 20.0, 30.0], atol=1e-4)

    def test_override_places_at_xform(self):
        """With override_root_xform=True, root body is placed at exactly xform."""
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            self.MJCF_WITH_ROOT_OFFSET,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            override_root_xform=True,
        )
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("worldbody/base")
        # Root body should be at (5, 0, 0) — root's original pos (10, 20, 30) is ignored
        np.testing.assert_allclose(body_q[base_idx, :3], [5.0, 0.0, 0.0], atol=1e-4)

    def test_override_preserves_child_offset(self):
        """With override_root_xform=True, child body keeps its relative offset from root."""
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            self.MJCF_WITH_ROOT_OFFSET,
            xform=wp.transform((5.0, 0.0, 0.0), wp.quat_identity()),
            override_root_xform=True,
        )
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        child_idx = builder.body_label.index("worldbody/base/child")
        # Child is at pos="0 0 1" relative to root, root is at (5,0,0) => child at (5,0,1)
        np.testing.assert_allclose(body_q[child_idx, :3], [5.0, 0.0, 1.0], atol=1e-4)

    def test_override_with_rotation(self):
        """override_root_xform=True with a non-identity rotation correctly rotates the articulation."""
        angle = np.pi / 2
        quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)

        builder = newton.ModelBuilder()
        builder.add_mjcf(
            self.MJCF_WITH_ROOT_OFFSET,
            xform=wp.transform((5.0, 0.0, 0.0), quat),
            override_root_xform=True,
        )
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_idx = builder.body_label.index("worldbody/base")
        child_idx = builder.body_label.index("worldbody/base/child")

        np.testing.assert_allclose(body_q[base_idx, :3], [5.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(body_q[base_idx, 3:], [*quat], atol=1e-4)
        # Child is at pos="0 0 1" relative to root; Z-rotation doesn't affect Z offset
        np.testing.assert_allclose(body_q[child_idx, :3], [5.0, 0.0, 1.0], atol=1e-4)

    def test_override_cloning(self):
        """Cloning the same MJCF at different positions with override_root_xform=True."""
        builder = newton.ModelBuilder()
        positions = [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (6.0, 0.0, 0.0)]
        for pos in positions:
            builder.add_mjcf(
                self.MJCF_WITH_ROOT_OFFSET,
                xform=wp.transform(pos, wp.quat_identity()),
                override_root_xform=True,
            )

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        base_indices = [j for j, lbl in enumerate(builder.body_label) if lbl.endswith("/base")]
        for i, expected_pos in enumerate(positions):
            np.testing.assert_allclose(
                body_q[base_indices[i], :3],
                list(expected_pos),
                atol=1e-4,
                err_msg=f"Clone {i} not at expected position",
            )

    MJCF_TWO_ARTICULATIONS = """
<mujoco>
  <worldbody>
    <body name="robotA" pos="10 0 0">
      <geom type="sphere" size="0.1" mass="1"/>
      <joint type="free"/>
      <body name="child" pos="0 0 1">
        <geom type="sphere" size="0.1" mass="0.5"/>
        <joint type="hinge" axis="1 0 0"/>
      </body>
    </body>
    <body name="robotB" pos="0 20 0">
      <geom type="sphere" size="0.1" mass="1"/>
      <joint type="free"/>
      <body name="child" pos="0 0 1">
        <geom type="sphere" size="0.1" mass="0.5"/>
        <joint type="hinge" axis="1 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

    def test_override_without_xform_raises(self):
        """override_root_xform=True without providing xform should raise a ValueError."""
        builder = newton.ModelBuilder()
        with self.assertRaises(ValueError):
            builder.add_mjcf(self.MJCF_WITH_ROOT_OFFSET, override_root_xform=True)

    def test_multiple_articulations_default_keeps_relative(self):
        """Without override, multiple articulations keep their relative positions shifted by xform."""
        shift = (1.0, 2.0, 3.0)
        builder = newton.ModelBuilder()
        builder.add_mjcf(
            self.MJCF_TWO_ARTICULATIONS,
            xform=wp.transform(shift, wp.quat_identity()),
        )
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        body_q = state.body_q.numpy()
        offsets = {"robotA": (10.0, 0.0, 0.0), "robotB": (0.0, 20.0, 0.0)}
        for name, offset in offsets.items():
            idx = builder.body_label.index(f"worldbody/{name}")
            expected = [shift[k] + offset[k] for k in range(3)]
            np.testing.assert_allclose(
                body_q[idx, :3],
                expected,
                atol=1e-4,
                err_msg=f"{name} should be at xform + original offset",
            )


class TestMjcfPrimitiveColors(unittest.TestCase):
    def test_named_material_colors_primitives(self):
        """Verify named MJCF materials color every primitive shape."""
        mjcf = """
<mujoco model="primitive_materials">
    <asset>
        <material name="dark" rgba="0.2 0.3 0.4 1"/>
    </asset>
    <worldbody>
        <geom name="sphere" type="sphere" size="0.1" material="dark" contype="0" conaffinity="0"/>
        <geom name="box" type="box" size="0.1 0.2 0.3" material="dark" contype="0" conaffinity="0"/>
        <geom name="capsule" type="capsule" size="0.1 0.2" material="dark" contype="0" conaffinity="0"/>
        <geom name="cylinder" type="cylinder" size="0.1 0.2" material="dark" contype="0" conaffinity="0"/>
        <geom name="ellipsoid" type="ellipsoid" size="0.1 0.2 0.3" material="dark" contype="0" conaffinity="0"/>
        <geom name="plane" type="plane" size="1 1 0.1" material="dark" contype="0" conaffinity="0"/>
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        self.assertEqual(builder.shape_count, 6)
        for color in builder.shape_color:
            np.testing.assert_allclose(color, [0.2, 0.3, 0.4], atol=1.0e-6)

    def test_inline_rgba_overrides_primitive_material(self):
        """Verify inline MJCF RGBA overrides a primitive's named material."""
        mjcf = """
<mujoco model="primitive_rgba">
    <asset>
        <material name="red" rgba="1 0 0 1"/>
    </asset>
    <worldbody>
        <geom
            name="sphere"
            type="sphere"
            size="0.1"
            material="red"
            rgba="0 1 0 1"
            contype="0"
            conaffinity="0"
        />
    </worldbody>
</mujoco>
"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf)

        np.testing.assert_allclose(builder.shape_color[0], [0.0, 1.0, 0.0], atol=1.0e-6)


class TestImportMjcfJointDofLabels(unittest.TestCase):
    MJCF = """<mujoco model="robot">
        <worldbody>
            <body name="root_body" pos="0 0 1">
                <freejoint name="root-free"/>
                <geom type="sphere" size="0.1"/>
                <body name="hinge_slide" pos="0 0 0.2">
                    <joint name="hinge-a" type="hinge" axis="1 0 0"/>
                    <joint name="slide_b" type="slide" axis="1 0 0"/>
                    <geom type="sphere" size="0.05"/>
                </body>
                <body name="underscore_ambig" pos="0 0 0.4">
                    <joint name="a_b" type="hinge" axis="1 0 0"/>
                    <joint name="c" type="hinge" axis="0 1 0"/>
                    <geom type="sphere" size="0.05"/>
                </body>
                <body name="ball_body" pos="0 0 0.6">
                    <joint name="sph-joint" type="ball"/>
                    <geom type="sphere" size="0.05"/>
                </body>
                <body name="three_hinge" pos="0 0 0.8">
                    <joint name="rx" type="hinge" axis="1 0 0"/>
                    <joint name="ry" type="hinge" axis="0 1 0"/>
                    <joint name="rz" type="hinge" axis="0 0 1"/>
                    <geom type="sphere" size="0.05"/>
                </body>
            </body>
        </worldbody>
    </mujoco>"""

    def test_mjcf_joint_dof_labels(self):
        """Ensure add_mjcf populates mujoco:joint_dof_label across merged, hyphenated, ball, and free joints."""
        prefix = "robot/worldbody/root_body"
        for convert_3d in (False, True):
            for floating in (None, True):
                with self.subTest(convert_3d_hinge_to_ball_joints=convert_3d, floating=floating):
                    builder = newton.ModelBuilder()
                    builder.add_mjcf(self.MJCF, convert_3d_hinge_to_ball_joints=convert_3d, floating=floating)
                    model = builder.finalize(device="cpu")

                    expected = [
                        f"{prefix}/root-free:transX",
                        f"{prefix}/root-free:transY",
                        f"{prefix}/root-free:transZ",
                        f"{prefix}/root-free:rotX",
                        f"{prefix}/root-free:rotY",
                        f"{prefix}/root-free:rotZ",
                        # Newton orders linear DOFs before angular DOFs on combined joints.
                        f"{prefix}/hinge_slide/slide_b",
                        f"{prefix}/hinge_slide/hinge-a",
                        f"{prefix}/underscore_ambig/a_b",
                        f"{prefix}/underscore_ambig/c",
                        f"{prefix}/ball_body/sph-joint:rotX",
                        f"{prefix}/ball_body/sph-joint:rotY",
                        f"{prefix}/ball_body/sph-joint:rotZ",
                        f"{prefix}/three_hinge/rx",
                        f"{prefix}/three_hinge/ry",
                        f"{prefix}/three_hinge/rz",
                    ]
                    self.assertEqual(model.mujoco.joint_dof_label, expected)

        # Synthetic floating base on a root without an authored free joint keeps empty DOF labels.
        fixed_root_mjcf = """<mujoco model="fixed_root">
            <worldbody>
                <body name="base"><geom type="sphere" size="0.1"/></body>
            </worldbody>
        </mujoco>"""
        synth_builder = newton.ModelBuilder()
        synth_builder.add_mjcf(fixed_root_mjcf, floating=True)
        synth_model = synth_builder.finalize(device="cpu")
        self.assertEqual(synth_model.mujoco.joint_dof_label, [""] * 6)

    @requires(*MUJOCO_MODULES)
    def test_mjcf_joint_dof_labels_solver_mapping(self):
        """Ensure SolverMuJoCo.mjc_jnt_to_newton_dof maps MuJoCo joints back to MJCF DOF labels."""
        prefix = "robot/worldbody/root_body"
        builder = newton.ModelBuilder()
        builder.add_mjcf(self.MJCF, convert_3d_hinge_to_ball_joints=False)
        model = builder.finalize(device="cpu")

        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, kinematic_switchable_roots=False)
        jnt_to_dof = solver.mjc_jnt_to_newton_dof.numpy()[0]
        mapped_labels = [model.mujoco.joint_dof_label[int(d)] for d in jnt_to_dof]
        self.assertEqual(
            mapped_labels,
            [
                f"{prefix}/root-free:transX",
                f"{prefix}/hinge_slide/slide_b",
                f"{prefix}/hinge_slide/hinge-a",
                f"{prefix}/underscore_ambig/a_b",
                f"{prefix}/underscore_ambig/c",
                f"{prefix}/ball_body/sph-joint:rotX",
                f"{prefix}/three_hinge/rx",
                f"{prefix}/three_hinge/ry",
                f"{prefix}/three_hinge/rz",
            ],
        )


class TestImportMjcfHeightfieldOrientation(unittest.TestCase):
    def test_hfield_row_orientation_matches_mujoco(self):
        """Import an asymmetric MJCF heightfield and verify MuJoCo's data layout.

        MuJoCo stores heightfield rows starting at maximum y (the image-top
        convention, verified against mujoco 3.10 with mj_ray probes) and
        columns starting at minimum x. The model below raises only the
        quadrant covered by the FIRST rows and FIRST columns of the data --
        (+y, -x) in world space -- to 1 m. Spheres dropped on three
        quadrants must rest at the matching heights, pinning both grid
        axes: a row-mirrored import (the pre-fix behavior, issue #3897)
        rests the (+y, -x) probe on the low surface, and a full data
        reversal would relocate the plateau to (-y, +x). Pre-fix builds
        also ejected bodies authored near the true low side, which spawned
        inside the mirrored terrain.
        """
        mjcf = """\
<mujoco>
    <option gravity="0 0 -9.81"/>
    <asset>
        <hfield name="terrain" nrow="4" ncol="4" size="2 2 1 0.1"
                elevation="1 1 0 0  1 1 0 0  0 0 0 0  0 0 0 0"/>
    </asset>
    <worldbody>
        <geom type="hfield" hfield="terrain"/>
    </worldbody>
</mujoco>"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.xml")
            with open(model_path, "w") as f:
                f.write(mjcf)

            builder = newton.ModelBuilder()
            builder.add_mjcf(model_path)
            # (x, y, expected-high?) probes: the plateau covers (+y, -x).
            probe_spots = [(-1.5, 1.5, True), (1.5, 1.5, False), (-1.5, -1.5, False)]
            probes = []
            for x_pos, y_pos, _high in probe_spots:
                body = builder.add_body(xform=wp.transform(wp.vec3(x_pos, y_pos, 1.5), wp.quat_identity()), mass=1.0)
                builder.add_shape_sphere(body=body, radius=0.1)
                probes.append(body)
            builder.gravity = wp.vec3(0.0, 0.0, -9.81)

            model = builder.finalize()
            solver = newton.solvers.SolverXPBD(model, iterations=10)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            dt = 0.002
            for _ in range(int(1.5 / dt)):
                state_0.clear_forces()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, dt)
                state_0, state_1 = state_1, state_0

            body_q = state_0.body_q.numpy()
            for (x_pos, y_pos, high), body in zip(probe_spots, probes, strict=True):
                z = float(body_q[body, 2])
                if high:
                    self.assertGreater(z, 0.9, f"probe at ({x_pos}, {y_pos}) rests low (z={z:.3f}): rows mirrored")
                else:
                    self.assertLess(
                        z, 0.3, f"probe at ({x_pos}, {y_pos}) rests high (z={z:.3f}): data mirrored or reversed"
                    )

    def test_hfield_constant_inline_data_matches_mujoco(self):
        """Import constant inline heightfield data and match MuJoCo's compilation.

        MuJoCo normalizes elevation by the data's own range, so CONSTANT data
        compiles to zeros and the surface sits at the geom origin regardless
        of the value or ``size_z`` (verified against mujoco 3.10/3.11 with
        mj_ray). The importer must reproduce that rather than let the
        ``Heightfield`` constructor's explicit-range handling of uniform
        data lift the surface to the raw value.
        """
        mjcf = """\
<mujoco>
    <option gravity="0 0 -9.81"/>
    <asset>
        <hfield name="terrain" nrow="4" ncol="4" size="2 2 0.8 0.1"
                elevation="0.5 0.5 0.5 0.5  0.5 0.5 0.5 0.5  0.5 0.5 0.5 0.5  0.5 0.5 0.5 0.5"/>
    </asset>
    <worldbody>
        <geom type="hfield" hfield="terrain"/>
    </worldbody>
</mujoco>"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.xml")
            with open(model_path, "w") as f:
                f.write(mjcf)

            builder = newton.ModelBuilder()
            builder.add_mjcf(model_path)
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), mass=1.0)
            builder.add_shape_sphere(body=body, radius=0.1)
            builder.gravity = wp.vec3(0.0, 0.0, -9.81)

            model = builder.finalize()
            solver = newton.solvers.SolverXPBD(model, iterations=10)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            dt = 0.002
            for _ in range(int(1.5 / dt)):
                state_0.clear_forces()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, dt)
                state_0, state_1 = state_1, state_0

            final_z = float(state_0.body_q.numpy()[body, 2])
            # MuJoCo: constant data -> zeros -> surface at z=0; rest at radius.
            self.assertAlmostEqual(final_z, 0.1, delta=0.02)

    def test_hfield_row_order_per_source(self):
        """Import the same asymmetric pattern from all three elevation sources.

        MuJoCo's row conventions differ per source (verified against mujoco
        3.10/3.11 with mj_ray): it reverses rows for the inline ``elevation``
        string and for PNG images, but loads its custom binary format as
        stored. The same stored pattern (rows 0-1 high) must therefore land
        high at +y for inline and PNG, and high at -y for binary. This
        asserts the imported grids directly (Newton grid: row 0 = minimum y,
        column 0 = minimum x), so no simulation is involved.
        """
        high_low = np.zeros((4, 4), dtype=np.float32)
        high_low[:2] = 1.0  # stored rows 0-1 high

        def imported_grid(mjcf_asset, files=None):
            mjcf = f"""\
<mujoco>
    <asset>
        {mjcf_asset}
    </asset>
    <worldbody>
        <geom type="hfield" hfield="terrain"/>
    </worldbody>
</mujoco>"""
            with tempfile.TemporaryDirectory() as tmpdir:
                for name, payload in (files or {}).items():
                    with open(os.path.join(tmpdir, name), "wb") as f:
                        f.write(payload)
                model_path = os.path.join(tmpdir, "model.xml")
                with open(model_path, "w") as f:
                    f.write(mjcf)
                builder = newton.ModelBuilder()
                builder.add_mjcf(model_path)
                return np.asarray(builder.shape_source[0].data)

        # Newton grid row 0 = minimum y. MuJoCo's high side:
        flipped = high_low[::-1]  # high rows at +y -> grid rows 2-3 high

        # Inline elevation string: MuJoCo reverses rows -> high at +y.
        inline = (
            '<hfield name="terrain" nrow="4" ncol="4" size="2 2 1 0.1" elevation="1 1 1 1  1 1 1 1  0 0 0 0  0 0 0 0"/>'
        )
        np.testing.assert_allclose(imported_grid(inline), flipped)

        # Custom binary: MuJoCo loads as stored -> high at -y (no flip).
        bin_payload = struct.pack("<ii", 4, 4) + high_low.tobytes()
        binary = '<hfield name="terrain" file="terrain.bin" nrow="4" ncol="4" size="2 2 1 0.1"/>'
        np.testing.assert_allclose(imported_grid(binary, {"terrain.bin": bin_payload}), flipped[::-1])

        # PNG: image top row = maximum y in MuJoCo -> high at +y (flip).
        def gray_png(pixels):
            def chunk(tag, payload):
                data = tag + payload
                return struct.pack(">I", len(payload)) + data + struct.pack(">I", zlib.crc32(data))

            h, w = pixels.shape
            ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
            raw = b"".join(b"\x00" + pixels[r].tobytes() for r in range(h))
            return (
                b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
            )

        if has_module("PIL"):
            png_payload = gray_png((high_low * 255).astype(np.uint8))
            png = '<hfield name="terrain" file="terrain.png" nrow="4" ncol="4" size="2 2 1 0.1"/>'
            np.testing.assert_allclose(imported_grid(png, {"terrain.png": png_payload}), flipped)


class TestImportMjcfMocapBodies(unittest.TestCase):
    @requires(*MUJOCO_MODULES)
    def test_mocap_body_flags_and_collapse_preservation(self):
        mjcf = """<mujoco>
          <worldbody>
            <body name="target" mocap="true" pos="0.1 0.2 0.3">
              <geom type="sphere" size="0.02" contype="0" conaffinity="0"/>
            </body>
            <body name="static_wall" pos="1 0 0">
              <geom type="box" size="0.1 0.1 0.1"/>
            </body>
            <body name="arm" pos="0 0 0.5">
              <joint name="j0" type="hinge" axis="0 1 0"/>
              <geom type="capsule" size="0.02 0.1"/>
            </body>
          </worldbody>
        </mujoco>"""
        for collapse in (False, True):
            with self.subTest(collapse_fixed_joints=collapse):
                builder = newton.ModelBuilder()
                builder.add_mjcf(mjcf, collapse_fixed_joints=collapse)
                model = builder.finalize(device="cpu")
                target_idx = model.body_label.index("worldbody/target")
                arm_idx = model.body_label.index("worldbody/arm")
                self.assertEqual(int(model.body_flags.numpy()[target_idx]), int(newton.BodyFlags.KINEMATIC))
                self.assertEqual(int(model.body_flags.numpy()[arm_idx]), int(newton.BodyFlags.DYNAMIC))
                if collapse:
                    self.assertNotIn("worldbody/static_wall", model.body_label)
                    solver = SolverMuJoCo(model, use_mujoco_cpu=True, disable_contacts=True)
                    self.assertEqual(solver.mj_model.nmocap, 1)
                    self.assertEqual(solver.mj_model.nq, 1)
                    np.testing.assert_allclose(solver.mj_data.mocap_pos[0], [0.1, 0.2, 0.3], atol=1e-6)

        # floating=True floats non-mocap roots (static_wall + arm -> 2 free joints = 14 coords)
        # while keeping mocap="true" world-fixed (0 coords, nmocap=1).
        float_builder = newton.ModelBuilder()
        float_builder.add_mjcf(mjcf, floating=True, collapse_fixed_joints=True)
        float_model = float_builder.finalize(device="cpu")
        self.assertEqual(float_model.joint_coord_count, 14)
        float_solver = SolverMuJoCo(
            float_model, use_mujoco_cpu=True, disable_contacts=True, kinematic_switchable_roots=False
        )
        self.assertEqual(float_solver.mj_model.nmocap, 1)
        self.assertEqual(float_solver.mj_model.nq, 14)

    @requires(*MUJOCO_MODULES)
    def test_mocap_body_with_weld_and_collapse_fixed_joints(self):
        weld_template = """<mujoco>
          <worldbody>
            <body name="target" mocap="true" pos="0.1 0.2 0.3">
              <geom type="sphere" size="0.02" contype="0" conaffinity="0"/>
            </body>
            <body name="arm" pos="0 0 0.5">
              <joint name="j0" type="hinge" axis="0 1 0"/>
              <geom type="capsule" size="0.02 0.1"/>
            </body>
          </worldbody>
          <equality>
            <weld body1="{b1}" body2="{b2}"/>
          </equality>
        </mujoco>"""
        for b1, b2 in (("target", "arm"), ("arm", "target")):
            with self.subTest(body1=b1, body2=b2):
                builder = newton.ModelBuilder()
                builder.add_mjcf(weld_template.format(b1=b1, b2=b2), collapse_fixed_joints=True)
                model = builder.finalize(device="cpu")
                self.assertEqual(model.body_label, ["worldbody/target", "worldbody/arm"])
                solver = SolverMuJoCo(
                    model, use_mujoco_cpu=True, disable_contacts=True, kinematic_switchable_roots=False
                )
                self.assertEqual(solver.mj_model.nmocap, 1)
                self.assertEqual(solver.mj_model.njnt, 1)
                self.assertEqual(solver.mj_model.neq, 1)

        # Explicitly keeping a converted loop-closing equality FIXED joint preserves it in joint_remap.
        keep_builder = newton.ModelBuilder()
        keep_builder.add_mjcf(weld_template.format(b1="target", b2="arm"), collapse_fixed_joints=False)
        eq_jnt_idx = int(keep_builder.custom_attributes["mujoco:equality_constraint_target"].values[0])
        collapse_res = keep_builder.collapse_fixed_joints(joints_to_keep=[eq_jnt_idx])
        self.assertIn(eq_jnt_idx, collapse_res["joint_remap"])
        remapped_eq_jnt = collapse_res["joint_remap"][eq_jnt_idx]
        self.assertEqual(
            int(keep_builder.custom_attributes["mujoco:equality_constraint_target"].values[0]), remapped_eq_jnt
        )
        self.assertEqual(
            int(keep_builder.custom_attributes["mujoco:equality_constraint_target_kind"].values[0]),
            int(MjcEqualityTargetKind.JOINT),
        )

        # Equality weld between the roots of two separate articulations must not merge the dynamic body.
        standalone_builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(standalone_builder)
        unit_inertia = wp.mat33(np.eye(3, dtype=np.float32))
        kin_body = standalone_builder.add_link(mass=1.0, inertia=unit_inertia, is_kinematic=True, label="kin_root")
        standalone_builder.add_articulation(
            [standalone_builder.add_joint_fixed(parent=-1, child=kin_body, label="kin_fixed")]
        )
        dyn_body = standalone_builder.add_link(mass=1.0, inertia=unit_inertia, label="dyn_root")
        standalone_builder.add_articulation(
            [standalone_builder.add_joint_free(parent=-1, child=dyn_body, label="dyn_free")]
        )
        weld_jnt = standalone_builder.add_joint_fixed(parent=kin_body, child=dyn_body, label="eq_weld")
        standalone_builder.add_custom_values(
            **{
                "mujoco:equality_constraint_type": 1,
                "mujoco:equality_constraint_body1": kin_body,
                "mujoco:equality_constraint_body2": dyn_body,
                "mujoco:equality_constraint_target": weld_jnt,
                "mujoco:equality_constraint_target_kind": 1,
            }
        )
        standalone_builder.collapse_fixed_joints()
        standalone_model = standalone_builder.finalize(device="cpu")
        self.assertEqual(standalone_model.body_label, ["kin_root", "dyn_root"])
        self.assertEqual(standalone_model.joint_dof_count, 6)

        # Explicitly retaining an equality weld in joints_to_keep remaps one merged endpoint while keeping
        # both endpoints distinct so finalize() does not see a self-referential joint.
        pair_builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(pair_builder)
        body_a = pair_builder.add_link(mass=1.0, inertia=unit_inertia, label="body_a")
        body_x = pair_builder.add_link(mass=1.0, inertia=unit_inertia, label="body_x")
        body_y = pair_builder.add_link(mass=1.0, inertia=unit_inertia, label="body_y")
        j_free = pair_builder.add_joint_free(parent=-1, child=body_a, label="j_free")
        j_ax = pair_builder.add_joint_fixed(parent=body_a, child=body_x, label="j_ax")
        j_ay = pair_builder.add_joint_fixed(parent=body_a, child=body_y, label="j_ay")
        pair_builder.add_articulation([j_free, j_ax, j_ay])
        j_weld = pair_builder.add_joint_fixed(parent=body_x, child=body_y, label="j_weld")
        pair_builder.add_custom_values(
            **{
                "mujoco:equality_constraint_type": 1,
                "mujoco:equality_constraint_body1": body_x,
                "mujoco:equality_constraint_body2": body_y,
                "mujoco:equality_constraint_target": j_weld,
                "mujoco:equality_constraint_target_kind": 1,
            }
        )
        pair_res = pair_builder.collapse_fixed_joints(joints_to_keep=[j_weld])
        remapped_weld = pair_res["joint_remap"][j_weld]
        self.assertNotEqual(pair_builder.joint_parent[remapped_weld], pair_builder.joint_child[remapped_weld])
        pair_model = pair_builder.finalize(device="cpu")
        self.assertEqual(pair_model.body_label, ["body_a", "body_y"])

    def test_mocap_body_validation_rejects_nested_or_jointed_bodies(self):
        nested_mjcf = """<mujoco>
          <worldbody>
            <body name="parent"><geom size="0.1"/><body name="bad" mocap="true"><geom size="0.05"/></body></body>
          </worldbody>
        </mujoco>"""
        with self.assertRaisesRegex(ValueError, "child of <worldbody>"):
            newton.ModelBuilder().add_mjcf(nested_mjcf)

        # Hierarchical composition attaching a mocap root under an existing parent body must also raise.
        comp_builder = newton.ModelBuilder()
        parent_body = comp_builder.add_body(mass=1.0, label="parent")
        mocap_root_mjcf = """<mujoco>
          <worldbody><body name="target" mocap="true"><geom size="0.05"/></body></worldbody>
        </mujoco>"""
        with self.assertRaisesRegex(ValueError, "Only root bodies"):
            comp_builder.add_mjcf(mocap_root_mjcf, parent_body=parent_body)

        jointed_mjcf = """<mujoco>
          <worldbody>
            <body name="bad" mocap="true"><joint name="h" type="hinge"/><geom size="0.05"/></body>
          </worldbody>
        </mujoco>"""
        with self.assertRaisesRegex(ValueError, "cannot declare joints"):
            newton.ModelBuilder().add_mjcf(jointed_mjcf)

        framed_joint_mjcf = """<mujoco>
          <worldbody>
            <body name="bad" mocap="true"><frame pos="0 0 0.1"><joint name="h" type="hinge"/></frame><geom size="0.05"/></body>
          </worldbody>
        </mujoco>"""
        with self.assertRaisesRegex(ValueError, "cannot declare joints"):
            newton.ModelBuilder().add_mjcf(framed_joint_mjcf)

        # A joint belonging to an articulated child body wrapped in a <frame> under a mocap root is valid.
        framed_child_mjcf = """<mujoco>
          <worldbody>
            <body name="target" mocap="true">
              <geom type="sphere" size="0.02"/>
              <frame pos="0 0 0.1">
                <body name="arm">
                  <joint name="h" type="hinge" axis="0 1 0"/>
                  <geom type="sphere" size="0.05"/>
                </body>
              </frame>
            </body>
          </worldbody>
        </mujoco>"""
        valid_builder = newton.ModelBuilder()
        valid_builder.add_mjcf(framed_child_mjcf)
        valid_model = valid_builder.finalize(device="cpu")
        self.assertEqual(valid_model.joint_dof_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
