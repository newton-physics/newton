# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for :meth:`newton.SDF.save` and :meth:`newton.SDF.create_from_file`."""

import functools
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.geometry.sdf_texture import TextureSDFData, texture_sample_sdf
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices

_DESCRIPTOR_FIELDS = (
    "sdf_box_lower",
    "sdf_box_upper",
    "inv_sdf_dx",
    "voxel_size",
    "voxel_radius",
    "subgrid_size",
    "subgrid_size_f",
    "subgrid_samples_f",
    "fine_to_coarse",
    "num_subgrids",
    "subgrids_min_sdf_value",
    "subgrids_sdf_value_range",
    "scale_baked",
)


_FORMATS = ("uint16", "float32", "uint8")


def _sdf(device, texture_format: str = "uint16", paired_samples: bool = True) -> newton.SDF:
    """One cooked SDF per configuration, shared by the tests."""
    return _cooked_sdf(str(device), texture_format, paired_samples)


@functools.cache
def _cooked_sdf(device: str, texture_format: str, paired_samples: bool) -> newton.SDF:
    return newton.SDF.create_from_mesh(
        _make_mesh(),
        device=device,
        max_resolution=32,
        margin=0.02,
        shape_margin=0.004,
        texture_format=texture_format,
        paired_samples=paired_samples,
    )


def _assert_same_sdf(loaded: newton.SDF, sdf: newton.SDF, device) -> None:
    """Both SDFs sample bit-identically and kernels see the same grid parameters."""
    points = _points()
    np.testing.assert_array_equal(_sample(loaded, points, device), _sample(sdf, points, device))
    # Warp structs keep assigned Python floats and round them to float32 only when passed to a kernel.
    for field in _DESCRIPTOR_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(loaded.texture_data, field), dtype=np.float32),
            np.asarray(getattr(sdf.texture_data, field), dtype=np.float32),
            err_msg=field,
        )
    np.testing.assert_array_equal(
        loaded.texture_data.subgrid_start_slots.numpy(), sdf.texture_data.subgrid_start_slots.numpy()
    )


def _make_mesh() -> newton.Mesh:
    """A closed, slightly irregular mesh so the SDF has a non-trivial narrow band."""
    return newton.Mesh.create_sphere(0.3, num_latitudes=12, num_longitudes=16, compute_inertia=False)


@wp.kernel
def _sample_sdf_kernel(sdf: TextureSDFData, points: wp.array[wp.vec3], out: wp.array[float]) -> None:
    tid = wp.tid()
    out[tid] = texture_sample_sdf(sdf, points[tid])


def _sample(sdf: newton.SDF, points: np.ndarray, device) -> np.ndarray:
    pts = wp.array(points.astype(np.float32), dtype=wp.vec3, device=device)
    out = wp.zeros(len(points), dtype=float, device=device)
    wp.launch(_sample_sdf_kernel, dim=len(points), inputs=[sdf.texture_data, pts, out], device=device)
    return out.numpy()


def _points(n: int = 512) -> np.ndarray:
    return np.random.default_rng(0).uniform(-0.4, 0.4, size=(n, 3))


class _TempDir:
    def __enter__(self) -> Path:
        self.path = Path(tempfile.mkdtemp(prefix="newton_sdf_save_load_"))
        return self.path

    def __exit__(self, *exc) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def test_round_trip_is_exact(test, device):
    """A loaded SDF samples bit-identically and keeps grid parameters and metadata, for every texture format."""
    for texture_format in _FORMATS:
        sdf = _sdf(device, texture_format)
        with _TempDir() as folder:
            sdf.save(folder / "sphere.npz")
            loaded = newton.SDF.create_from_file(folder / "sphere.npz", device=device)
        _assert_same_sdf(loaded, sdf, device)
        test.assertEqual(loaded.shape_margin, 0.004)
        test.assertEqual(loaded._construction_padding, 0.02)
        test.assertFalse(bool(loaded.texture_data.scale_baked))
    # A negative shape margin and an unknown construction padding are kept as they are.
    sdf = newton.SDF.create_from_data(texture_data=_sdf(device).texture_data, shape_margin=-0.004)
    with _TempDir() as folder:
        sdf.save(folder / "sphere.npz")
        loaded = newton.SDF.create_from_file(folder / "sphere.npz", device=device)
    test.assertEqual(loaded.shape_margin, -0.004)
    test.assertIsNone(loaded._construction_padding)


def test_texture_layouts_save_and_load_alike(test, device):
    """Paired and scalar texture layouts save the same content, load into either layout and save again."""
    paired, scalar = _sdf(device, paired_samples=True), _sdf(device, paired_samples=False)
    with _TempDir() as folder:
        paired.save(folder / "paired.npz")
        scalar.save(folder / "scalar.npz")
        for layout in (True, False):
            loaded = newton.SDF.create_from_file(folder / "scalar.npz", device=device, paired_samples=layout)
            # A device without paired-sample support resolves a paired request to scalar, as when building.
            resolved = layout and bool(paired.texture_data.paired_samples)
            test.assertEqual(bool(loaded.texture_data.paired_samples), resolved)
            test.assertEqual(loaded.texture_data.coarse_texture.num_channels, 2 if resolved else 1)
            test.assertEqual(loaded.texture_data.subgrid_texture.num_channels, 2 if resolved else 1)
            np.testing.assert_array_equal(_sample(loaded, _points(), device), _sample(paired, _points(), device))
            loaded.save(folder / "scalar.npz")  # replaces the existing file
        with np.load(folder / "paired.npz") as a, np.load(folder / "scalar.npz") as b:
            test.assertEqual(sorted(a.files), sorted(b.files))
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def test_round_trip_baked_scale(test, device):
    """An SDF with baked shape scale keeps ``scale_baked`` and its field."""
    sdf = newton.SDF.create_from_mesh(_make_mesh(), device=device, max_resolution=16, scale=(2.0, 1.0, 0.5))
    with _TempDir() as folder:
        sdf.save(folder / "scaled.npz")
        loaded = newton.SDF.create_from_file(folder / "scaled.npz", device=device)
    test.assertTrue(bool(loaded.texture_data.scale_baked))
    _assert_same_sdf(loaded, sdf, device)


def test_save_failures_raise(test, device):
    """Saving raises for an SDF without texture data and for an unwritable target."""
    with _TempDir() as folder:
        empty = newton.SDF.create_from_data()
        with test.assertRaisesRegex(ValueError, "no texture data"):
            empty.save(folder / "empty.npz")
        (folder / "taken.npz").mkdir()
        with test.assertRaises(OSError):
            _sdf(device).save(folder / "taken.npz")
        with test.assertRaises(OSError):
            _sdf(device).save(folder / "missing" / "sdf.npz")


def test_load_rejects_invalid_files(test, device):
    """Files not written by ``save``, of another format version, or damaged raise ``ValueError``."""
    with _TempDir() as folder:
        with test.assertRaises(FileNotFoundError):
            newton.SDF.create_from_file(folder / "absent.npz", device=device)
        _sdf(device).save(folder / "good.npz")
        with np.load(folder / "good.npz") as archive:
            good = {name: archive[name] for name in archive.files}

        def rejects(message: str, **changes) -> None:
            arrays = {name: value for name, value in {**good, **changes}.items() if value is not None}
            np.savez(folder / "bad.npz", **arrays)
            with test.assertRaisesRegex(ValueError, message):
                newton.SDF.create_from_file(folder / "bad.npz", device=device)

        rejects("not written by SDF.save", __kind__=np.asarray("something_else"))
        rejects("not written by SDF.save", __kind__=None)
        rejects("format version 99", __format_version__=np.asarray(99, dtype=np.int32))
        rejects("format version 1.5", __format_version__=np.asarray(1.5))
        rejects("format version", __format_version__=np.asarray([1, 1], dtype=np.int32))
        rejects("lacks voxel_size", voxel_size=None)
        rejects("coarse_sdf has dtype", coarse_sdf=good["coarse_sdf"].astype(np.int32))
        rejects("inv_sdf_dx has dtype", inv_sdf_dx=good["inv_sdf_dx"][:2])
        rejects("voxel_radius is not finite", voxel_radius=np.asarray(np.inf, dtype=np.float32))
        rejects("coarse_sdf does not match", coarse_sdf=good["coarse_sdf"][:-1])
        rejects("must be positive", subgrid_size=np.asarray(0, dtype=np.int32))
        rejects("subgrid_size has dtype", subgrid_size=np.asarray(2**62 - 1, dtype=np.int64))
        rejects("voxel_size has dtype", voxel_size=np.full(3, 1e-300))
        rejects("subgrid_data has dtype", subgrid_data=good["subgrid_data"].astype(np.uint32))
        rejects("must be positive", inv_sdf_dx=-good["inv_sdf_dx"])
        rejects("must exceed sdf_box_lower", sdf_box_upper=good["sdf_box_lower"])
        rejects(
            "grid is empty",
            subgrid_start_slots=good["subgrid_start_slots"][:0],
            coarse_sdf=good["coarse_sdf"][:, :, :1],
        )
        rejects("must be finite and >= 0", construction_padding=np.asarray(-0.01))
        rejects("subgrid_data is too small", subgrid_data=good["subgrid_data"][:1, :1, :1])
        rejects("subgrid_start_slots has dtype", subgrid_start_slots=good["subgrid_start_slots"].astype(np.uint64))

        for name, content in (
            ("empty.npz", b""),
            ("array.npy", None),
            ("truncated.npz", (folder / "good.npz").read_bytes()[:2000]),
        ):
            if content is None:
                np.save(folder / name, np.zeros(3))
            else:
                (folder / name).write_bytes(content)
            with test.assertRaisesRegex(ValueError, "not a readable SDF file"):
                newton.SDF.create_from_file(folder / name, device=device)

        # A member that is not a NumPy array.
        with zipfile.ZipFile(folder / "good.npz", "a") as archive:
            archive.writestr("extra.npy", b"not an array")
        with test.assertRaisesRegex(ValueError, "not a readable SDF file"):
            newton.SDF.create_from_file(folder / "good.npz", device=device)


def test_load_requires_cuda(test, device):
    """Loading onto the CPU raises: texture SDFs need CUDA."""
    with _TempDir() as folder:
        _sdf(device).save(folder / "sdf.npz")
        with test.assertRaisesRegex(RuntimeError, "CUDA"):
            newton.SDF.create_from_file(folder / "sdf.npz", device="cpu")


def test_loaded_sdf_drives_hydroelastic_shapes(test, device):
    """A mesh with a loaded SDF works as a hydroelastic shape in a model."""
    mesh = _make_mesh()
    with _TempDir() as folder:
        _sdf(device).save(folder / "sdf.npz")
        loaded = newton.SDF.create_from_file(folder / "sdf.npz", device=device)
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, margin=0.0, gap=0.005)
    for z in (0.0, 0.55):
        body = builder.add_body(xform=wp.transform((0.0, 0.0, z), wp.quat_identity()))
        shape_mesh = newton.Mesh(mesh.vertices, mesh.indices, compute_inertia=False, sdf=loaded)
        builder.add_shape_mesh(body, mesh=shape_mesh, cfg=cfg)
    with wp.ScopedDevice(device):
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


class TestSDFSaveLoad(unittest.TestCase):
    pass


_devices = get_cuda_test_devices()
for _test in (
    test_round_trip_is_exact,
    test_texture_layouts_save_and_load_alike,
    test_round_trip_baked_scale,
    test_save_failures_raise,
    test_load_rejects_invalid_files,
    test_load_requires_cuda,
    test_loaded_sdf_drives_hydroelastic_shapes,
):
    add_function_test(TestSDFSaveLoad, _test.__name__, _test, devices=_devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
