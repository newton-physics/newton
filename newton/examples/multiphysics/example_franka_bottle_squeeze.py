# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Squeeze a water bottle with a Franka and retain the dents between grips.

The PET shell combines VBD bending and experimental membrane plasticity.
The prescribed arm squeezes a 0.3 mm shell with a thicker neck. Elastic
constants and yield strain approximate PET. Plastic stretch is capped at 5%
for this demonstration. The base is pinned and shell self-weight is neglected.

An example-local XPBD density solve advances 32,000 water particles. Each
substep projects them against the current shell, then VBD takes the opposite
contact impulses as external loads. This explicit coupling assumes small steps.
Physics runs in a CUDA graph. The viewer reconstructs the liquid separately.

Success criteria:
- The plates squeeze the sidewall at three heights and clear the lip between grips.
- The open bottle stays fixed at the base and retains creases after release.
- The water moves with the wall and its reconstructed surface remains visible.

Runs:
- `python -m newton.examples franka_bottle_squeeze`
"""

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.utils
from newton.examples.multiphysics._bottle_water import Water
from newton.solvers import SolverVBD

_SEGMENTS = 40
_FPS = 60
_SUBSTEPS = 12


def _add_bottle(builder):
    """Build an open surface of revolution with a pinned bottom and thicker finish."""
    theta = np.arange(_SEGMENTS) * (2.0 * np.pi / _SEGMENTS)
    z = np.r_[np.linspace(0.0, 0.16, 33), 0.167, 0.174, 0.181, 0.188, 0.192, 0.195, 0.200, 0.205, 0.208, 0.210]
    radius = np.interp(z, [0, 0.015, 0.16, 0.174, 0.188, 0.210], [0.030, 0.032, 0.032, 0.025, 0.012, 0.012])
    radius[4:32] += 0.0005 * np.cos(z[4:32] * (2 * np.pi / 0.025))
    radius[-6] += 0.002
    radius[-1] += 0.001
    x = radius[:, None] * np.cos(theta)
    y = radius[:, None] * np.sin(theta)
    points = np.stack((x, y, np.broadcast_to(z[:, None], x.shape)), axis=-1).reshape(-1, 3)
    points = np.vstack((points, np.zeros(3)))
    rings = np.arange(len(points) - 1).reshape(-1, _SEGMENTS)
    a, b = rings[:-1].ravel(), np.roll(rings[:-1], -1, axis=1).ravel()
    c, d = a + _SEGMENTS, b + _SEGMENTS
    sides = np.vstack((np.c_[a, b, c], np.c_[b, d, c]))
    bottom = np.c_[rings[0], np.full(_SEGMENTS, len(points) - 1), np.roll(rings[0], -1)]
    triangles = np.vstack((sides, bottom))

    # Integrate the plane-stress material through the local wall thickness.
    young, poisson, density = 3.0e9, 0.38, 1380.0
    yield_strain = 55.0e6 / young
    builder.add_cloth_mesh(
        pos=(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=(0.0, 0.0, 0.0),
        vertices=points.tolist(),
        indices=triangles.flatten().tolist(),
        density=0.0,
        tri_kd=1.0e-5,
        validate_mesh=True,
        custom_attributes_triangles={
            "vbd:tri_membrane_yield_strain": yield_strain,
            "vbd:tri_membrane_plastic_stretch_bounds": wp.vec2(0.95, 1.05),
        },
    )
    thickness = np.interp(points[:, 2], [0.174, 0.19], [0.0003, 0.0016])
    t = thickness[triangles].mean(axis=1)
    material = np.asarray(builder.tri_materials)
    material[:, 0] = young * t / (2.0 * (1.0 + poisson))
    material[:, 1] = young * t * poisson / (1.0 - poisson**2)
    builder.tri_materials = material.tolist()
    masses = density * t * np.asarray(builder.tri_areas) / 3.0
    mass = np.bincount(triangles.flatten(), weights=masses.repeat(3))
    mass[points[:, 2] == 0.0] = 0.0
    builder.particle_mass = mass.tolist()
    builder.particle_radius = (0.5 * thickness).tolist()

    # Convert flexural rigidity and yield curvature to per-hinge coefficients
    # using the sum of the two triangle heights divided by three.
    edge = np.asarray(builder.edge_indices)
    interior = (edge[:, :2] >= 0).all(axis=1)
    i, j, k, l = edge[interior].T
    axis = points[l] - points[k]
    double_area = [np.linalg.norm(np.cross(points[v] - points[k], axis), axis=1) for v in (i, j)]
    width = sum(double_area) / (3.0 * np.linalg.norm(axis, axis=1))
    t = 0.5 * (thickness[k] + thickness[l])
    stiffness = np.zeros((len(edge), 2))
    stiffness[interior, 0] = young * t**3 / (12.0 * (1.0 - poisson**2) * width)
    stiffness[interior, 1] = 1.0e-5
    builder.edge_bending_properties = stiffness.tolist()
    builder.custom_attributes["vbd:edge_bending_yield_angle"].values = dict(
        zip(np.flatnonzero(interior), 2.0 * yield_strain * width / t, strict=True)
    )

    # Use the label in place of these faces to avoid overlapping surfaces.
    face_z = points[triangles, 2]
    label = (face_z.min(axis=1) >= 0.035) & (face_z.max(axis=1) <= 0.075)
    band = triangles[label]
    u = np.unwrap((band % _SEGMENTS) * (2 * np.pi / _SEGMENTS), axis=1) * (2 / np.pi)
    uv = np.stack((u, (points[band, 2] - 0.035) / 0.04), axis=-1)
    builder.add_deformable_visual_mesh(
        points[band.ravel()],
        np.arange(band.size),
        kind="particle",
        parent=band.ravel(),
        uvs=uv.reshape(-1, 2),
        texture=newton.examples.get_asset("bottle_label.png"),
    )
    return z, radius, triangles[~label]


def _motion():
    # FR3 joint angles [rad] from IK for each grip and its raised approach.
    # Grip yaw and height are (60°, 112 mm), (120°, 130 mm) and (0°, 94 mm).
    grips = [
        [1.49277, -1.62244, -1.95992, -2.29016, 0.28999, 2.70697, -1.42398],
        [2.06100, -1.58253, -1.95002, -1.36870, -0.02388, 1.34207, -1.16953],
        [1.99753, -1.78370, -2.18697, -2.31119, -0.66261, 4.47187, -0.49891],
    ]
    raised = [
        [1.41222, -1.45436, -1.66240, -2.43580, 0.39367, 2.76596, -1.19872],
        [1.96720, -1.42664, -1.79934, -1.51096, 0.11291, 1.35486, -1.00756],
        [1.88212, -1.78370, -1.70249, -2.59314, -0.19572, 4.47817, -0.90224],
    ]
    keys = []
    for i, grip in enumerate(grips):
        if i:
            keys.append((2.0, raised[i], 0.04))
        keys.extend(
            [
                (0.8 if i else 0.0, grip, 0.04),
                (0.25, grip, 0.04),
                (0.7, grip, 0.017),
                (0.35, grip, 0.017),
                (0.7, grip, 0.04),
                (0.8, raised[i], 0.04),
            ]
        )
    keys.append((0.6, raised[-1], 0.04))
    poses = np.array([[*arm, gap, gap] for _, arm, gap in keys])
    times = np.cumsum([duration for duration, _, _ in keys])
    sample = np.arange(round(times[-1] * _FPS) * _SUBSTEPS + 1) / (_FPS * _SUBSTEPS)
    idx = np.searchsorted(times[1:-1], sample)
    u = ((sample - times[idx]) / (times[idx + 1] - times[idx]))[:, None]
    return poses[idx] + u * u * (3.0 - 2.0 * u) * (poses[idx + 1] - poses[idx])


@wp.kernel
def _drive(step: wp.array[int], path: wp.array2d[float], dt: float, q: wp.array[float], qd: wp.array[float]):
    frame = wp.min(step[0], path.shape[0] - 1)
    target = wp.min(frame + 1, path.shape[0] - 1)
    for j in range(9):
        q[j] = path[target, j]
        qd[j] = (q[j] - path[frame, j]) / dt
    step[0] = target


@wp.kernel
def _drag(v: wp.array[wp.vec3], dt: float):
    i = wp.tid()
    v[i] *= wp.exp(-8.0 * dt)


class Example:
    def __init__(self, viewer, args):
        if not wp.get_device().is_cuda:
            raise RuntimeError("Franka bottle squeeze requires CUDA for graph capture and water reconstruction.")
        self.viewer = viewer
        self.dt = 1.0 / (_FPS * _SUBSTEPS)
        self.frame = 0
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverVBD.register_custom_attributes(builder)
        asset = newton.utils.download_asset("franka_emika_panda")
        builder.add_urdf(
            str(asset / "urdf/fr3_franka_hand.urdf"),
            xform=wp.transform((-0.55, 0.0, 0.0), wp.quat_identity()),
            floating=False,
            enable_self_collisions=False,
            collapse_fixed_joints=True,
        )
        # Prescribed links need no rigid contacts. Only the plates contact the shell.
        builder.shape_flags = [flags & int(newton.ShapeFlags.VISIBLE) for flags in builder.shape_flags]
        plate = builder.ShapeConfig(has_shape_collision=False)
        for finger in ("leftfinger", "rightfinger"):
            builder.add_shape_box(
                builder.body_label.index(f"fr3/fr3_{finger}"),
                xform=wp.transform((0.0, 0.0015, 0.04525), wp.quat_identity()),
                cfg=plate,
                hx=0.030,
                hy=0.0015,
                hz=0.024,
                color=(0.32, 0.38, 0.43),
            )
        builder.add_shape_box(
            -1,
            xform=wp.transform((-0.2, 0.0, -0.031), wp.quat_identity()),
            cfg=builder.ShapeConfig(has_shape_collision=False, has_particle_collision=False),
            hx=0.72,
            hy=0.52,
            hz=0.03,
            color=(0.15, 0.20, 0.24),
        )
        heights, radii, sides = _add_bottle(builder)
        builder.color(include_bending=True)
        self.model = builder.finalize()
        self.model.soft_contact_ke = 2.0e6
        self.model.soft_contact_kd = 50.0
        self.model.soft_contact_mu = 0.45
        self.control = self.model.control()
        self.solver = SolverVBD(
            self.model,
            iterations=24,
            integrate_with_external_rigid_solver=True,
            particle_enable_bending_plasticity=True,
            particle_enable_self_contact=True,
            particle_self_contact_margin=0.0003,
            particle_self_contact_gap=0.0002,
            dat_conservative_bound_relaxation=0.50,
            collision_frequency_type={
                SolverVBD.CollisionSlot.SOFT_SELF_CONTACT: SolverVBD.CollisionFrequencyType.PRE_INIT
            },
            particle_rest_shape_contact_exclusion_radius=0.0008,
        )
        self.collision_pipeline = newton.CollisionPipeline(self.model, soft_contact_gap=0.0015)
        self.contacts = self.collision_pipeline.contacts()
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        path = _motion()
        self.path = wp.array(path, dtype=float)
        self.counter = wp.zeros(1, dtype=int)
        self.state_0.joint_q.assign(path[0].astype(np.float32))
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.water = Water(heights, radii)
        self.walls = [
            wp.Mesh(points=s.particle_q, indices=self.model.tri_indices.flatten()) for s in (self.state_0, self.state_1)
        ]
        self.surface = newton.geometry.ParticleSurface(
            voxel_size=0.001,
            smooth_lambda=0.0,
            surface_method="particle_sdf",
            field_smooth_iterations=1,
            max_grid_cells=3_000_000,
        )
        # Leave headroom between the reconstructed surface and the contact radius.
        self.radii = wp.full(len(self.water.x), 0.00155, dtype=float)
        self.viewer.set_model(self.model)
        self.viewer.show_particles = False
        self.viewer.show_triangles = False
        if getattr(viewer, "show_deformable_visual_meshes", False):
            self.sides = wp.array(sides.ravel(), dtype=int)
        else:
            self.sides = self.model.tri_indices.flatten()
        self.viewer.set_camera(pos=wp.vec3(0.156, 0.305, 0.231), pitch=-18.0, yaw=-118.0)
        # Capture both directions of the state swap so replay starts on the same buffers.
        with wp.ScopedCapture() as capture:
            self._simulate_pair()
        self.graph = capture.graph

    def _simulate_pair(self):
        """Advance two coupled substeps, each reading its own VBD history and wall mesh."""
        for mesh in self.walls:
            a, b = self.state_0, self.state_1
            wp.launch(_drive, 1, inputs=[self.counter, self.path, self.dt, b.joint_q, b.joint_qd])
            newton.eval_fk(self.model, b.joint_q, b.joint_qd, b)
            a.clear_forces()
            wp.launch(_drag, self.model.particle_count, inputs=[a.particle_qd, self.dt])
            self.water.step(mesh, a.particle_f, self.dt)
            self.collision_pipeline.collide(a, self.contacts)
            self.solver.step(a, b, self.control, self.contacts, self.dt)
            self.state_0, self.state_1 = b, a

    def step(self):
        for _ in range(_SUBSTEPS // 2):
            wp.capture_launch(self.graph)
        self.frame += 1

    def render(self):
        self.viewer.begin_frame(self.frame / _FPS)
        self.viewer.log_state(self.state_0)
        self.viewer.log_mesh(
            "/pet", self.state_0.particle_q, self.sides, color=(0.73, 0.87, 0.99), opacity=0.29, roughness=0.1
        )
        vertices, indices, normals = self.surface.extract(self.water.x, self.radii).to_arrays()
        if vertices is not None:
            self.viewer.log_mesh(
                "/water",
                vertices,
                indices,
                normals,
                color=(0.10, 0.46, 0.79),
                opacity=0.64,
                roughness=0.08,
                dynamic=True,
            )
        self.viewer.end_frame()

    def test_final(self):
        shell = self.state_0.particle_q.numpy()
        rest = self.model.particle_q.numpy()
        water = self.water.x.numpy()
        assert np.isfinite(shell).all() and np.isfinite(water).all(), "Nonfinite shell or water positions"
        fixed = self.model.particle_inv_mass.numpy() == 0.0
        np.testing.assert_allclose(shell[fixed], rest[fixed], atol=1.0e-6)
        assert np.max(np.linalg.norm(water[:, :2], axis=1)) < 0.05, "Water escaped the sidewall"
        if self.frame >= _FPS:
            # The last substep read state_1 and wrote the new histories to state_0.
            assert np.any(self.state_1.particle_f.numpy()[~fixed]), "No water load on the free shell"
            vbd = self.state_0.vbd
            assert np.max(np.abs(vbd.edge_plastic_angle.numpy())) > 0.01, "No permanent crease"
            metric = vbd.tri_membrane_plastic_metric.numpy()
            assert np.max(np.abs(metric - (1, 0, 1))) > 0.001, "No permanent membrane strain"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=876)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
