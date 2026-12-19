# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for massless routed tendons.

These tests cover route geometry, stretch response, capstan friction, material
transfer, and dynamic roller activation.
"""

import math
import sys
import unittest
import warnings
from itertools import pairwise

import numpy as np
import warp as wp

import newton
from newton import Axis, NewtonWarning, TendonGuideFlags, TendonGuideType
from newton._src.solvers.tendon_kernels import (
    TendonElasticity,
    _split_free_material,
    _tendon_segment_attachment_points,
    signed_arc_length,
    tangent_point_circle,
    tendon_segment_length_rate,
)
from newton._src.solvers.tendon_state import _segment_attachment_points_np
from newton._src.solvers.xpbd.tendon_kernels import solve_tendon_slip, solve_tendon_stretch
from newton.examples.tendon.example_tendon_capstan_friction import Example as CapstanFrictionExample
from newton.examples.tendon.example_tendon_mujoco_switch import Example as MujocoSwitchExample
from newton.examples.tendon.utils import get_tendon_cable_lines, get_tendon_total_lengths
from newton.tests.unittest_utils import StdOutCapture, sanitize_identifier


@wp.kernel
def _measure_circle_pair_attachments(
    center_l: wp.vec3,
    center_r: wp.vec3,
    normal_l: wp.vec3,
    normal_r: wp.vec3,
    radius_l: float,
    radius_r: float,
    winding_l: int,
    winding_r: int,
    seeds: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
):
    point_l, point_r = _tendon_segment_attachment_points(
        center_l,
        center_r,
        normal_l,
        normal_r,
        int(TendonGuideType.ROLLER),
        int(TendonGuideType.ROLLER),
        radius_l,
        radius_r,
        winding_l,
        winding_r,
        seeds[0],
        seeds[1],
    )
    points[0] = point_l
    points[1] = point_r


@wp.kernel
def _measure_tendon_segment_length_rates(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    length_rates: wp.array[float],
):
    seg = wp.tid()
    length_rates[seg] = tendon_segment_length_rate(
        body_q,
        body_qd,
        body_com,
        tendon_guide_body,
        tendon_guide_type,
        tendon_guide_offset,
        tendon_guide_axis,
        seg_active_guide_l[seg],
        seg_active_guide_r[seg],
        seg_attachment_l[seg],
        seg_attachment_r[seg],
    )


@wp.kernel
def _measure_rolling_arcs(points: wp.array[wp.vec3], radius: float, arcs: wp.array[float]):
    i = wp.tid()
    arcs[i] = signed_arc_length(points[0], points[i], wp.vec3(0.0), radius, wp.vec3(0.0, 0.0, 1.0), 1)


@wp.kernel
def _evaluate_tangent_point_at_circle_center(
    center: wp.vec3,
    radius: float,
    plane_normal: wp.vec3,
    tangent_point: wp.array[wp.vec3],
):
    tangent_point[0] = tangent_point_circle(center, center, radius, plane_normal, 1)


def add_test(cls, name, devices, test_fn):
    for device in devices:
        test_name = f"test_{sanitize_identifier(name)}_{sanitize_identifier(device)}"
        setattr(cls, test_name, lambda self, d=device, fn=test_fn: fn(self, d))


def _box_on_planar_joint(builder, pos, mass, half_extent, z_limits=None, vertical_only=False):
    dof = newton.ModelBuilder.JointDofConfig
    body = builder.add_link(xform=wp.transform(p=pos), mass=mass)
    builder.add_shape_box(body, hx=half_extent, hy=half_extent, hz=half_extent)
    z_dof = dof(axis=Axis.Z)
    if z_limits is not None:
        z_dof = dof(axis=Axis.Z, limit_lower=z_limits[0], limit_upper=z_limits[1])
    linear_axes = [z_dof] if vertical_only else [dof(axis=Axis.X), z_dof]
    joint = builder.add_joint_d6(
        parent=-1,
        child=body,
        linear_axes=linear_axes,
        angular_axes=[dof(axis=Axis.Y)],
        parent_xform=wp.transform(p=pos),
        child_xform=wp.transform(),
    )
    builder.add_articulation([joint])
    return body


def build_pinhole_atwood(mass_left=1.0, mass_right=3.0, mu=0.0, compliance=1.0e-5):
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -9.81))

    pin = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 3.5)),
        mass=0.0,
        is_kinematic=True,
    )
    builder.add_shape_sphere(pin, radius=0.035)

    left = _box_on_planar_joint(builder, wp.vec3(-0.45, 0.0, 2.0), mass_left, 0.06)
    right = _box_on_planar_joint(builder, wp.vec3(0.45, 0.0, 2.0), mass_right, 0.06)

    axis = (0.0, 1.0, 0.0)
    route = []
    route.append(
        newton.TendonGuide(
            body=left,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.06),
            axis=axis,
        )
    )
    route.append(
        newton.TendonGuide(
            body=pin,
            guide_type=int(TendonGuideType.PINHOLE),
            mu=mu,
            offset=(0.0, 0.0, 0.0),
            axis=axis,
            material_length=-1.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=right,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.06),
            axis=axis,
            material_length=-1.0,
        )
    )
    builder.add_tendon(route, compliance=compliance, damping=0.1)

    builder.add_ground_plane()
    return builder.finalize(), left, right


def build_stiff_pinhole_capstan(n_pinholes=9, mu=0.1, compliance=2.0e-8):
    """Build a stiff cable around a fixed pulley using frictional pinholes.

    The 180-degree wrap has a fixed anchor on one side and a force-driven slider on the other.
    Per-segment stretch is about 1e-7 m, near the float32 resolution of the segment lengths.
    """
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
    r, drop, axis = 0.005, 0.15, (0.0, 1.0, 0.0)

    anchor = builder.add_body(xform=wp.transform(p=wp.vec3(-r, 0.0, -drop)), mass=0.0, is_kinematic=True)
    builder.add_shape_sphere(anchor, radius=r * 0.15, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    pulley = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)), mass=0.0, is_kinematic=True)
    slider_inertia = wp.mat33(1.0e-8, 0.0, 0.0, 0.0, 1.0e-8, 0.0, 0.0, 0.0, 1.0e-8)
    slider = builder.add_link(
        xform=wp.transform(p=wp.vec3(r, 0.0, -drop)),
        mass=0.01,
        inertia=slider_inertia,
        lock_inertia=True,
    )
    builder.add_shape_sphere(slider, radius=r * 0.15, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    joint = builder.add_joint_d6(
        parent=-1,
        child=slider,
        linear_axes=[newton.ModelBuilder.JointDofConfig(axis=Axis.Z)],
        angular_axes=[],
        parent_xform=wp.transform(p=wp.vec3(r, 0.0, -drop)),
        child_xform=wp.transform(),
    )
    builder.add_articulation([joint])

    route = []
    route.append(
        newton.TendonGuide(body=anchor, guide_type=int(TendonGuideType.ANCHOR), offset=(0.0, 0.0, 0.0), axis=axis)
    )
    for i in range(n_pinholes):
        a = math.pi - i * math.pi / (n_pinholes - 1)  # pi..0 over the top of the pulley
        route.append(
            newton.TendonGuide(
                body=pulley,
                guide_type=int(TendonGuideType.PINHOLE),
                mu=mu,
                offset=(r * math.cos(a), 0.0, r * math.sin(a)),
                axis=axis,
                material_length=-1.0,
            )
        )
    route.append(
        newton.TendonGuide(
            body=slider,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=axis,
            material_length=-1.0,
        )
    )
    route_length = 2.0 * drop + (n_pinholes - 1) * 2.0 * r * math.sin(math.pi / (2 * (n_pinholes - 1)))
    builder.add_tendon(route, compliance=compliance * (n_pinholes + 1) / route_length)
    return builder.finalize(), slider


def build_slack_pinhole_route():
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))

    left = builder.add_body(xform=wp.transform(p=wp.vec3(-1.0, 0.0, 0.0)), mass=0.0, is_kinematic=True)
    pin = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)), mass=0.0, is_kinematic=True)
    right = builder.add_body(xform=wp.transform(p=wp.vec3(2.0, 0.0, 0.0)), mass=0.0, is_kinematic=True)
    for body in (left, pin, right):
        builder.add_shape_sphere(body, radius=0.01)

    route = []
    route.append(
        newton.TendonGuide(
            body=left,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
        )
    )
    route.append(
        newton.TendonGuide(
            body=pin,
            guide_type=int(TendonGuideType.PINHOLE),
            offset=(0.0, 0.0, 0.0),
            material_length=3.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=right,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            material_length=3.0,
        )
    )
    builder.add_tendon(route, compliance=1.0e-6)

    return builder.finalize()


def build_frictionless_zero_span_route(compliance=1.0e-3, mu=0.0, points=None, rest_lengths=None):
    """Build a static route where one exhausted middle span separates tension plateaus."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))

    # The duplicate middle pinholes make segment 2 have zero geometric length.
    # A frictionless continuous cable should still equalize tension across the
    # remaining nonzero spans instead of treating the zero span as a barrier.
    if points is None:
        points = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (3.0, 0.0, 0.0),
            (4.0, 0.0, 0.0),
        ]
    if rest_lengths is None:
        rest_lengths = [0.5, 0.5, 1.0e-6, 0.9, 0.9]

    bodies = []
    for point in points:
        body = builder.add_body(xform=wp.transform(p=wp.vec3(*point)), mass=0.0, is_kinematic=True)
        builder.add_shape_sphere(body, radius=0.01)
        bodies.append(body)

    route = []
    route.append(
        newton.TendonGuide(
            body=bodies[0],
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=(0.0, 1.0, 0.0),
        )
    )
    for body, rest in zip(bodies[1:-1], rest_lengths[:-1], strict=True):
        route.append(
            newton.TendonGuide(
                body=body,
                guide_type=int(TendonGuideType.PINHOLE),
                mu=mu,
                offset=(0.0, 0.0, 0.0),
                axis=(0.0, 1.0, 0.0),
                material_length=rest,
            )
        )
    route.append(
        newton.TendonGuide(
            body=bodies[-1],
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=(0.0, 1.0, 0.0),
            material_length=rest_lengths[-1],
        )
    )
    builder.add_tendon(route, compliance=compliance)

    return builder.finalize(), np.asarray(rest_lengths, dtype=np.float32), compliance


def build_dynamic_pulley_atwood(
    mu=10.0,
    mass_left=1.0,
    mass_right=3.0,
    pulley_mass=5.0,
    pulley_radius=0.15,
    compliance=1.0e-5,
    damping=0.1,
):
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -9.81))

    pulley_pos = wp.vec3(0.0, 0.0, 3.5)
    pulley_half_height = 0.04
    inertia_y = 0.5 * pulley_mass * pulley_radius * pulley_radius
    inertia_xz = (1.0 / 12.0) * pulley_mass * (3.0 * pulley_radius * pulley_radius + (2.0 * pulley_half_height) ** 2)
    inertia = wp.mat33(
        inertia_xz,
        0.0,
        0.0,
        0.0,
        inertia_y,
        0.0,
        0.0,
        0.0,
        inertia_xz,
    )
    pulley = builder.add_link(
        xform=wp.transform(p=pulley_pos),
        mass=pulley_mass,
        inertia=inertia,
        lock_inertia=True,
    )
    q_cyl = wp.quat(np.sin(np.pi / 4.0), 0.0, 0.0, np.cos(np.pi / 4.0))
    builder.add_shape_cylinder(
        pulley,
        xform=wp.transform(q=q_cyl),
        radius=pulley_radius,
        half_height=pulley_half_height,
        cfg=newton.ModelBuilder.ShapeConfig(density=0.0),
    )
    j_pulley = builder.add_joint_revolute(
        parent=-1,
        child=pulley,
        axis=Axis.Y,
        parent_xform=wp.transform(p=pulley_pos),
        child_xform=wp.transform(),
    )
    builder.add_articulation([j_pulley])

    z_limits = (-1.25, 1.25)
    left = _box_on_planar_joint(builder, wp.vec3(-0.4, 0.0, 2.0), mass_left, 0.06, z_limits, vertical_only=True)
    right = _box_on_planar_joint(builder, wp.vec3(0.4, 0.0, 2.0), mass_right, 0.06, z_limits, vertical_only=True)

    axis = (0.0, 1.0, 0.0)
    route = []
    route.append(
        newton.TendonGuide(
            body=left,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.06),
            axis=axis,
        )
    )
    route.append(
        newton.TendonGuide(
            body=pulley,
            guide_type=int(TendonGuideType.ROLLER),
            radius=pulley_radius,
            orientation=1,
            mu=mu,
            offset=(0.0, 0.0, 0.0),
            axis=axis,
            material_length=-1.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=right,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.06),
            axis=axis,
            material_length=-1.0,
        )
    )
    builder.add_tendon(route, compliance=compliance, damping=damping)

    builder.add_ground_plane()
    return builder.finalize(), left, right, pulley


def build_kinematic_pulley_atwood(mu=0.0, mass_left=1.0, mass_right=3.0, pulley_radius=0.15, compliance=1.0e-5):
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -9.81))

    pulley_pos = wp.vec3(0.0, 0.0, 3.5)
    pulley = builder.add_body(
        xform=wp.transform(p=pulley_pos),
        mass=0.0,
        is_kinematic=True,
    )
    q_cyl = wp.quat(np.sin(np.pi / 4.0), 0.0, 0.0, np.cos(np.pi / 4.0))
    builder.add_shape_cylinder(
        pulley,
        xform=wp.transform(q=q_cyl),
        radius=pulley_radius,
        half_height=0.04,
        cfg=newton.ModelBuilder.ShapeConfig(density=0.0),
    )

    z_limits = (-1.25, 1.25)
    left = _box_on_planar_joint(builder, wp.vec3(-0.4, 0.0, 2.0), mass_left, 0.06, z_limits, vertical_only=True)
    right = _box_on_planar_joint(builder, wp.vec3(0.4, 0.0, 2.0), mass_right, 0.06, z_limits, vertical_only=True)

    axis = (0.0, 1.0, 0.0)
    route = []
    route.append(
        newton.TendonGuide(
            body=left,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.06),
            axis=axis,
        )
    )
    route.append(
        newton.TendonGuide(
            body=pulley,
            guide_type=int(TendonGuideType.ROLLER),
            radius=pulley_radius,
            orientation=1,
            mu=mu,
            offset=(0.0, 0.0, 0.0),
            axis=axis,
            material_length=-1.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=right,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.06),
            axis=axis,
            material_length=-1.0,
        )
    )
    builder.add_tendon(route, compliance=compliance, damping=0.1)

    builder.add_ground_plane()
    return builder.finalize(), left, right, pulley


def build_kinematic_capstan_hysteresis(mu=0.2, pulley_radius=0.2, compliance=1.0e-3):
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))

    # Endpoints sit just outside the pulley radius and below the pulley, giving
    # a near-pi wrap angle while still using the finite-radius rolling path.
    left = builder.add_body(
        xform=wp.transform(p=wp.vec3(-0.21, 0.0, -2.0)),
        mass=0.0,
        is_kinematic=True,
    )
    pulley = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)),
        mass=0.0,
        is_kinematic=True,
    )
    right = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.21, 0.0, -2.0)),
        mass=0.0,
        is_kinematic=True,
    )

    for body in (left, pulley, right):
        builder.add_shape_sphere(body, radius=0.01)

    axis = (0.0, 1.0, 0.0)
    route = []
    route.append(
        newton.TendonGuide(
            body=left,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=axis,
        )
    )
    route.append(
        newton.TendonGuide(
            body=pulley,
            guide_type=int(TendonGuideType.ROLLER),
            radius=pulley_radius,
            orientation=1,
            mu=mu,
            offset=(0.0, 0.0, 0.0),
            axis=axis,
            material_length=-1.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=right,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=axis,
            material_length=-1.0,
        )
    )
    straight_length = math.sqrt(2.0**2 + 0.21**2 - pulley_radius**2)
    builder.add_tendon(route, compliance=compliance / straight_length)

    return builder.finalize(), left, pulley, right


def build_pinhole_capstan_force_mode(num_pinholes=5, mu=0.2, mass=20.0, pulley_radius=0.2, compliance=1.0e-3):
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -9.81))
    endpoint_x = 0.21
    endpoint_z = -2.0

    left = builder.add_body(
        xform=wp.transform(p=wp.vec3(-endpoint_x, 0.0, endpoint_z)),
        mass=0.0,
        is_kinematic=True,
    )
    pulley = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)),
        mass=0.0,
        is_kinematic=True,
    )

    inertia = 0.4 * mass * 0.03 * 0.03
    right = builder.add_link(
        xform=wp.transform(p=wp.vec3(endpoint_x, 0.0, endpoint_z)),
        mass=mass,
        inertia=wp.mat33(
            inertia,
            0.0,
            0.0,
            0.0,
            inertia,
            0.0,
            0.0,
            0.0,
            inertia,
        ),
        lock_inertia=True,
    )
    dof = newton.ModelBuilder.JointDofConfig
    j_right = builder.add_joint_d6(
        parent=-1,
        child=right,
        linear_axes=[dof(axis=Axis.Z)],
        angular_axes=[],
        parent_xform=wp.transform(p=wp.vec3(endpoint_x, 0.0, endpoint_z)),
        child_xform=wp.transform(),
    )
    builder.add_articulation([j_right])

    route_length = 2.0 * math.hypot(endpoint_x - pulley_radius, endpoint_z) + (
        2.0 * pulley_radius * (num_pinholes - 1) * math.sin(math.pi / (2 * (num_pinholes - 1)))
    )
    axis = (0.0, 1.0, 0.0)
    route = []
    route.append(
        newton.TendonGuide(
            body=left,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=axis,
        )
    )
    for i in range(num_pinholes):
        alpha = np.pi - i * np.pi / (num_pinholes - 1)
        route.append(
            newton.TendonGuide(
                body=pulley,
                guide_type=int(TendonGuideType.PINHOLE),
                mu=mu,
                offset=(pulley_radius * np.cos(alpha), 0.0, pulley_radius * np.sin(alpha)),
                axis=axis,
                material_length=-1.0,
            )
        )
    route.append(
        newton.TendonGuide(
            body=right,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=axis,
            material_length=-1.0,
        )
    )
    # Dampen the hanging weight so the force check measures static equilibrium.
    viscosity = 2.0 * route_length * math.sqrt(mass / (2.0 * compliance))
    builder.add_tendon(route, compliance=2.0 * compliance / route_length, damping=viscosity)

    return builder.finalize(), right, mass, endpoint_z


def build_simple_cable_gravity(mass=10.0, compliance=1.0e-3, initial_z=-0.1):
    """Build a one-segment cable from a fixed anchor to a hanging prismatic mass."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -9.81))

    anchor = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)),
        mass=0.0,
        is_kinematic=True,
    )
    builder.add_shape_sphere(anchor, radius=0.01)

    inertia = 0.4 * mass * 0.02 * 0.02
    body = builder.add_link(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, initial_z)),
        mass=mass,
        inertia=wp.mat33(
            inertia,
            0.0,
            0.0,
            0.0,
            inertia,
            0.0,
            0.0,
            0.0,
            inertia,
        ),
        lock_inertia=True,
    )
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
    builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02, cfg=cfg)

    dof = newton.ModelBuilder.JointDofConfig
    joint = builder.add_joint_d6(
        parent=-1,
        child=body,
        linear_axes=[dof(axis=Axis.Z)],
        angular_axes=[],
        parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, initial_z)),
        child_xform=wp.transform(),
    )
    builder.add_articulation([joint])

    route = []
    route.append(
        newton.TendonGuide(
            body=anchor,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=(0.0, 1.0, 0.0),
        )
    )
    route.append(
        newton.TendonGuide(
            body=body,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=(0.0, 1.0, 0.0),
            material_length=-1.0,
        )
    )
    builder.add_tendon(route, compliance=compliance)

    return builder.finalize(), body, mass, compliance, initial_z


def build_motorized_pulley_drive(mu=0.0):
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
    dof = newton.ModelBuilder.JointDofConfig

    slider = builder.add_link(xform=wp.transform(p=wp.vec3(-0.4, 0.0, 0.0)), mass=1.0)
    builder.add_shape_box(slider, hx=0.03, hy=0.03, hz=0.03)

    anchor = builder.add_link(xform=wp.transform(p=wp.vec3(0.4, 0.0, 0.0)), mass=0.0)
    builder.add_shape_sphere(anchor, radius=0.02)

    radius = 0.1
    pulley_mass = 0.1
    pulley_half_height = 0.02
    inertia_z = 0.5 * pulley_mass * radius * radius
    inertia_xy = (1.0 / 12.0) * pulley_mass * (3.0 * radius * radius + (2.0 * pulley_half_height) ** 2)
    inertia = wp.mat33(
        inertia_xy,
        0.0,
        0.0,
        0.0,
        inertia_xy,
        0.0,
        0.0,
        0.0,
        inertia_z,
    )
    pulley = builder.add_link(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)),
        mass=pulley_mass,
        inertia=inertia,
        lock_inertia=True,
    )
    builder.add_shape_cylinder(
        pulley,
        radius=radius,
        half_height=pulley_half_height,
        cfg=newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False),
    )

    j_slider = builder.add_joint_d6(
        parent=-1,
        child=slider,
        linear_axes=[dof(axis=Axis.X)],
        parent_xform=wp.transform(p=wp.vec3(-0.4, 0.0, 0.0)),
        child_xform=wp.transform(),
    )
    j_anchor = builder.add_joint_fixed(
        parent=-1,
        child=anchor,
        parent_xform=wp.transform(p=wp.vec3(0.4, 0.0, 0.0)),
        child_xform=wp.transform(),
    )
    j_pulley = builder.add_joint_revolute(
        parent=-1,
        child=pulley,
        axis=Axis.Z,
        parent_xform=wp.transform(),
        child_xform=wp.transform(),
        target_ke=1000.0,
        target_kd=100.0,
        effort_limit=1000.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    builder.add_articulation([j_slider])
    builder.add_articulation([j_anchor])
    builder.add_articulation([j_pulley])

    route = []
    for body, guide_type, guide_radius in [
        (slider, TendonGuideType.ANCHOR, 0.0),
        (pulley, TendonGuideType.ROLLER, radius),
        (anchor, TendonGuideType.ANCHOR, 0.0),
    ]:
        route.append(
            newton.TendonGuide(
                body=body,
                guide_type=int(guide_type),
                radius=guide_radius,
                orientation=1,
                mu=mu,
                offset=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
                material_length=-1.0,
            )
        )
    builder.add_tendon(route, compliance=1.0e-6, damping=0.01)

    return builder.finalize(), slider, pulley, j_pulley


def build_kinematic_rolling_transport(mu=10.0, *, pre_stretch=0.0):
    """Build a fixed anchor - rolling pulley - fixed anchor route for prescribed spin tests."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))

    left = builder.add_body(xform=wp.transform(p=wp.vec3(-0.4, 0.0, 0.0)), mass=0.0, is_kinematic=True)
    pulley = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)), mass=0.0, is_kinematic=True)
    right = builder.add_body(xform=wp.transform(p=wp.vec3(0.4, 0.0, 0.0)), mass=0.0, is_kinematic=True)
    for body in (left, pulley, right):
        builder.add_shape_sphere(body, radius=0.01)

    route = []
    route.append(
        newton.TendonGuide(
            body=left,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=(0.0, 0.0, 1.0),
        )
    )
    route.append(
        newton.TendonGuide(
            body=pulley,
            guide_type=int(TendonGuideType.ROLLER),
            radius=0.1,
            orientation=1,
            mu=mu,
            offset=(0.0, 0.0, 0.0),
            axis=(0.0, 0.0, 1.0),
            material_length=math.sqrt(0.4**2 - 0.1**2) - pre_stretch if pre_stretch else -1.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=right,
            guide_type=int(TendonGuideType.ANCHOR),
            offset=(0.0, 0.0, 0.0),
            axis=(0.0, 0.0, 1.0),
            material_length=math.sqrt(0.4**2 - 0.1**2) - pre_stretch if pre_stretch else -1.0,
        )
    )
    builder.add_tendon(route, compliance=1.0e-6 / (math.sqrt(0.4**2 - 0.1**2) - pre_stretch))

    return builder.finalize(), pulley


def run_model(model, num_frames=80, substeps=12, fps=60, return_solver=False):
    dt = 1.0 / fps / substeps
    solver = newton.solvers.SolverXPBD(model, iterations=8, joint_linear_relaxation=0.8)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model, include_static_kinematic_pairs=True)
    contacts = collision_pipeline.contacts()

    for _ in range(num_frames):
        for _ in range(substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0

    if return_solver:
        return state_0, solver
    return state_0


def build_force_driven_dynamic_route(device):
    """Build an initially straight tendon with a force-driven optional rolling guide."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
    dof = newton.ModelBuilder.JointDofConfig

    lower = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.5)),
        mass=0.0,
        is_kinematic=True,
    )
    upper = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.5)),
        mass=0.0,
        is_kinematic=True,
    )
    initial_candidate_position = wp.vec3(0.25, 0.0, 0.0)
    candidate = builder.add_link(
        xform=wp.transform(p=initial_candidate_position),
        mass=1.0,
        inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01),
        lock_inertia=True,
    )
    joint = builder.add_joint_d6(
        parent=-1,
        child=candidate,
        linear_axes=[dof(axis=Axis.X)],
        parent_xform=wp.transform(p=initial_candidate_position),
        child_xform=wp.transform(),
    )
    builder.add_articulation([joint])

    route = []
    route.append(
        newton.TendonGuide(
            body=lower,
            guide_type=int(TendonGuideType.ANCHOR),
            axis=(0.0, 1.0, 0.0),
        )
    )
    candidate_guide = len(builder.tendon_guide_body) + len(route)
    route.append(
        newton.TendonGuide(
            body=candidate,
            guide_type=int(TendonGuideType.ROLLER),
            radius=0.1,
            orientation=1,
            dynamic=True,
            axis=(0.0, 1.0, 0.0),
            material_length=-1.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=upper,
            guide_type=int(TendonGuideType.ANCHOR),
            axis=(0.0, 1.0, 0.0),
            material_length=-1.0,
        )
    )
    builder.add_tendon(route, compliance=1.0e-2)
    return builder.finalize(device=device), candidate, candidate_guide


def build_oriented_dynamic_route(orientation, device):
    """Build a straight tendon with a kinematic rolling candidate."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))

    lower = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.5)),
        mass=0.0,
        is_kinematic=True,
    )
    upper = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.5)),
        mass=0.0,
        is_kinematic=True,
    )
    candidate = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.25 * orientation, 0.0, 0.0)),
        mass=0.0,
        is_kinematic=True,
    )

    route = []
    route.append(
        newton.TendonGuide(
            body=lower,
            guide_type=int(TendonGuideType.ANCHOR),
            axis=(0.0, 1.0, 0.0),
        )
    )
    candidate_guide = len(builder.tendon_guide_body) + len(route)
    route.append(
        newton.TendonGuide(
            body=candidate,
            guide_type=int(TendonGuideType.ROLLER),
            radius=0.1,
            orientation=orientation,
            dynamic=True,
            axis=(0.0, 1.0, 0.0),
            material_length=-1.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=upper,
            guide_type=int(TendonGuideType.ANCHOR),
            axis=(0.0, 1.0, 0.0),
            material_length=-1.0,
        )
    )
    builder.add_tendon(route)
    return builder.finalize(device=device), candidate, candidate_guide


def build_explicit_inactive_dynamic_route(device, rest_lengths=(0.4, 0.6)):
    """Build an inactive dynamic roller with explicitly authored adjacent rests."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
    lower = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, -0.5)),
        mass=0.0,
        is_kinematic=True,
    )
    candidate = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.25, 0.0, 0.0)),
        mass=0.0,
        is_kinematic=True,
    )
    upper = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.5)),
        mass=0.0,
        is_kinematic=True,
    )

    route = []
    route.append(
        newton.TendonGuide(
            body=lower,
            guide_type=TendonGuideType.ANCHOR,
            axis=(0.0, 1.0, 0.0),
        )
    )
    candidate_guide = len(builder.tendon_guide_body) + len(route)
    route.append(
        newton.TendonGuide(
            body=candidate,
            guide_type=TendonGuideType.ROLLER,
            radius=0.1,
            orientation=1,
            dynamic=True,
            axis=(0.0, 1.0, 0.0),
            material_length=rest_lengths[0],
        )
    )
    route.append(
        newton.TendonGuide(
            body=upper,
            guide_type=TendonGuideType.ANCHOR,
            axis=(0.0, 1.0, 0.0),
            material_length=rest_lengths[1],
        )
    )
    builder.add_tendon(route, compliance=1.0e-3)
    return builder.finalize(device=device), candidate_guide


def build_dynamic_route_neighbor_matrix_case(device, left_type, right_type, orientation):
    """Build an inactive dynamic roller between the requested guide types."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
    base = builder.add_body(mass=0.0, is_kinematic=True)
    inactive_position = (0.05, 0.03 * orientation, 0.0)
    active_position = (0.05, 0.0025 * orientation, 0.0)
    candidate = builder.add_body(
        xform=wp.transform(p=wp.vec3(inactive_position)),
        mass=0.0,
        is_kinematic=True,
    )

    axis = (0.0, 0.0, 1.0)
    route = []

    def add_guide(guide_type, x, guide_orientation):
        route.append(
            newton.TendonGuide(
                body=base,
                guide_type=int(guide_type),
                radius=0.005 if guide_type == TendonGuideType.ROLLER else 0.0,
                orientation=guide_orientation,
                mu=0.0,
                offset=(x, 0.0, 0.0),
                axis=axis,
                material_length=-1.0,
            )
        )

    if left_type != TendonGuideType.ANCHOR:
        add_guide(TendonGuideType.ANCHOR, 0.0, orientation)
    add_guide(left_type, 0.025, -orientation)

    candidate_guide = len(builder.tendon_guide_body) + len(route)
    route.append(
        newton.TendonGuide(
            body=candidate,
            guide_type=int(TendonGuideType.ROLLER),
            radius=0.005,
            orientation=orientation,
            mu=0.0,
            dynamic=True,
            axis=axis,
            material_length=-1.0,
        )
    )

    add_guide(right_type, 0.075, orientation)
    if right_type != TendonGuideType.ANCHOR:
        add_guide(TendonGuideType.ANCHOR, 0.10, orientation)
    builder.add_tendon(route, compliance=5e-6, damping=5.0)

    return builder.finalize(device=device), candidate, candidate_guide, inactive_position, active_position


def build_loaded_dynamic_route(dynamic: bool, device):
    """Build a force-loaded route with an active roller before the optional roller."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
    anchor_position = wp.vec3(-0.72, 0.0, 0.015)
    anchor = builder.add_link(
        xform=wp.transform(p=anchor_position),
        mass=0.08,
        inertia=wp.mat33(1.0e-4, 0.0, 0.0, 0.0, 1.0e-4, 0.0, 0.0, 0.0, 1.0e-4),
    )
    anchor_joint = builder.add_joint_prismatic(
        parent=-1,
        child=anchor,
        parent_xform=wp.transform(p=anchor_position),
        child_xform=wp.transform(),
        axis=Axis.X,
        target_ke=0.0,
        target_kd=4.0,
        limit_lower=-0.45,
        limit_upper=0.15,
        limit_ke=8000.0,
        limit_kd=80.0,
        actuator_mode=newton.JointTargetMode.EFFORT,
    )
    builder.add_articulation([anchor_joint])

    guide = builder.add_body(xform=wp.transform(), mass=0.0, is_kinematic=True)
    endpoint = builder.add_body(
        xform=wp.transform(
            p=wp.vec3(0.6 * math.sin(-0.27), 0.0, 0.62 + 0.6 * math.cos(-0.27)),
        ),
        mass=0.0,
        is_kinematic=True,
    )

    route = []
    route.append(
        newton.TendonGuide(
            body=anchor,
            guide_type=int(TendonGuideType.ANCHOR),
            axis=(0.0, 1.0, 0.0),
        )
    )
    route.append(
        newton.TendonGuide(
            body=guide,
            guide_type=int(TendonGuideType.ROLLER),
            radius=0.09,
            orientation=-1,
            mu=0.2,
            offset=(0.0, 0.0, 0.05),
            axis=(0.0, 1.0, 0.0),
            material_length=-1.0,
        )
    )
    candidate = len(builder.tendon_guide_body) + len(route)
    route.append(
        newton.TendonGuide(
            body=guide,
            guide_type=int(TendonGuideType.ROLLER),
            radius=0.085,
            orientation=-1,
            mu=0.2,
            dynamic=dynamic,
            offset=(0.0, 0.0, 0.62),
            axis=(0.0, 1.0, 0.0),
            material_length=-1.0,
        )
    )
    route.append(
        newton.TendonGuide(
            body=endpoint,
            guide_type=int(TendonGuideType.ANCHOR),
            axis=(0.0, 1.0, 0.0),
            material_length=-1.0,
        )
    )
    builder.add_tendon(route, compliance=1.0e-4, damping=0.2)
    return builder.finalize(device=device), anchor, anchor_joint, candidate


def run_motorized_model(model, drive_joint, target=2.0, num_frames=70, substeps=10, fps=60):
    dt = 1.0 / fps / substeps
    solver = newton.solvers.SolverXPBD(model, iterations=12, joint_linear_relaxation=0.8)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    q_start = int(model.joint_q_start.numpy()[drive_joint])
    for _ in range(num_frames):
        control.joint_target_q[q_start : q_start + 1].fill_(target)
        for _ in range(substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0

    return state_0


class TestTendonCapstan(unittest.TestCase):
    def test_requires_complete_route(self):
        """Reject empty routes and entries that are not tendon guides."""
        builder = newton.ModelBuilder()
        with self.assertRaisesRegex(ValueError, "at least two"):
            builder.add_tendon([])
        with self.assertRaises(TypeError):
            builder.add_tendon([None, None])
        self.assertEqual(builder.tendon_start, [])

    def test_invalid_tendon_material(self):
        """Reject ambiguous or invalid tendon materials before adding a route."""
        builder = newton.ModelBuilder()
        anchor = newton.TendonGuide(body=-1)
        for name in ("compliance", "damping"):
            for invalid in (-1.0, float("nan"), float("inf")):
                with self.subTest(name=name, value=invalid), self.assertRaisesRegex(ValueError, name):
                    builder.add_tendon([anchor, anchor], **{name: invalid})
        with self.assertRaisesRegex(ValueError, "damping requires.*compliance"):
            builder.add_tendon([anchor, anchor], damping=2.0)
        self.assertEqual(builder.tendon_count, 0)
        builder.add_tendon([anchor, anchor], compliance=0.0)
        self.assertEqual(builder.tendon_compliance, [0.0])

    def test_rejects_invalid_guide_parameters(self):
        """Reject invalid guide data before mutating builder arrays."""
        invalid_parameters = (
            ({"body": -2}, "body index"),
            ({"body": 0.5}, "body index"),
            ({"guide_type": 99}, "guide type"),
            ({"orientation": 0}, "orientation"),
            ({"radius": -1.0}, "radius"),
            ({"radius": float("nan")}, "radius"),
            ({"mu": -1.0}, "friction coefficient"),
            ({"material_length": float("nan")}, "material length"),
            ({"offset": (0.0, 0.0)}, "offset"),
            ({"offset": (0.0, float("inf"), 0.0)}, "offset"),
            ({"axis": (0.0, 1.0)}, "axis"),
            ({"axis": (0.0, 0.0, 0.0)}, "axis"),
        )
        for parameters, message in invalid_parameters:
            with self.subTest(parameters=parameters):
                builder = newton.ModelBuilder()
                body = builder.add_body(mass=0.0)
                guide_parameters = {"body": body, **parameters}
                with self.assertRaisesRegex(ValueError, message):
                    builder.add_tendon([newton.TendonGuide(body=body), newton.TendonGuide(**guide_parameters)])
                self.assertEqual(builder.tendon_start, [])
                self.assertEqual(builder.tendon_guide_body, [])
                self.assertEqual(builder.tendon_compliance, [])

    def test_normalizes_guide_axis(self):
        """Normalize the local guide axis when copying route data."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_body(mass=0.0) for _ in range(2)]
        route = []
        guide = len(builder.tendon_guide_body) + len(route)
        route.append(newton.TendonGuide(body=bodies[0], axis=(0.0, 0.0, 2.0)))
        route.append(newton.TendonGuide(body=bodies[1]))
        builder.add_tendon(route)
        model = builder.finalize()

        np.testing.assert_array_equal(model.tendon_guide_axis.numpy()[guide], (0.0, 0.0, 1.0))

    def test_tangent_fallback_is_perpendicular_to_x_axis(self):
        """Keep a coincident-point tangent fallback in the roller plane."""
        center = wp.vec3(1.0, 2.0, 3.0)
        radius = 0.25
        tangent_point = wp.empty(1, dtype=wp.vec3)

        wp.launch(
            _evaluate_tangent_point_at_circle_center,
            dim=1,
            inputs=[center, radius, wp.vec3(1.0, 0.0, 0.0)],
            outputs=[tangent_point],
        )

        offset = tangent_point.numpy()[0] - np.asarray(center)
        self.assertAlmostEqual(float(np.linalg.norm(offset)), radius, places=6)
        self.assertAlmostEqual(float(offset[0]), 0.0, places=6)

    def test_builder_merge_schema_remains_valid(self):
        """Preserve the builder merge schema when no tendons are present."""
        source = newton.ModelBuilder()
        source.add_body(mass=0.0)

        destination = newton.ModelBuilder()
        destination.add_builder(source)

        self.assertEqual(destination.body_count, 1)

    def test_builder_merge_preserves_tendon_data(self):
        """Copy tendon connectivity along with its attached bodies."""
        source = newton.ModelBuilder()
        bodies = [source.add_body(mass=0.0) for _ in range(2)]
        source.add_tendon([newton.TendonGuide(body=body) for body in bodies], compliance=0.01, damping=2.0)
        destination = newton.ModelBuilder()
        destination.add_builder(source)
        self.assertEqual(destination.body_count, 2)
        self.assertEqual(destination.tendon_start, [0])
        self.assertEqual(destination.tendon_compliance, [0.01])
        self.assertEqual(destination.tendon_damping, [2.0])
        self.assertEqual(destination.tendon_guide_body, [0, 1])

    def test_collapse_fixed_joints_preserves_tendon_guides(self):
        """Preserve guide world geometry when collapsing its fixed body."""
        builder = newton.ModelBuilder()
        inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        root = builder.add_link(mass=1.0, inertia=inertia)
        merge_xform = wp.transform(
            wp.vec3(1.0, 0.5, 0.0),
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5),
        )
        child = builder.add_link(xform=merge_xform, mass=1.0, inertia=inertia)
        endpoint = builder.add_link(xform=wp.transform(wp.vec3(3.0, 0.0, 0.0)), mass=1.0, inertia=inertia)
        builder.add_joint_fixed(parent=root, child=child, parent_xform=merge_xform)

        route = []
        guide = len(builder.tendon_guide_body) + len(route)
        route.append(newton.TendonGuide(body=child, offset=(0.2, 0.0, 0.0), axis=(1.0, 0.0, 0.0)))
        route.append(newton.TendonGuide(body=endpoint))
        builder.add_tendon(route)
        center_before = wp.transform_point(builder.body_q[child], wp.vec3(*builder.tendon_guide_offset[guide]))
        axis_before = wp.transform_vector(builder.body_q[child], wp.vec3(*builder.tendon_guide_axis[guide]))

        builder.collapse_fixed_joints()

        self.assertEqual(builder.tendon_guide_body, [0, 1])
        guide_body = builder.tendon_guide_body[guide]
        center_after = wp.transform_point(builder.body_q[guide_body], wp.vec3(*builder.tendon_guide_offset[guide]))
        axis_after = wp.transform_vector(builder.body_q[guide_body], wp.vec3(*builder.tendon_guide_axis[guide]))
        np.testing.assert_allclose(center_after, center_before, atol=1.0e-7)
        np.testing.assert_allclose(axis_after, axis_before, atol=1.0e-7)

        model = builder.finalize()
        newton.solvers.SolverXPBD(model, iterations=1)

    def test_collapse_fixed_joints_maps_tendon_into_world(self):
        """Preserve the guide frame when collapsing its attached body into world."""
        builder = newton.ModelBuilder()
        inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        pose = wp.transform(wp.vec3(0.3, 0.4, 0.5), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.7))
        anchor = builder.add_link(xform=pose, mass=1.0, inertia=inertia)
        endpoint = builder.add_link(mass=1.0, inertia=inertia)
        builder.add_joint_fixed(parent=-1, child=anchor, parent_xform=pose)
        route = []
        route.append(newton.TendonGuide(body=anchor, offset=(0.2, 0.0, 0.0)))
        route.append(newton.TendonGuide(body=endpoint))
        builder.add_tendon(route)

        builder.collapse_fixed_joints()

        self.assertEqual(builder.body_count, 1)
        self.assertEqual(builder.joint_count, 0)
        self.assertEqual(builder.tendon_guide_body, [-1, 0])
        np.testing.assert_allclose(builder.tendon_guide_offset[0], wp.transform_point(pose, wp.vec3(0.2, 0.0, 0.0)))
        np.testing.assert_allclose(builder.tendon_guide_axis[0], wp.transform_vector(pose, wp.vec3(0.0, 0.0, 1.0)))
        model = builder.finalize()
        newton.solvers.SolverXPBD(model, iterations=1)

    def test_rejects_cross_world_tendon(self):
        """Reject tendon routes spanning different simulation worlds."""
        builder = newton.ModelBuilder()
        builder.begin_world()
        body_0 = builder.add_body(mass=0.0)
        builder.end_world()
        builder.begin_world()
        body_1 = builder.add_body(mass=0.0)
        builder.end_world()
        with self.assertRaisesRegex(ValueError, "same world"):
            builder.add_tendon([newton.TendonGuide(body=body_0), newton.TendonGuide(body=body_1)])
        self.assertEqual(builder.tendon_start, [])

    def test_rejects_incomplete_tendon(self):
        """Reject a single-guide route without leaving a partial tendon."""
        builder = newton.ModelBuilder()
        body = builder.add_body(mass=0.0)
        with self.assertRaisesRegex(ValueError, "at least two"):
            builder.add_tendon([newton.TendonGuide(body=body)])
        self.assertEqual(builder.tendon_start, [])

    def test_open_tendon_requires_endpoint_anchors(self):
        """Reject pinholes and rollers at either endpoint before appending any route data."""
        builder = newton.ModelBuilder()
        body = builder.add_body(mass=0.0)
        anchor = newton.TendonGuide(body=body)
        for guide in (
            newton.TendonGuide(body=body, guide_type=TendonGuideType.PINHOLE),
            newton.TendonGuide(body=body, guide_type=TendonGuideType.ROLLER, radius=0.1),
            newton.TendonGuide(body=body, guide_type=TendonGuideType.ROLLER, radius=0.1, dynamic=True),
        ):
            for end, route in (("first", [guide, anchor]), ("last", [anchor, guide])):
                with self.subTest(end=end, guide=guide):
                    with self.assertRaisesRegex(ValueError, f"{end}.*ANCHOR"):
                        builder.add_tendon(route)
                    self.assertEqual(builder.tendon_count, 0)
                    self.assertEqual(builder.tendon_guide_count, 0)
                    self.assertEqual(builder.tendon_segment_count, 0)

    def test_rejects_differentiable_tendon_model(self):
        """Reject unsupported differentiable tendon simulation."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_body(mass=0.0) for _ in range(2)]
        route = []
        route.append(newton.TendonGuide(body=bodies[0]))
        route.append(newton.TendonGuide(body=bodies[1]))
        builder.add_tendon(route)
        model = builder.finalize(requires_grad=True)
        with self.assertRaisesRegex(NotImplementedError, "not differentiable"):
            newton.solvers.SolverXPBD(model)

    def test_rejects_dynamic_routing_on_non_roller_guide(self):
        """Restrict dynamic routing to roller guides."""
        builder = newton.ModelBuilder()
        body = builder.add_body(mass=0.0)
        anchor = newton.TendonGuide(body=body)
        for guide_type in (TendonGuideType.ANCHOR, TendonGuideType.PINHOLE):
            with self.subTest(guide_type=guide_type):
                with self.assertRaisesRegex(ValueError, "dynamic routing is only supported for ROLLER"):
                    builder.add_tendon(
                        [anchor, newton.TendonGuide(body=body, guide_type=guide_type, dynamic=True), anchor]
                    )
        self.assertEqual(builder.tendon_start, [])

    def test_rejects_consecutive_dynamic_rollers(self):
        """Reject adjacent dynamic candidates before appending the route."""
        builder = newton.ModelBuilder()
        body = builder.add_body(mass=0.0)
        anchor = newton.TendonGuide(body=body)
        roller = newton.TendonGuide(body=body, guide_type=TendonGuideType.ROLLER, radius=0.1, dynamic=True)
        with self.assertRaisesRegex(ValueError, "Consecutive dynamic ROLLER"):
            builder.add_tendon([anchor, roller, roller, anchor])
        self.assertEqual(builder.tendon_start, [])


def _hinge_y_angle(body_q, body_idx):
    q = body_q[body_idx]
    return float(2.0 * np.arctan2(float(q[4]), float(q[6])))


def _dynamic_capstan_metrics(device, mu, num_frames=40):
    model, left_idx, right_idx, pulley_idx = build_dynamic_pulley_atwood(mu=mu, compliance=3.0e-8)
    substeps = 12
    dt = 1.0 / 60.0 / substeps
    solver = newton.solvers.SolverXPBD(model, iterations=8, joint_linear_relaxation=0.8)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    body_q = state_0.body_q.numpy()
    last_angle = _hinge_y_angle(body_q, pulley_idx)
    theta = 0.0

    for _ in range(num_frames):
        for _ in range(substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
        body_q = state_0.body_q.numpy()
        angle = _hinge_y_angle(body_q, pulley_idx)
        theta += float((angle - last_angle + np.pi) % (2.0 * np.pi) - np.pi)
        last_angle = angle

    left_travel = float(body_q[left_idx][2]) - 2.0
    right_travel = 2.0 - float(body_q[right_idx][2])
    cable_travel = 0.5 * (left_travel + right_travel)
    radius = float(model.tendon_guide_radius.numpy()[1])
    rim_travel = theta * radius
    slip = abs(cable_travel - rim_travel)
    return body_q, left_travel, right_travel, cable_travel, theta, rim_travel, slip


def _kinematic_capstan_metrics(device, mu, num_frames=100, substeps=12, fps=60):
    # The compliant cable is a spring, so the atwood oscillates and any single-frame travel (or
    # tension ratio) is phase-dependent. The robust slip-vs-lock signal is the PEAK travel over the
    # run: a locked cable never moves much, a slipping one reaches large travel regardless of phase.
    model, _left_idx, right_idx, pulley_idx = build_kinematic_pulley_atwood(mu=mu, compliance=3.0e-7)
    solver = newton.solvers.SolverXPBD(model, iterations=8, joint_linear_relaxation=0.8)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model, include_static_kinematic_pairs=True)
    contacts = collision_pipeline.contacts()
    dt = 1.0 / fps / substeps
    peak_travel = 0.0
    for _ in range(num_frames):
        for _ in range(substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
        peak_travel = max(peak_travel, 2.0 - float(state_0.body_q.numpy()[right_idx][2]))
    body_q = state_0.body_q.numpy()
    theta = _hinge_y_angle(body_q, pulley_idx)
    return body_q, peak_travel, theta


def _set_body_translation(state, body_idx, xyz):
    body_q = state.body_q.numpy()
    body_q[body_idx, :3] = np.asarray(xyz, dtype=np.float32)
    state.body_q.assign(body_q)


def _capstan_span_tensions(solver):
    att_l = solver.tendon_segment_attachment_l.numpy()
    att_r = solver.tendon_segment_attachment_r.numpy()
    rest = solver.tendon_segment_material_length.numpy()
    compliance = rest * solver.model.tendon_compliance.numpy()[0]
    lengths = np.linalg.norm(att_r - att_l, axis=1)
    tensions = np.maximum(lengths - rest, 0.0) / np.maximum(compliance, 1.0e-8)
    return tensions, att_l, att_r


def _capstan_wrap_angle(att_l, att_r):
    normal = np.array([0.0, 1.0, 0.0])
    left_radius = att_r[0]
    right_radius = att_l[1]
    return float(abs(np.atan2(np.dot(np.cross(left_radius, right_radius), normal), np.dot(left_radius, right_radius))))


def _loaded_route_arc_length(solver, model, guide_idx):
    center = model.tendon_guide_offset.numpy()[guide_idx]
    normal = model.tendon_guide_axis.numpy()[guide_idx]
    radius_l = solver.tendon_segment_attachment_r.numpy()[guide_idx - 1] - center
    radius_r = solver.tendon_segment_attachment_l.numpy()[guide_idx] - center
    radius_l -= np.dot(radius_l, normal) * normal
    radius_r -= np.dot(radius_r, normal) * normal
    theta = abs(np.atan2(np.dot(np.cross(radius_l, radius_r), normal), np.dot(radius_l, radius_r)))
    return float(theta * model.tendon_guide_radius.numpy()[guide_idx])


def _loaded_route_material_length(solver, model):
    active_segments = solver.tendon_segment_active.numpy().astype(bool)
    material_length = float(np.sum(solver.tendon_segment_material_length.numpy()[active_segments]))
    guide_active = solver.tendon_guide_active.numpy()
    for guide_idx in (1, 2):
        if guide_active[guide_idx]:
            material_length += _loaded_route_arc_length(solver, model, guide_idx)
    return material_length


def _route_material_length(solver, model, state):
    """Measure active free-span rest length plus rolling-guide arcs."""
    active_segments = solver.tendon_segment_active.numpy().astype(bool)
    material_length = float(np.sum(solver.tendon_segment_material_length.numpy()[active_segments]))
    body_q = state.body_q.numpy()
    guide_type = model.tendon_guide_type.numpy()
    guide_body = model.tendon_guide_body.numpy()
    guide_offset = model.tendon_guide_offset.numpy()
    guide_axis = model.tendon_guide_axis.numpy()
    guide_radius = model.tendon_guide_radius.numpy()
    guide_active = solver.tendon_guide_active.numpy()
    active_guide_l = solver.tendon_segment_active_guide_l.numpy()
    active_guide_r = solver.tendon_segment_active_guide_r.numpy()
    att_l = solver.tendon_segment_attachment_l.numpy()
    att_r = solver.tendon_segment_attachment_r.numpy()

    for guide_idx in range(1, model.tendon_guide_count - 1):
        if guide_type[guide_idx] != int(TendonGuideType.ROLLER) or not guide_active[guide_idx]:
            continue
        left_segments = np.flatnonzero(active_segments & (active_guide_r == guide_idx))
        right_segments = np.flatnonzero(active_segments & (active_guide_l == guide_idx))
        if len(left_segments) != 1 or len(right_segments) != 1:
            continue
        left_seg = int(left_segments[0])
        right_seg = int(right_segments[0])
        center = body_q[guide_body[guide_idx]][:3] + guide_offset[guide_idx]
        normal = guide_axis[guide_idx]
        radius_l = att_r[left_seg] - center
        radius_r = att_l[right_seg] - center
        radius_l -= np.dot(radius_l, normal) * normal
        radius_r -= np.dot(radius_r, normal) * normal
        theta = abs(np.atan2(np.dot(np.cross(radius_l, radius_r), normal), np.dot(radius_l, radius_r)))
        material_length += float(theta * guide_radius[guide_idx])

    return material_length


def _run_loaded_dynamic_route(dynamic, device):
    model, _, anchor_joint, candidate = build_loaded_dynamic_route(dynamic, device)
    solver = newton.solvers.SolverXPBD(model, iterations=12, joint_linear_relaxation=0.9)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    # Advance both routes once before measuring material transport under load.
    state_0.clear_forces()
    solver.step(state_0, state_1, control, None, 1.0 / 120.0)
    state_0, state_1 = state_1, state_0
    material_before_load = _loaded_route_material_length(solver, model)

    anchor_dof = int(model.joint_qd_start.numpy()[anchor_joint])
    joint_f = control.joint_f.numpy()
    joint_f[anchor_dof] = -25.0
    control.joint_f.assign(joint_f)

    for _ in range(60):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 120.0)
        state_0, state_1 = state_1, state_0

    rest_length = solver.tendon_segment_material_length.numpy()
    span_length = np.linalg.norm(
        solver.tendon_segment_attachment_r.numpy() - solver.tendon_segment_attachment_l.numpy(), axis=1
    )
    tension = np.maximum(span_length - rest_length, 0.0) / (
        np.maximum(rest_length, 1.0e-6) * model.tendon_compliance.numpy()[0]
    )
    peak_tension = float(np.max(np.where(solver.tendon_segment_active.numpy(), tension, 0.0)))
    material_after_load = _loaded_route_material_length(solver, model)
    return model, solver, candidate, material_before_load, material_after_load, peak_tension


def test_loaded_dynamic_route_matches_fixed_route(test, device):
    """An initially active dynamic roller should match a fixed roller under load."""
    fixed_model, _, _, fixed_material_before, fixed_material_after, fixed_tension = _run_loaded_dynamic_route(
        False, device
    )
    dynamic_model, dynamic_solver, candidate, dynamic_material_before, dynamic_material_after, dynamic_tension = (
        _run_loaded_dynamic_route(True, device)
    )
    test.assertEqual(int(fixed_model.tendon_guide_flags.numpy()[candidate]) & int(TendonGuideFlags.DYNAMIC), 0)
    test.assertNotEqual(
        int(dynamic_model.tendon_guide_flags.numpy()[candidate]) & int(TendonGuideFlags.DYNAMIC),
        0,
    )
    test.assertTrue(dynamic_solver.tendon_guide_active.numpy()[candidate])
    test.assertAlmostEqual(dynamic_material_before, fixed_material_before, delta=5.0e-5)
    test.assertAlmostEqual(
        dynamic_material_after - dynamic_material_before,
        fixed_material_after - fixed_material_before,
        delta=5.0e-5,
    )
    test.assertGreater(fixed_tension, 0.0)
    test.assertLess(
        abs(dynamic_tension - fixed_tension) / fixed_tension,
        1.0e-3,
        f"Dynamic route tension {dynamic_tension} should match fixed route tension {fixed_tension}",
    )


def _capstan_hysteresis_history(mu=0.2):
    model, _left_idx, _pulley_idx, right_idx = build_kinematic_capstan_hysteresis(mu=mu)
    solver = newton.solvers.SolverXPBD(model, iterations=16, joint_linear_relaxation=1.0)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model, include_static_kinematic_pairs=True)
    contacts = collision_pipeline.contacts()

    loading_z = np.linspace(-2.0, -2.3, 31)
    unloading_z = np.linspace(-2.3, -2.0, 31)[1:]
    history = []
    for z in np.concatenate((loading_z, unloading_z)):
        _set_body_translation(state_0, right_idx, (0.21, 0.0, z))
        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
        state_0, state_1 = state_1, state_0

        tensions, att_l, att_r = _capstan_span_tensions(solver)
        theta = _capstan_wrap_angle(att_l, att_r)
        history.append(
            {
                "z": float(z),
                "t_fix": float(tensions[0]),
                "t_app": float(tensions[1]),
                "theta": theta,
                "alpha": float(np.exp(mu * theta)),
            }
        )

    return history


def _run_mujoco_switch_example(num_frames=220):
    example = MujocoSwitchExample(None, None)
    for _ in range(num_frames):
        example.step()
        example.test_post_step()
    return example


def test_capstan_example_collision_isolation(test, device):
    """Isolate capstan cases while preserving local and ground collisions."""
    with wp.ScopedDevice(device):
        example = CapstanFrictionExample(None, None)
        initial_q = example.state_0.body_q.numpy().copy()
        shape_body = example.model.shape_body.numpy()

        def colliding_bodies(body_q):
            example.state_0.body_q.assign(body_q)
            example.collision_pipeline.collide(example.state_0, example.contacts)
            count = int(example.contacts.rigid_contact_count.numpy()[0])
            shapes_0 = example.contacts.rigid_contact_shape0.numpy()[:count]
            shapes_1 = example.contacts.rigid_contact_shape1.numpy()[:count]
            return {
                tuple(sorted((int(shape_body[a]), int(shape_body[b])))) for a, b in zip(shapes_0, shapes_1, strict=True)
            }

        test.assertEqual(colliding_bodies(initial_q), set(), "Capstan cases must start without contacts")
        for right, left in zip(example.right_indices[:-1], example.left_indices[1:], strict=True):
            body_q = initial_q.copy()
            body_q[left, :3] = body_q[right, :3] + (0.1, 0.0, 0.0)
            test.assertEqual(colliding_bodies(body_q), set(), "Separate capstan cases must not collide")

        body_q = initial_q.copy()
        pulley, left = example.pulley_indices[0], example.left_indices[0]
        body_q[left, :3] = body_q[pulley, :3] + (0.2, 0.0, 0.0)
        test.assertIn(tuple(sorted((pulley, left))), colliding_bodies(body_q))

        body_q = initial_q.copy()
        body_q[example.right_indices, 2] = 0.05
        test.assertEqual(colliding_bodies(body_q), {(-1, body) for body in example.right_indices})


def test_force_driven_dynamic_route_updates_inside_solver(test, device):
    """A force-driven rolling candidate should switch without host-side active-set updates."""
    with wp.ScopedDevice(device):
        model, candidate, candidate_guide = build_force_driven_dynamic_route(device)
        solver = newton.solvers.SolverXPBD(model, iterations=8, joint_linear_relaxation=1.0)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        expected_material_length = float(solver.tendon_total_cable.numpy()[0])
        body_f = np.zeros((model.body_count, 6), dtype=np.float32)
        active_history = []
        transition_material_errors = []
        previous_active = 0
        previous_material_length = expected_material_length
        dt = 1.0 / 120.0
        obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_ACTIVE})

        def step(force_x):
            nonlocal previous_active, previous_material_length
            state_0.clear_forces()
            body_f[candidate] = (force_x, 0.0, 0.0, 0.0, 0.0, 0.0)
            state_0.body_f.assign(body_f)
            solver.step(state_0, state_1, control, contacts, dt, observables=obs)
            candidate_active = int(state_1.tendon_guide_active.numpy()[candidate_guide])
            active_history.append(candidate_active)

            seg_active = obs.tendon_segment_active.numpy()
            test.assertTrue(seg_active[0])
            test.assertEqual(seg_active[1], bool(candidate_active))
            material_length = float(np.sum(solver.tendon_segment_material_length.numpy()[seg_active]))
            if candidate_active:
                candidate_center = model.tendon_guide_offset.numpy()[candidate_guide]
                candidate_axis = model.tendon_guide_axis.numpy()[candidate_guide]
                att_l_local = solver.tendon_segment_attachment_l_local.numpy()
                att_r_local = solver.tendon_segment_attachment_r_local.numpy()
                radius_l = att_r_local[0] - candidate_center
                radius_r = att_l_local[1] - candidate_center
                theta = np.atan2(
                    np.dot(np.cross(radius_l, radius_r), candidate_axis),
                    np.dot(radius_l, radius_r),
                ) * int(model.tendon_guide_orientation.numpy()[candidate_guide])
                material_length += theta * float(model.tendon_guide_radius.numpy()[candidate_guide])
            if candidate_active != previous_active:
                transition_material_errors.append(abs(material_length - previous_material_length))
            previous_active = candidate_active
            previous_material_length = material_length
            return state_1, state_0

        for _ in range(60):
            state_0, state_1 = step(-2.0)

        test.assertNotEqual(active_history[-1], 0, "Solver should activate a candidate moved into the span")

        body_qd = state_0.body_qd.numpy()
        body_qd[candidate] = 0.0
        state_0.body_qd.assign(body_qd)
        for _ in range(60):
            state_0, state_1 = step(4.0)

        test.assertEqual(active_history[-1], 0, "Solver should deactivate a candidate moved clear of the span")
        test.assertEqual(len(transition_material_errors), 2, "Expected one activation and one deactivation")
        test.assertLess(
            max(transition_material_errors),
            1.0e-5,
            "Changing route representation should conserve free-span rest length plus wrapped material",
        )


def _build_grazing_route(device, winding, *, dynamic=True):
    """Build one movable roller crossing a fixed world-space bypass chord."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    candidate = builder.add_body(
        xform=wp.transform(p=wp.vec3(winding * 0.25, 0.0, 0.0)),
        mass=1.0,
        inertia=wp.mat33(np.eye(3)),
    )
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(0.0, 0.0, -0.5)),
            newton.TendonGuide(
                body=candidate,
                guide_type=TendonGuideType.ROLLER,
                radius=0.1,
                axis=(0.0, 1.0, 0.0),
                orientation=winding,
                dynamic=dynamic,
                mu=0.3,
            ),
            newton.TendonGuide(body=-1, offset=(0.0, 0.0, 0.5)),
        ],
        compliance=0.01,
    )
    builder.color()
    return builder.finalize(device=device), candidate


def _grazing_route_inventory(state, winding):
    """Measure material independently from body-local tangent points."""
    rest = state.tendon_segment_material_length.numpy()
    if not state.tendon_guide_active.numpy()[1]:
        return float(rest[0]), 0.0
    left = state.tendon_segment_attachment_r_local.numpy()[0]
    right = state.tendon_segment_attachment_l_local.numpy()[1]
    angle = float(np.arctan2(np.cross(left, right)[1], np.dot(left, right))) * winding
    return float(np.sum(rest, dtype=np.float64)) + 0.1 * angle, angle


def _advance_grazing_route(solver, state, output, winding, target, dt, graphs):
    """Cross the route boundary inside a real solver step, optionally captured."""
    velocity = np.zeros((1, 6), dtype=np.float32)
    velocity[0, 0] = (winding * target - state.body_q.numpy()[0, 0]) / dt
    state.body_qd.assign(velocity)
    if graphs is not None:
        key = id(state)
        if key not in graphs:
            with wp.ScopedCapture(device=solver.model.device) as scope:
                solver.step(state, output, None, None, dt)
            graphs[key] = scope.graph
        wp.capture_launch(graphs[key])
    else:
        solver.step(state, output, None, None, dt)
    return output, state


def test_dynamic_route_signed_arc_inventory(test, device, *, direct=False):
    """Conserve material through repeated negative-wrap activation and deactivation."""
    dt = 1.0 / 1200.0
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for winding in (-1, 1):
            for capture in (False, True) if wp.get_device(device).is_cuda else (False,):
                with test.subTest(solver=solver_type.__name__, winding=winding, capture=capture):
                    model, _ = _build_grazing_route(device, winding)
                    solver = solver_type(model, iterations=1, tendon_material_direct=direct)
                    state, output = model.state(), model.state()
                    control = model.control()
                    solver.step(state, output, control, None, dt)
                    state, output = output, state
                    test.assertFalse(state.tendon_guide_active.numpy()[1])
                    expected_material, _ = _grazing_route_inventory(state, winding)
                    expected_stretch = 1.0 - float(state.tendon_segment_material_length.numpy()[0])
                    graphs = {} if capture else None

                    # Move inside while bypassed, then activate and cross back out in
                    # one substep. Both topology transitions must conserve the ledger.
                    for _ in range(4):
                        state, output = _advance_grazing_route(solver, state, output, winding, 0.099, dt, graphs)
                        test.assertFalse(state.tendon_guide_active.numpy()[1])
                        state, output = _advance_grazing_route(solver, state, output, winding, 0.16, dt, graphs)
                        test.assertTrue(state.tendon_guide_active.numpy()[1])
                        material, angle = _grazing_route_inventory(state, winding)
                        test.assertLess(angle, -np.radians(10.0))
                        test.assertAlmostEqual(material, expected_material, delta=1.0e-6)
                        geometric_length = float(np.sum(solver.tendon_segment_length.numpy())) + 0.1 * angle
                        test.assertAlmostEqual(
                            float(get_tendon_total_lengths(solver, model, state)[0]), geometric_length, delta=1.0e-6
                        )
                        state, output = _advance_grazing_route(solver, state, output, winding, 0.16, dt, graphs)
                        test.assertFalse(state.tendon_guide_active.numpy()[1])
                        material, _ = _grazing_route_inventory(state, winding)
                        test.assertAlmostEqual(material, expected_material, delta=1.0e-6)
                        test.assertAlmostEqual(
                            float(
                                solver.tendon_segment_length.numpy()[0]
                                - state.tendon_segment_material_length.numpy()[0]
                            ),
                            expected_stretch,
                            delta=1.0e-6,
                        )
                        if direct:
                            solver.check_tendon_material(state)


def test_dynamic_route_deactivation_signed_arc(test, device):
    """Preserve material when a previously positive wrap turns negative before merging."""
    dt = 1.0 / 1200.0
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for winding in (-1, 1):
            with test.subTest(solver=solver_type.__name__, winding=winding):
                model, _ = _build_grazing_route(device, winding)
                solver = solver_type(model, iterations=1)
                state, output = model.state(), model.state()
                solver.step(state, output, None, None, dt)
                state, output = output, state
                expected, _ = _grazing_route_inventory(state, winding)
                # Move into contact, then select the engaged route at the next step start.
                for _ in range(2):
                    state, output = _advance_grazing_route(solver, state, output, winding, 0.098, dt, None)
                test.assertTrue(state.tendon_guide_active.numpy()[1])
                material, angle = _grazing_route_inventory(state, winding)
                test.assertGreater(angle, 0.0)
                test.assertAlmostEqual(material, expected, delta=1.0e-6)
                state, output = _advance_grazing_route(solver, state, output, winding, 0.1001, dt, None)
                test.assertTrue(state.tendon_guide_active.numpy()[1])
                material, angle = _grazing_route_inventory(state, winding)
                test.assertLess(angle, 0.0)
                test.assertGreater(2.0 * abs(angle) * 0.1, 1.0e-5)
                test.assertAlmostEqual(material, expected, delta=1.0e-6)
                state, output = _advance_grazing_route(solver, state, output, winding, 0.1001, dt, None)
                test.assertFalse(state.tendon_guide_active.numpy()[1])
                material, _ = _grazing_route_inventory(state, winding)
                test.assertAlmostEqual(material, expected, delta=1.0e-6)


def test_fixed_negative_wrap_keeps_unsigned_reference(test, device):
    """Keep fixed references unsigned while diagnosing unsupported accepted wraps."""
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            model, _ = _build_grazing_route(device, 1, dynamic=False)
            with warnings.catch_warnings():
                warnings.simplefilter("error", NewtonWarning)
                solver = solver_type(model, iterations=1)
            _signed_material, angle = _grazing_route_inventory(solver, 1)
            test.assertLess(angle, 0.0)
            material = float(solver.tendon_segment_material_length.numpy().sum()) + 0.1 * abs(angle)
            test.assertAlmostEqual(float(solver.tendon_total_cable.numpy()[0]), material, delta=1.0e-6)
            initial = model.state()
            solver.reset(initial)
            test.assertAlmostEqual(float(get_tendon_total_lengths(solver, model, initial)[0]), material, delta=1.0e-6)
            capture = StdOutCapture()
            capture.begin()
            try:
                solver._update_tendon_cone_rows(model, model.body_q, report_unsupported_wrap=True)
                wp.synchronize_device(device)
            finally:
                message = capture.end()
            if sys.platform != "win32":
                test.assertIn("crossed the supported wrap range", message)


def _winding_fixture(device, winding, turns, *, degrees=180.0, preload=False, dynamic=False, axial_offset=0.0):
    radius, length = 0.1, 2.0
    axis = wp.vec3(0.0, 1.0, 0.0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    origin = wp.vec3(0.0, axial_offset, 0.0)
    roller = builder.add_body(mass=0.0, xform=wp.transform(p=origin))
    angle = wp.quat_from_axis_angle(axis, float(np.deg2rad(degrees - 180.0) * winding))
    end = builder.add_body(mass=0.0, xform=wp.transform(origin, angle))
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-winding * radius, axial_offset, -length)),
            newton.TendonGuide(
                body=roller,
                guide_type=TendonGuideType.ROLLER,
                radius=radius,
                axis=axis,
                mu=0.1,
                orientation=winding,
                initial_turns=turns,
                dynamic=dynamic,
                material_length=length - 0.02 if preload else length,
            ),
            newton.TendonGuide(
                body=end,
                offset=(winding * radius, 0.0, -length),
                material_length=length - 0.01 if preload else length,
            ),
        ],
        compliance=0.01,
    )
    builder.color()
    return builder.finalize(device=device)


def test_dynamic_roller_wind_release_reengage(test, device):
    """Unwind three turns, release, and rewind while conserving material."""
    for winding in (-1, 1):
        model = _winding_fixture(device, winding, 3, degrees=10.0, dynamic=True)
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            with test.subTest(winding=winding, solver=solver_type.__name__):
                solver = solver_type(model, iterations=3)
                state, out = model.state(), model.state()
                dt = 1.0 / 240.0
                initial_degrees = 3 * 360 + 10
                expected_material = 4.0 + 0.1 * np.deg2rad(initial_degrees)
                graphs = {}
                schedule = (
                    (initial_degrees, True),
                    (initial_degrees + 0.004, True),
                    *((deg, True) for deg in range(initial_degrees, 370, -90)),
                    (370, True),
                    (360, True),
                    (350, True),
                    (270, True),
                    (190, True),
                    (170, True),
                    (90, True),
                    (10, True),
                    (-2, False),
                    (-2, False),
                    (20, True),
                    (100, True),
                    (179, True),
                    (181, True),
                    (260, True),
                    (350, True),
                    (370, True),
                    *((deg, True) for deg in range(460, initial_degrees + 1, 90)),
                )
                saved = model.state()
                initial = model.state()
                solver.reset(initial)
                initial_lines = [a.numpy() for a in get_tendon_cable_lines(solver, model, initial)]
                for degrees, engaged in schedule:
                    poses = state.body_q.numpy()
                    poses[1, 3:] = wp.quat_from_axis_angle(
                        wp.vec3(0, 1, 0), float(np.deg2rad(degrees - 180.0) * winding)
                    )
                    state.body_q.assign(poses)
                    if wp.get_device(device).is_cuda:
                        if id(state) not in graphs:
                            with wp.ScopedCapture(device=device) as scope:
                                solver.step(state, out, None, None, dt)
                            graphs[id(state)] = scope.graph
                        wp.capture_launch(graphs[id(state)])
                    else:
                        solver.step(state, out, None, None, dt)
                    state, out = out, state
                    test.assertEqual(bool(state.tendon_guide_active.numpy()[1]), engaged, msg=f"at {degrees} degrees")
                    angle = float(state.tendon_guide_wrap_angle.numpy()[1])
                    test.assertAlmostEqual(np.rad2deg(angle), degrees if engaged else 0.0, delta=0.002)
                    rest = state.tendon_segment_material_length.numpy()
                    material = rest.sum() + 0.1 * angle if engaged else rest[0]
                    test.assertAlmostEqual(material, expected_material, delta=2.0e-5)
                    ratio = np.exp(0.1 * abs(angle)) if engaged else 1.0
                    test.assertAlmostEqual(float(solver.tendon_guide_cap_ratio.numpy()[1]), ratio, places=5)
                    if degrees == 190:
                        saved.assign(state)
                        saved_lines = [a.numpy() for a in get_tendon_cable_lines(solver, model, saved)]
                    elif degrees == 10 or not engaged:
                        for checkpoint, wrap, expected_lines in (
                            (saved, 190, saved_lines),
                            (initial, initial_degrees, initial_lines),
                        ):
                            test.assertAlmostEqual(
                                get_tendon_total_lengths(solver, model, checkpoint)[0],
                                4.0 + 0.1 * np.deg2rad(wrap),
                                delta=2.0e-5,
                            )
                            lines = get_tendon_cable_lines(solver, model, checkpoint)
                            for actual, expected in zip(lines, expected_lines, strict=True):
                                np.testing.assert_allclose(actual.numpy(), expected, atol=1.0e-6)
                            starts, ends = expected_lines
                            np.testing.assert_allclose(ends[-1], starts[1], atol=1.0e-6)
                solver.reset(state)
                test.assertTrue(state.tendon_guide_active.numpy()[1])
                test.assertAlmostEqual(
                    np.rad2deg(state.tendon_guide_wrap_angle.numpy()[1]), initial_degrees, delta=0.002
                )


def test_dynamic_roller_winds_from_tangency(test, device):
    """Keep a touching roller engaged when its two legs wind in opposite directions."""
    axis = wp.vec3(0, 1, 0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    left = builder.add_body(mass=0.0)
    right = builder.add_body(mass=0.0)
    builder.add_tendon(
        [
            newton.TendonGuide(body=left, offset=(-0.1, 0.0, -2.0)),
            newton.TendonGuide(
                body=-1,
                guide_type=TendonGuideType.ROLLER,
                axis=axis,
                radius=0.1,
                dynamic=True,
                initial_turns=0,
                material_length=3.0,
            ),
            newton.TendonGuide(body=right, offset=(-0.1, 0.0, 2.0), material_length=3.0),
        ],
        compliance=0.01,
    )
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=cls.__name__):
            solver = cls(model, iterations=1)
            state, out = model.state(), model.state()
            test.assertEqual(solver.tendon_guide_wrap_angle.numpy()[1], 0.0)
            poses = state.body_q.numpy()
            for body, degrees in ((left, -175), (right, 175)):
                poses[body, 3:] = wp.quat_from_axis_angle(axis, float(np.deg2rad(degrees)))
            state.body_q.assign(poses)
            solver.step(state, out, None, None, 1.0 / 240.0)
            test.assertTrue(out.tendon_guide_active.numpy()[1])
            angle = out.tendon_guide_wrap_angle.numpy()[1]
            test.assertAlmostEqual(np.rad2deg(angle), 350.0, delta=0.002)
            test.assertAlmostEqual(out.tendon_segment_material_length.numpy().sum() + 0.1 * angle, 6.0, delta=2.0e-5)

            # Reverse the prescribed motions from a fresh tangent start. The
            # potential bypass intersects the disk, so this negative wrap persists.
            solver = cls(model, iterations=1)
            state, out = model.state(), model.state()
            for body, degrees in ((left, 175), (right, -175)):
                poses[body, 3:] = wp.quat_from_axis_angle(axis, float(np.deg2rad(degrees)))
            state.body_q.assign(poses)
            capture = StdOutCapture()
            wp.synchronize_device(device)
            capture.begin()
            try:
                solver.step(state, out, None, None, 1.0 / 240.0)
                solver.step(out, state, None, None, 1.0 / 240.0)
                wp.synchronize_device(device)
            finally:
                message = capture.end()
            test.assertTrue(state.tendon_guide_active.numpy()[1])
            test.assertAlmostEqual(np.rad2deg(state.tendon_guide_wrap_angle.numpy()[1]), -350.0, delta=0.002)
            if sys.platform != "win32":
                test.assertIn("remains engaged with a negative wrap", message)


@wp.kernel
def _measure_engagement_split(lengths: wp.array[wp.vec2], out: wp.array[wp.vec2]):
    i = wp.tid()
    left, right = _split_free_material(2.1e-6, lengths[i][0], lengths[i][1], 1.0e-6)
    out[i] = wp.vec2(left, right)


def test_engagement_split_preserves_material(test, device):
    """Leave enough material for both new segments when either hits its floor."""
    legs = wp.array([(1.0, 9.0), (9.0, 1.0)], dtype=wp.vec2, device=device)
    rest = wp.empty(2, dtype=wp.vec2, device=device)
    wp.launch(_measure_engagement_split, dim=2, inputs=[legs], outputs=[rest], device=device)
    np.testing.assert_allclose(rest.numpy(), [[1e-6, 1.1e-6], [1.1e-6, 1e-6]], rtol=2e-7, atol=0)


def test_dynamic_roller_authored_long_arc(test, device):
    """Distinguish bypass, 350-degree, and 710-degree routes with identical guides."""
    for turns, degrees in ((None, 0), (0, 350), (1, 710)):
        model = _winding_fixture(device, 1, turns, degrees=350.0, preload=True, dynamic=True)
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            with test.subTest(solver=solver_type.__name__, turns=turns):
                solver = solver_type(model, iterations=3)
                state, out = model.state(), model.state()
                solver.step(state, out, None, None, 1.0 / 240.0)
                test.assertEqual(bool(out.tendon_guide_active.numpy()[1]), turns is not None)
                angle = out.tendon_guide_wrap_angle.numpy()[1]
                test.assertAlmostEqual(np.rad2deg(angle), degrees, delta=0.002)
                if turns is not None:
                    # The initial preload slips at 350 degrees but sticks at 710.
                    tension = (2.0 / out.tendon_segment_material_length.numpy() - 1.0) / 0.01
                    test.assertAlmostEqual(
                        float(tension[0] / tension[1]),
                        min((2.0 / 1.98 - 1.0) / (2.0 / 1.99 - 1.0), np.exp(0.1 * angle)),
                        delta=0.002,
                    )


def test_dynamic_roller_first_step_across_pi(test, device):
    """Track a wrap that crosses 180 degrees on the engagement step."""
    radius = 0.1
    axis = wp.vec3(0.0, 1.0, 0.0)

    def anchor(side, degrees):
        rotation = wp.quat_from_axis_angle(axis, float(np.deg2rad(degrees)))
        return np.asarray(wp.quat_rotate(rotation, wp.vec3(side * radius, 0.0, -2.0)), dtype=np.float32)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    left, right = (
        builder.add_body(xform=wp.transform(p=anchor(side, angle)), mass=1.0, inertia=wp.mat33(np.eye(3)))
        for side, angle in ((-1, 0), (1, -182))
    )
    builder.add_tendon(
        [
            newton.TendonGuide(body=left),
            newton.TendonGuide(
                body=-1,
                guide_type=TendonGuideType.ROLLER,
                dynamic=True,
                radius=radius,
                axis=axis,
                material_length=3.0,
            ),
            newton.TendonGuide(body=right, material_length=3.0),
        ],
        compliance=0.01,
    )
    builder.color()
    model = builder.finalize(device=device)
    dt = 1.0 / 120.0
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model, iterations=3)
            state, out = model.state(), model.state()
            test.assertFalse(solver.tendon_guide_active.numpy()[1])
            poses, velocities = state.body_q.numpy(), state.body_qd.numpy()
            for body, side, start, end in ((left, -1, 0, -96), (right, 1, -175, -79)):
                poses[body, :3] = anchor(side, start)
                velocities[body, :3] = (anchor(side, end) - anchor(side, start)) / dt
            state.body_q.assign(poses)
            state.body_qd.assign(velocities)
            solver.step(state, out, None, None, dt)
            test.assertTrue(out.tendon_guide_active.numpy()[1])
            angle = out.tendon_guide_wrap_angle.numpy()[1]
            test.assertAlmostEqual(np.rad2deg(angle), 197.0, delta=0.01)
            test.assertAlmostEqual(out.tendon_segment_material_length.numpy().sum() + radius * angle, 6.0, delta=1.0e-5)


def test_fixed_roller_turns_capstan(test, device):
    """Check the friction limit for a half turn and for multiple complete turns."""
    for winding in (-1, 1):
        for turns in (0, 1, 5):
            model = _winding_fixture(device, winding, turns, preload=True)
            theta = np.pi + 2.0 * np.pi * turns
            for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
                for direct in (False, True):
                    with test.subTest(solver=solver_type.__name__, turns=turns, winding=winding, direct=direct):
                        solver = solver_type(model, iterations=3, tendon_material_direct=direct)
                        state, output = model.state(), model.state()
                        solver.step(state, output, None, None, 1.0 / 240.0)
                        if direct:
                            solver.check_tendon_material(output)
                            test.assertEqual(int(solver.tendon_cone_sweep_count.numpy()[0]), 0)
                        test.assertEqual(output.tendon_guide_wrap_angle.dtype, wp.float32)
                        test.assertAlmostEqual(float(output.tendon_guide_wrap_angle.numpy()[1]), theta, delta=2.0e-5)
                        np.testing.assert_allclose(
                            solver.tendon_guide_cap_ratio.numpy()[1], np.exp(0.1 * theta), rtol=5e-7
                        )
                        test.assertAlmostEqual(
                            float(solver.tendon_total_cable.numpy()[0]), 3.97 + 0.1 * theta, places=5
                        )
                        test.assertAlmostEqual(
                            float(get_tendon_total_lengths(solver, model, output)[0]), 4.0 + 0.1 * theta, places=5
                        )
                        tensions = (2.0 / output.tendon_segment_material_length.numpy() - 1.0) / 0.01
                        expected_ratio = min((2.0 / 1.98 - 1.0) / (2.0 / 1.99 - 1.0), np.exp(0.1 * theta))
                        test.assertAlmostEqual(float(tensions[0] / tensions[1]), expected_ratio, delta=0.002)


def test_fixed_roller_initial_long_arc(test, device):
    """Distinguish the signed short arc from the authored forward arc."""
    for winding in (-1, 1):
        for turns, expected in ((None, -0.2), (0, 359.8), (2, 1079.8)):
            model = _winding_fixture(device, winding, turns, degrees=359.8, axial_offset=1000.0)
            for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
                with test.subTest(solver=solver_type.__name__, winding=winding, turns=turns):
                    solver = solver_type(model, iterations=1)
                    test.assertAlmostEqual(np.rad2deg(solver.tendon_guide_wrap_angle.numpy()[1]), expected, places=3)
                    if turns is not None:
                        state, out = model.state(), model.state()
                        solver.reset(state)
                        start, end = get_tendon_cable_lines(solver, model, state)
                        chords = end.numpy()[2:] - start.numpy()[2:]
                        # The renderer only draws overlapping complete turns once.
                        visible = 359.8 if turns == 0 else 719.8
                        test.assertAlmostEqual(
                            np.linalg.norm(chords, axis=1).sum(), 0.1 * np.deg2rad(visible), delta=0.004
                        )
                        solver.step(state, out, None, None, 1.0 / 240.0)
                        test.assertAlmostEqual(np.rad2deg(out.tendon_guide_wrap_angle.numpy()[1]), expected, places=3)
                        test.assertAlmostEqual(
                            solver.tendon_total_cable.numpy()[0], 4.0 + 0.1 * np.deg2rad(expected), places=5
                        )
                        test.assertAlmostEqual(
                            solver.tendon_guide_cap_ratio.numpy()[1], np.exp(0.1 * np.deg2rad(expected)), places=5
                        )


def test_translated_roller_initial_wrap(test, device):
    """Distinguish exact tangency from a nearly full turn after an in-plane translation."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(mass=0.0, xform=wp.transform(p=wp.vec3(-15.0, -7.0, 0.0)))
    radius = 0.05
    normal = np.array([0.3, 1.0, 0.2])
    normal /= np.linalg.norm(normal)
    direction = np.cross(normal, [1.0, 0.0, 0.0])
    direction /= np.linalg.norm(direction)
    contact = radius * np.cross(normal, direction)
    end = contact + 0.9 * direction
    expected = []
    for dynamic in (False, True):
        for turns, tilt_deg, wrap_deg in ((0, 0.0, 0.0), (1, 0.0, 360.0), (0, 0.2, 359.8)):
            # Rotating the outgoing leg against the winding selects the long arc.
            angle = np.deg2rad(tilt_deg)
            rotated_end = np.cos(angle) * end + np.sin(angle) * np.cross(normal, end)
            builder.add_tendon(
                [
                    newton.TendonGuide(body=body, offset=tuple(contact - 0.7 * direction)),
                    newton.TendonGuide(
                        body=body,
                        guide_type=TendonGuideType.ROLLER,
                        axis=tuple(normal),
                        radius=radius,
                        orientation=-1,
                        initial_turns=turns,
                        dynamic=dynamic,
                        material_length=0.7,
                    ),
                    newton.TendonGuide(body=body, offset=tuple(rotated_end), material_length=0.9),
                ],
                compliance=0.01,
            )
            expected.append(np.deg2rad(wrap_deg))
    builder.color()
    model = builder.finalize(device=device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model, iterations=1)
            np.testing.assert_allclose(solver.tendon_guide_wrap_angle.numpy()[1::3], expected, atol=3.0e-5, rtol=0.0)
            np.testing.assert_allclose(
                solver.tendon_total_cable.numpy(), 1.6 + radius * np.array(expected), atol=2.0e-6
            )


def test_translated_axis_aligned_wraps(test, device):
    """Keep short, axis-aligned legs on the correct winding branch after translation."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))

    # At these offsets, rounding the neighboring anchors moves the tangents across 0 or pi.
    def body_at(x):
        return builder.add_body(mass=0.0, xform=wp.transform(p=wp.vec3(x, 0.0, 0.0)))

    half, moving_end, tangent = body_at(7.0), body_at(7.0), body_at(15.0)
    for body, end, end_point, turns, dynamic in (
        (half, moving_end, (0.1, 0.0, -0.1), None, False),
        (tangent, tangent, (-0.1, 0.0, 0.1), 0, False),
        (tangent, tangent, (-0.1, 0.0, 0.1), 0, True),
        (tangent, tangent, (-0.1, 0.0, 0.1), None, False),
    ):
        builder.add_tendon(
            [
                newton.TendonGuide(body=body, offset=(-0.1, 0.0, -0.1)),
                newton.TendonGuide(
                    body=body,
                    guide_type=TendonGuideType.ROLLER,
                    radius=0.1,
                    axis=(0.0, 1.0, 0.0),
                    mu=0.1,
                    material_length=0.1,
                    initial_turns=turns,
                    dynamic=dynamic,
                ),
                newton.TendonGuide(body=end, offset=end_point, material_length=0.1),
            ],
            compliance=0.01,
        )
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        solver = cls(model, iterations=2)
        initial = solver.tendon_guide_wrap_angle.numpy()[1::3].copy()
        with test.subTest(solver=cls.__name__, case="explicit tangency"):
            np.testing.assert_allclose(initial[1:3], 0.0, atol=1.0e-5)
            np.testing.assert_allclose(solver.tendon_total_cable.numpy()[1:3], 0.2, atol=1.0e-6)

        state, output = model.state(), model.state()
        capture = StdOutCapture()
        capture.begin()
        try:
            solver.step(state, output, None, None, 1.0 / 240.0)
            poses = output.body_q.numpy()
            poses[moving_end, 3:] = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), math.radians(-30.0))
            output.body_q.assign(poses)
            solver.step(output, state, None, None, 1.0 / 240.0)
            wp.synchronize_device(device)
        finally:
            message = capture.end()
        with test.subTest(solver=cls.__name__, case="default tangency"):
            test.assertNotIn("crossed the supported wrap range below zero", message)
        with test.subTest(solver=cls.__name__, case="unwind half turn"):
            test.assertAlmostEqual(initial[0], np.pi, delta=1.0e-5)
            expected = math.radians(150.0)
            test.assertAlmostEqual(state.tendon_guide_wrap_angle.numpy()[1], expected, delta=1.0e-5)
            test.assertAlmostEqual(solver.tendon_guide_cap_ratio.numpy()[1], math.exp(0.1 * expected), delta=2.0e-6)


def test_fixed_roller_wind_unwind(test, device):
    """Cross pi and two pi in both directions, then replay a saved trajectory."""
    for winding in (-1, 1):
        model = _winding_fixture(device, winding, None, degrees=170.0)
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            with test.subTest(solver=solver_type.__name__, winding=winding):
                solver = solver_type(model, iterations=3)
                state, output, saved = model.state(), model.state(), model.state()
                inventory = 4.0 + 0.1 * np.deg2rad(170.0)
                graphs = {}
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
                outward = (170, 179.9, 180.1, 260, 359.9, 360.1, 370)
                round_trip = (*outward, *reversed(outward[:-1]))
                previous_tension = None
                previous_angle = None
                for frame, degrees in enumerate((*round_trip, 370, 300, 200, 100, 5, 0)):
                    replay = frame == len(round_trip)
                    if replay:
                        state.assign(saved)
                    poses = state.body_q.numpy()
                    # Spin the roller under stationary legs when replaying the saved pose.
                    for body, change in ((0, 30.0 if replay else 0.0), (1, degrees - 180.0)):
                        poses[body, 3:] = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(np.deg2rad(change) * winding))
                    state.body_q.assign(poses)
                    if wp.get_device(device).is_cuda:
                        if id(state) not in graphs:
                            with wp.ScopedCapture(device=device) as scope:
                                solver.step(state, output, None, None, 1.0 / 240.0, observables=obs)
                            graphs[id(state)] = scope.graph
                        wp.capture_launch(graphs[id(state)])
                    else:
                        solver.step(state, output, None, None, 1.0 / 240.0, observables=obs)
                    state, output = output, state
                    wrap = float(state.tendon_guide_wrap_angle.numpy()[1])
                    test.assertAlmostEqual(np.rad2deg(wrap), degrees, delta=0.002)
                    test.assertAlmostEqual(
                        float(np.sum(state.tendon_segment_material_length.numpy())) + 0.1 * wrap,
                        inventory,
                        delta=2.0e-5,
                    )
                    tension = obs.tendon_segment_tension.numpy()
                    if previous_angle is not None and abs(degrees - previous_angle) < 0.3:
                        # Moving 0.2 degrees feeds only 0.35 mm of material at this radius.
                        np.testing.assert_allclose(tension, previous_tension, atol=0.04, rtol=0.0)
                    previous_tension, previous_angle = tension.copy(), degrees
                    if frame == len(outward) - 1:
                        saved.assign(state)
                solver.reset(state)
                test.assertAlmostEqual(np.rad2deg(state.tendon_guide_wrap_angle.numpy()[1]), 170.0, delta=0.002)


def test_fixed_half_turn_material_reference(test, device):
    """Keep either winding of a fixed half-circle positive, including world guides."""
    # This placement exposes cancellation in the centimetre-scale contact vectors.
    rotated_pose = wp.transform(
        wp.vec3(0.77568998, 0.62335008, 0.99493911),
        wp.quat(-0.84797758, 0.48976767, 0.04073934, 0.19849946),
    )
    for world_attached in (False, True):
        for winding in (-1, 1):
            for radius, height, pose in ((0.15, 1.0, wp.transform_identity()), (0.01, 0.2, rotated_pose)):
                _check_fixed_half_turn(test, device, world_attached, winding, radius, height, pose)


def _check_fixed_half_turn(test, device, world_attached, winding, radius, height, pose):
    """Check a half-turn and its example measurement in the same coordinate frame."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = -1 if world_attached else builder.add_body(mass=0.0, xform=pose)
    local_points = [
        wp.vec3(-winding * radius, 0.0, 0.0),
        wp.vec3(0.0, 0.0, height),
        wp.vec3(winding * radius, 0.0, 0.0),
    ]
    points = [wp.transform_point(pose, point) for point in local_points] if world_attached else local_points
    axis = wp.transform_vector(pose, wp.vec3(0.0, 1.0, 0.0)) if world_attached else wp.vec3(0.0, 1.0, 0.0)
    builder.add_tendon(
        [
            newton.TendonGuide(body=body, offset=points[0]),
            newton.TendonGuide(
                body=body,
                guide_type=TendonGuideType.ROLLER,
                offset=points[1],
                axis=axis,
                radius=radius,
                orientation=winding,
            ),
            newton.TendonGuide(body=body, offset=points[2]),
        ],
        compliance=1.0e-5,
    )
    builder.color()
    model = builder.finalize(device=device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__, world=world_attached, winding=winding, radius=radius):
            with warnings.catch_warnings():
                warnings.simplefilter("error", NewtonWarning)
                solver = solver_type(model, iterations=1)
            test.assertAlmostEqual(
                float(solver.tendon_total_cable.numpy()[0]), 2.0 * height + np.pi * radius, delta=1.0e-6
            )
            initial = model.state()
            solver.reset(initial)
            test.assertAlmostEqual(
                float(get_tendon_total_lengths(solver, model, initial)[0]),
                2.0 * height + np.pi * radius,
                delta=1.0e-6,
            )
            capture = StdOutCapture()
            wp.synchronize_device(device)
            capture.begin()
            try:
                solver._update_tendon_cone_rows(model, model.body_q, report_unsupported_wrap=True)
                wp.synchronize_device(device)
            finally:
                message = capture.end()
            if sys.platform != "win32":
                test.assertNotIn("crossed the supported wrap range", message)


def test_dynamic_route_activation_uses_accepted_pose(test, device):
    """Route activation should not use the inertial predictor pose."""
    with wp.ScopedDevice(device):
        model, candidate, candidate_guide = build_force_driven_dynamic_route(device)
        solver = newton.solvers.SolverXPBD(model, iterations=1, joint_linear_relaxation=1.0)
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        test.assertFalse(solver.tendon_guide_active.numpy()[candidate_guide])
        body_qd = state_0.body_qd.numpy()
        body_qd[candidate, 0] = -24.0
        state_0.body_qd.assign(body_qd)

        solver.step(state_0, state_1, model.control(), None, 1.0 / 120.0)

        test.assertLess(abs(float(state_1.body_q.numpy()[candidate, 0])), 0.1)
        test.assertFalse(
            solver.tendon_guide_active.numpy()[candidate_guide],
            "The predictor crossed the cable, but activation belongs to the accepted step-start pose",
        )


def test_xpbd_tendon_diagnostics_match_final_pose(test, device):
    """Reported tendon geometry and tension should use the completed XPBD pose."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
        body_l = builder.add_body(
            xform=wp.transform(p=wp.vec3(-0.5, 0.0, 0.0)),
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
        )
        body_r = builder.add_body(
            xform=wp.transform(p=wp.vec3(0.5, 0.0, 0.0)),
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
        )
        compliance = 1.0e-5
        damping = 1.0
        rest_length = 0.5
        route = []
        route.append(newton.TendonGuide(body=body_l, guide_type=TendonGuideType.ANCHOR))
        route.append(
            newton.TendonGuide(
                body=body_r,
                guide_type=TendonGuideType.ANCHOR,
                material_length=rest_length,
            )
        )
        builder.add_tendon(route, compliance=compliance / rest_length, damping=damping * rest_length)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverXPBD(model, iterations=1, joint_linear_relaxation=1.0)
        state_0 = model.state()
        state_1 = model.state()

        obs = solver.observables(
            {solver.ObservableKind.TENDON_SEGMENT_TENSION, solver.ObservableKind.TENDON_SEGMENT_LENGTH}
        )
        solver.step(state_0, state_1, model.control(), None, 1.0 / 60.0, observables=obs)

        body_q = state_1.body_q.numpy()
        direction = body_q[body_r, :3] - body_q[body_l, :3]
        final_length = float(np.linalg.norm(direction))
        direction /= final_length
        body_qd = state_1.body_qd.numpy()
        expected_damping_tension = damping * float(np.dot(direction, body_qd[body_r, :3] - body_qd[body_l, :3]))
        attachment_l = solver.tendon_segment_attachment_l.numpy()[0]
        attachment_r = solver.tendon_segment_attachment_r.numpy()[0]
        attachment_length = float(np.linalg.norm(attachment_r - attachment_l))
        expected_material_tension = max((final_length - rest_length) / compliance, 0.0)

        test.assertAlmostEqual(float(obs.tendon_segment_length.numpy()[0]), final_length, delta=1.0e-6)
        test.assertAlmostEqual(
            float(obs.tendon_segment_tension.numpy()[0]),
            max(expected_material_tension + expected_damping_tension, 0.0),
            delta=1.0e-3,
        )
        test.assertLess(final_length, 0.75, "The solve must move the endpoints enough to expose stale diagnostics")
        test.assertAlmostEqual(attachment_length, final_length, delta=1.0e-6)
        test.assertAlmostEqual(
            float(solver.tendon_segment_material_tension.numpy()[0]),
            expected_material_tension,
            delta=1.0e-3,
        )
        test.assertAlmostEqual(
            float(solver.tendon_segment_damping_tension.numpy()[0]),
            expected_damping_tension,
            delta=1.0e-3,
        )


def test_xpbd_tendon_observables_after_rebound(test, device, *, direct=False):
    """Balance differently damped segments at a frictionless pinhole after rebound."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        cfg = builder.ShapeConfig(restitution=1.0, mu=0.0)
        builder.add_ground_plane(cfg=cfg)
        ball = builder.add_body(xform=wp.transform(p=(0.0, 0.0, 0.05)), mass=1.0)
        builder.add_shape_sphere(ball, radius=0.05, cfg=cfg)
        material = {"material_length": 0.48}
        damping = 0.5
        builder.add_tendon(
            [
                newton.TendonGuide(body=-1, offset=(0.0, 0.0, 1.05)),
                newton.TendonGuide(body=-1, guide_type=TendonGuideType.PINHOLE, offset=(0.0, 0.0, 0.55), **material),
                newton.TendonGuide(body=ball, **material),
            ],
            compliance=0.05 / 0.48,
            damping=damping * 0.48,
        )
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        control = model.control()
        dt = 1.0 / 60.0
        for relaxation in (0.8, 1.0):
            with test.subTest(rigid_contact_relaxation=relaxation):
                solver = newton.solvers.SolverXPBD(
                    model,
                    iterations=2,
                    enable_restitution=True,
                    rigid_contact_relaxation=relaxation,
                    tendon_material_direct=direct,
                    tendon_settle_tol=1.0e-6,
                )
                k = solver.ObservableKind
                obs = solver.observables({k.TENDON_SEGMENT_TENSION, k.TENDON_SEGMENT_ELONGATION})
                state, out = model.state(), model.state()
                state.body_qd.assign(np.array([[0.0, 0.0, -2.0, 0.0, 0.0, 0.0]], dtype=np.float32))
                pipeline.collide(state, contacts)
                solver.step(state, out, control, contacts, dt, observables=obs)

                if direct:
                    solver.check_tendon_material(out)
                rebound_speed = out.body_qd.numpy()[ball, 2]
                test.assertGreater(rebound_speed, 1.0)
                stretch = obs.tendon_segment_elongation.numpy()
                test.assertTrue(np.all(stretch > 0.01))
                # Both segments start 0.5 m long. On rebound the ball shortens
                # the route at rebound_speed; the other two guides are fixed.
                initial_stretch = 0.5 - material["material_length"]
                material_length = out.tendon_segment_material_length.numpy()
                strain = stretch / material_length
                strain_rate = (strain - initial_stretch / material["material_length"]) / dt
                damping_rate = np.clip(strain_rate, -rebound_speed / material["material_length"], 0.0)
                tension = obs.tendon_segment_tension.numpy()
                np.testing.assert_allclose(
                    tension, material["material_length"] * (strain / 0.05 + damping * damping_rate), atol=1e-5
                )
                test.assertAlmostEqual(float(tension[0]), float(tension[1]), delta=1e-5)
                test.assertAlmostEqual(float(out.tendon_segment_material_length.numpy().sum()), 0.96, delta=1e-6)

                # On the following steps the ball moves toward the pinhole, unloading
                # the tendon. A redistribution of material must not create a second pull.
                for _ in range(2):
                    state, out = out, state
                    pipeline.collide(state, contacts)
                    solver.step(state, out, control, contacts, dt, observables=obs)
                    if direct:
                        solver.check_tendon_material(out)
                    np.testing.assert_allclose(obs.tendon_segment_tension.numpy(), 0.0, atol=1e-5)
                    test.assertAlmostEqual(float(out.tendon_segment_material_length.numpy().sum()), 0.96, delta=1e-6)
                    test.assertAlmostEqual(float(out.body_qd.numpy()[ball, 2]), 2.0, delta=1e-4)


def test_dynamic_route_neighbor_matrix_conserves_material(test, device):
    """Route transitions should conserve material for every supported neighbor-type pair."""
    with wp.ScopedDevice(device):
        neighbor_types = (TendonGuideType.ANCHOR, TendonGuideType.PINHOLE, TendonGuideType.ROLLER)
        for orientation in (-1, 1):
            for left_type in neighbor_types:
                for right_type in neighbor_types:
                    with test.subTest(orientation=orientation, left_type=left_type, right_type=right_type):
                        model, candidate, candidate_guide, inactive_position, active_position = (
                            build_dynamic_route_neighbor_matrix_case(device, left_type, right_type, orientation)
                        )
                        solver = newton.solvers.SolverXPBD(model, iterations=1, joint_linear_relaxation=1.0)
                        state_0, state_1 = model.state(), model.state()

                        test.assertFalse(solver.tendon_guide_active.numpy()[candidate_guide])
                        expected_material_length = _route_material_length(solver, model, state_0)

                        body_q = state_0.body_q.numpy()
                        body_q[candidate, :3] = active_position
                        state_0.body_q.assign(body_q)
                        solver.step(state_0, state_1, model.control(), None, 1.0 / 4800.0)

                        test.assertTrue(solver.tendon_guide_active.numpy()[candidate_guide])
                        actual_material_length = _route_material_length(solver, model, state_1)
                        test.assertAlmostEqual(actual_material_length, expected_material_length, delta=1.0e-5)

                        body_q = state_1.body_q.numpy()
                        body_q[candidate, :3] = inactive_position
                        state_1.body_q.assign(body_q)
                        solver.step(state_1, state_0, model.control(), None, 1.0 / 4800.0)

                        test.assertFalse(solver.tendon_guide_active.numpy()[candidate_guide])
                        actual_material_length = _route_material_length(solver, model, state_0)
                        test.assertAlmostEqual(actual_material_length, expected_material_length, delta=1.0e-5)


def test_dynamic_route_initial_state_matches_geometry(test, device):
    """Dynamic guides should resolve their initial state before measuring rest lengths."""
    with wp.ScopedDevice(device):
        inactive_model, _, inactive_guide = build_force_driven_dynamic_route(device)
        inactive_solver = newton.solvers.SolverXPBD(inactive_model, iterations=8, joint_linear_relaxation=1.0)
        active_model, _, _, active_guide = build_loaded_dynamic_route(True, device)
        active_solver = newton.solvers.SolverXPBD(active_model, iterations=8, joint_linear_relaxation=1.0)

        test.assertNotEqual(
            int(inactive_model.tendon_guide_flags.numpy()[inactive_guide]) & int(TendonGuideFlags.DYNAMIC),
            0,
        )
        test.assertFalse(inactive_solver.tendon_guide_active.numpy()[inactive_guide])
        test.assertNotEqual(
            int(active_model.tendon_guide_flags.numpy()[active_guide]) & int(TendonGuideFlags.DYNAMIC),
            0,
        )
        test.assertTrue(active_solver.tendon_guide_active.numpy()[active_guide])


def test_inactive_dynamic_route_preserves_authored_rest_length(test, device):
    """An initially inactive roller should merge both authored adjacent rests."""
    with wp.ScopedDevice(device):
        model, candidate_guide = build_explicit_inactive_dynamic_route(device)
        solver = newton.solvers.SolverXPBD(model, iterations=1)

        test.assertFalse(solver.tendon_guide_active.numpy()[candidate_guide])
        active = solver.tendon_segment_active.numpy().astype(bool)
        test.assertAlmostEqual(float(np.sum(solver.tendon_segment_material_length.numpy()[active])), 1.0, delta=1.0e-6)


def test_segment_observables(test, device):
    """Read a taut bypass and a slack segment in stable slots, including graph replay."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(mass=0.0, is_kinematic=True)
        anchor = newton.TendonGuide(body=body, offset=(0.0, 0.0, -0.5))
        end = (0.0, 0.0, 0.5)
        builder.add_tendon(
            [
                anchor,
                newton.TendonGuide(body=-1, offset=end, material_length=1.1),
            ],
            compliance=0.001,
        )
        builder.add_tendon(
            [
                anchor,
                newton.TendonGuide(
                    body=-1,
                    offset=(0.25, 0.0, 0.0),
                    axis=(0.0, 1.0, 0.0),
                    guide_type=TendonGuideType.ROLLER,
                    radius=0.1,
                    orientation=1,
                    dynamic=True,
                    material_length=0.4,
                ),
                newton.TendonGuide(body=-1, offset=end, material_length=0.5),
            ],
            compliance=0.001,
        )
        builder.color()
        model = builder.finalize(device=device)
        np.testing.assert_array_equal(model.tendon_segment_start.numpy(), [0, 1, 3])
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            with test.subTest(solver=solver_type.__name__):
                solver = solver_type(model, iterations=2)
                k = solver.ObservableKind
                obs = solver.observables(
                    {
                        k.TENDON_SEGMENT_LENGTH,
                        k.TENDON_SEGMENT_ELONGATION,
                        k.TENDON_SEGMENT_TENSION,
                        k.TENDON_SEGMENT_ACTIVE,
                    }
                )
                a, b, control = model.state(), model.state(), model.control()

                solver.step(a, b, control, None, 1.0 / 60.0, observables=obs)
                if model.device.is_cuda:
                    with wp.ScopedCapture(device=model.device) as capture:
                        solver.step(a, b, control, None, 1.0 / 60.0, observables=obs)
                    obs.tendon_segment_length.fill_(-1.0)
                    wp.capture_launch(capture.graph)
                np.testing.assert_array_equal(b.tendon_guide_active.numpy(), [True, True, True, False, True])
                np.testing.assert_array_equal(obs.tendon_segment_active.numpy(), [True, True, False])
                np.testing.assert_allclose(obs.tendon_segment_length.numpy(), [1.0, 1.0, 0.0], atol=1e-6)
                np.testing.assert_allclose(obs.tendon_segment_elongation.numpy(), [-0.1, 0.1, 0.0], atol=1e-6)
                np.testing.assert_allclose(
                    obs.tendon_segment_tension.numpy(), [0.0, (1.0 / 0.9 - 1.0) / 0.001, 0.0], atol=1e-3
                )
                obs.tendon_segment_length.fill_(-1.0)
                obs.tendon_segment_tension.fill_(-1.0)
                solver.step(b, a, control, None, 1.0 / 60.0, observables=obs.select({k.TENDON_SEGMENT_TENSION}))
                np.testing.assert_array_equal(obs.tendon_segment_length.numpy(), [-1.0] * 3)
                np.testing.assert_allclose(
                    obs.tendon_segment_tension.numpy(), [0.0, (1.0 / 0.9 - 1.0) / 0.001, 0.0], atol=1e-3
                )
                if solver_type is newton.solvers.SolverVBD:
                    solver.iterations = 0
                    test.assertNotIn(k.TENDON_SEGMENT_TENSION, solver.supported_observables)
                    with test.assertRaisesRegex(ValueError, "at least one iteration"):
                        solver.step(a, b, control, None, 1.0 / 60.0, observables=obs)


def test_inactive_dynamic_route_preserves_mixed_rest_length(test, device):
    """Automatic material should fill the part not assigned an explicit rest length."""
    with wp.ScopedDevice(device):
        model, candidate_guide = build_explicit_inactive_dynamic_route(device, rest_lengths=(-1.0, 0.6))
        solver = newton.solvers.SolverXPBD(model, iterations=1)

        test.assertFalse(solver.tendon_guide_active.numpy()[candidate_guide])
        active = solver.tendon_segment_active.numpy().astype(bool)
        test.assertAlmostEqual(float(np.sum(solver.tendon_segment_material_length.numpy()[active])), 1.0, delta=1.0e-6)


def test_xpbd_reset_restores_tendon_material_state(test, device):
    """Reset should restore mutable tendon rest lengths and route history."""
    with wp.ScopedDevice(device):
        model, pulley = build_kinematic_rolling_transport(mu=10.0, pre_stretch=0.08)
        solver = newton.solvers.SolverXPBD(model, iterations=1)
        state_0, state_1 = model.state(), model.state()
        initial_rest = solver.tendon_segment_material_length.numpy().copy()
        initial_local_l = solver.tendon_segment_attachment_l_local.numpy().copy()
        initial_local_r = solver.tendon_segment_attachment_r_local.numpy().copy()

        body_q = state_0.body_q.numpy()
        angle = 0.4
        body_q[pulley, 3:] = np.array([0.0, 0.0, np.sin(0.5 * angle), np.cos(0.5 * angle)], dtype=np.float32)
        state_0.body_q.assign(body_q)
        solver.step(state_0, state_1, model.control(), None, 1.0 / 60.0)
        test.assertGreater(float(np.max(np.abs(solver.tendon_segment_material_length.numpy() - initial_rest))), 1.0e-4)

        solver.reset(state_1)
        np.testing.assert_allclose(solver.tendon_segment_material_length.numpy(), initial_rest, atol=1.0e-7)
        np.testing.assert_allclose(solver.tendon_segment_attachment_l_local.numpy(), initial_local_l, atol=1.0e-7)
        np.testing.assert_allclose(solver.tendon_segment_attachment_r_local.numpy(), initial_local_r, atol=1.0e-7)

        solver.step(state_1, state_0, model.control(), None, 1.0 / 60.0)
        np.testing.assert_allclose(solver.tendon_segment_material_length.numpy(), initial_rest, atol=1.0e-7)


def test_circle_pair_tangents_match_geometry(test, device):
    """Check planar tangency independently of seeds, overlap, winding, and axis sign."""
    with wp.ScopedDevice(device):
        for radius_l, radius_r, distance, opposite in (
            (0.3, 0.3, 0.25, False),
            (0.3, 0.3, 0.02, False),
            (0.3, 0.3, 0.005, False),
            (0.3, 0.1, 0.25, False),
            (0.1, 0.1, 0.201, True),
            (0.1, 0.2, 0.8, True),
        ):
            for winding in (-1, 1):
                for axis_sign in (-1, 1):
                    with test.subTest(radii=(radius_l, radius_r), opposite=opposite, winding=winding, axis=axis_sign):
                        centers = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, distance]], dtype=np.float32)
                        normal_r = (0.0, float(axis_sign), 0.0)
                        winding_r = winding * axis_sign * (-1 if opposite else 1)
                        outputs = wp.empty(2, dtype=wp.vec3)
                        seeds = wp.array(centers, dtype=wp.vec3)
                        wp.launch(
                            _measure_circle_pair_attachments,
                            dim=1,
                            inputs=[
                                *map(wp.vec3, centers),
                                wp.vec3(0.0, 1.0, 0.0),
                                wp.vec3(normal_r),
                                radius_l,
                                radius_r,
                                winding,
                                winding_r,
                                seeds,
                            ],
                            outputs=[outputs],
                        )
                        points = outputs.numpy().copy()
                        span = points[1] - points[0]
                        test.assertGreater(float(np.linalg.norm(span)), 0.0)
                        direction = span / np.linalg.norm(span)
                        for index, radius in enumerate((radius_l, radius_r)):
                            radial = points[index] - centers[index]
                            test.assertAlmostEqual(float(np.linalg.norm(radial)), radius, delta=2.0e-7)
                            test.assertAlmostEqual(float(radial[1]), 0.0, delta=2.0e-7)
                            test.assertAlmostEqual(float(np.dot(radial, direction)), 0.0, delta=2.0e-6)
                        test.assertLess(float(points[0, 0]) * winding, 0.0)
                        host_points = _segment_attachment_points_np(
                            *centers,
                            int(TendonGuideType.ROLLER),
                            int(TendonGuideType.ROLLER),
                            radius_l,
                            radius_r,
                            winding,
                            winding_r,
                            np.array([0.0, 1.0, 0.0]),
                            np.array(normal_r),
                        )
                        np.testing.assert_allclose(points, host_points, atol=2.0e-7)
                        # Changing the iterative seed must not select a different planar route.
                        seeds.assign(centers + np.array([0.025, 0.0, -0.04], dtype=np.float32))
                        wp.launch(
                            _measure_circle_pair_attachments,
                            dim=1,
                            inputs=[
                                *map(wp.vec3, centers),
                                wp.vec3(0.0, 1.0, 0.0),
                                wp.vec3(normal_r),
                                radius_l,
                                radius_r,
                                winding,
                                winding_r,
                                seeds,
                            ],
                            outputs=[outputs],
                        )
                        np.testing.assert_array_equal(outputs.numpy(), points)

        # Axial offsets and small tilts must not resurrect the center-seeded
        # iteration's large error on nearly concentric circles.
        for tilt in (0.0, 2.0e-6, 5.0e-4):
            normal_l = np.array([0.0, 1.0, 0.0])
            normal_r_np = np.array([math.sin(tilt), math.cos(tilt), 0.0])
            centers = np.array([[0.0, 0.0, 0.0], [0.0, 0.001, 0.005]], dtype=np.float32)
            seeds = wp.array(centers, dtype=wp.vec3)
            wp.launch(
                _measure_circle_pair_attachments,
                dim=1,
                inputs=[*map(wp.vec3, centers), wp.vec3(normal_l), wp.vec3(normal_r_np), 0.3, 0.3, 1, 1, seeds],
                outputs=[outputs],
            )
            points = outputs.numpy()
            host = np.array(
                _segment_attachment_points_np(
                    *centers,
                    int(TendonGuideType.ROLLER),
                    int(TendonGuideType.ROLLER),
                    0.3,
                    0.3,
                    1,
                    1,
                    normal_l,
                    normal_r_np,
                )
            )
            for measured in (points, host):
                span = measured[1] - measured[0]
                direction = span / np.linalg.norm(span)
                for index, normal in enumerate((normal_l, normal_r_np)):
                    radial = measured[index] - centers[index]
                    test.assertAlmostEqual(float(np.linalg.norm(radial)), 0.3, delta=2.0e-7)
                    test.assertAlmostEqual(float(np.dot(radial, normal)), 0.0, delta=2.0e-7)
                    test.assertAlmostEqual(float(np.dot(radial, direction)), 0.0, delta=2.0e-6)
                if tilt == 0.0:
                    np.testing.assert_allclose(measured, centers + np.array([-0.3, 0.0, 0.0]), atol=2.0e-7, rtol=0.0)

        # Tilted contacts must remain in their own circle planes.
        tilt = 5.0e-4
        normal_r = wp.vec3(math.sin(tilt), math.cos(tilt), 0.0)
        centers = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]], dtype=np.float32)
        seeds = wp.array(centers, dtype=wp.vec3)
        wp.launch(
            _measure_circle_pair_attachments,
            dim=1,
            inputs=[*map(wp.vec3, centers), wp.vec3(0.0, 1.0, 0.0), normal_r, 0.1, 0.1, 1, 1, seeds],
            outputs=[outputs],
        )
        point_r = outputs.numpy()[1]
        test.assertAlmostEqual(float(np.dot(point_r - centers[1], np.array(normal_r))), 0.0, delta=1.0e-7)

        # Small coplanar rollers must keep the analytic route after world placement.
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
        normal = wp.quat_rotate(rotation, wp.vec3(0.0, 1.0, 0.0))
        for translation in (0.0, 5.0, 20.0):
            pose = wp.transform(wp.vec3(translation), rotation)
            centers = [wp.transform_point(pose, wp.vec3(0.0, 0.0, z)) for z in (0.0, 0.05)]
            seeds = wp.array(centers, dtype=wp.vec3)
            wp.launch(
                _measure_circle_pair_attachments,
                dim=1,
                inputs=[*centers, normal, normal, 0.1, 0.1, 1, 1, seeds],
                outputs=[outputs],
            )
            expected = np.array([wp.transform_point(pose, wp.vec3(-0.1, 0.0, z)) for z in (0.0, 0.05)])
            np.testing.assert_allclose(outputs.numpy(), expected, rtol=0.0, atol=5.0e-6)
            host = _segment_attachment_points_np(
                *map(np.asarray, centers),
                int(TendonGuideType.ROLLER),
                int(TendonGuideType.ROLLER),
                0.1,
                0.1,
                1,
                1,
                np.asarray(normal),
                np.asarray(normal),
            )
            np.testing.assert_allclose(host, expected, rtol=0.0, atol=5.0e-6)


def _build_circle_neighbor_route(device, winding=1):
    """Build a straight tangent route with one dynamic candidate between equal circles."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    bodies = [
        builder.add_body(xform=wp.transform(p=wp.vec3(p)), mass=0.0)
        for p in ((0.0, 0.0, -0.125), (0.0, 0.0, 0.0), (0.0, 0.0, 0.125))
    ]
    guides = [newton.TendonGuide(body=-1, offset=(-0.3 * winding, 0.0, -1.0))]
    for i, body in enumerate(bodies):
        guides.append(
            newton.TendonGuide(
                body=body,
                guide_type=TendonGuideType.ROLLER,
                radius=0.1 if i == 1 else 0.3,
                axis=(0.0, 1.0, 0.0),
                orientation=winding,
                dynamic=i == 1,
                mu=0.3,
            )
        )
    guides.append(newton.TendonGuide(body=-1, offset=(-0.3 * winding, 0.0, 1.0)))
    builder.add_tendon(guides, compliance=0.01)
    builder.color()
    return builder.finalize(device=device), bodies


def test_dynamic_route_overlapping_neighbors(test, device):
    """Use the valid external tangent even when neighboring circles overlap."""
    with wp.ScopedDevice(device):
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            for winding in (-1, 1):
                with test.subTest(solver=solver_type.__name__, winding=winding):
                    model, bodies = _build_circle_neighbor_route(device, winding)
                    solver = solver_type(model, iterations=1)
                    test.assertFalse(solver.tendon_guide_active.numpy()[2])
                    test.assertAlmostEqual(float(solver.tendon_guide_route_rest_length.numpy()[2]), 0.25, delta=2.0e-7)
                    test.assertAlmostEqual(float(solver.tendon_segment_length.numpy()[1]), 0.25, delta=2.0e-7)
                    state, output = model.state(), model.state()
                    solver.step(state, output, model.control(), None, 1.0 / 600.0)
                    test.assertFalse(output.tendon_guide_active.numpy()[2])
                    np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), 0.0, atol=2.0e-5)
                    poses = model.body_q.numpy()
                    for prior in (False, True):
                        for x, expected in ((-0.25, True), (0.0, False)):
                            poses[bodies[1], 0] = x * winding
                            model.body_q.assign(poses)
                            active = solver.tendon_guide_active.numpy()
                            active[2] = prior
                            solver.tendon_guide_active.assign(active)
                            solver._update_tendon_guide_active(model, model.body_q)
                            test.assertEqual(bool(solver.tendon_guide_active.numpy()[2]), expected)

                    for tilt in (0.0, 2.0e-6, 5.0e-4):
                        poses[bodies[0], :3] = (0.0, 0.0, -0.005)
                        poses[bodies[2], :3] = (0.0, 0.001, 0.005)
                        poses[bodies[2], 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -tilt))
                        for prior in (False, True):
                            for x, expected in ((-0.25, True), (0.0, False)):
                                poses[bodies[1], :3] = (x * winding, 0.0, 0.0)
                                model.body_q.assign(poses)
                                active[2] = prior
                                solver.tendon_guide_active.assign(active)
                                solver._update_tendon_guide_active(model, model.body_q)
                                test.assertEqual(bool(solver.tendon_guide_active.numpy()[2]), expected)

                    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
                    for translation in (5.0, 20.0):
                        placement = wp.transform(wp.vec3(translation), rotation)
                        for prior in (False, True):
                            for x, expected in ((-0.25, True), (0.0, False)):
                                for index, z in enumerate((-0.125, 0.0, 0.125)):
                                    local = wp.transform(wp.vec3(x * winding if index == 1 else 0.0, 0.0, z))
                                    poses[bodies[index]] = np.asarray(wp.transform_multiply(placement, local))
                                model.body_q.assign(poses)
                                active[2] = prior
                                solver.tendon_guide_active.assign(active)
                                solver._update_tendon_guide_active(model, model.body_q)
                                test.assertEqual(bool(solver.tendon_guide_active.numpy()[2]), expected)


def test_dynamic_route_accepts_short_spans_and_small_radii(test, device):
    """Activate valid routes without a diameter cutoff or an absolute engagement gap."""
    with wp.ScopedDevice(device):
        for radius, half_span, engaged_x in ((0.01, 0.0025, 0.0098), (5.0e-5, 5.0e-4, 4.5e-5)):
            # Both endpoints are outside the circle even when the bypass is shorter
            # than its diameter. The incoming and outgoing tangents have positive wrap.
            test.assertGreater(math.hypot(engaged_x, half_span), radius)
            for winding in (-1, 1):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                circle = builder.add_body(xform=wp.transform(p=wp.vec3(2.0 * radius * winding, 0.0, 0.0)), mass=0.0)
                builder.add_tendon(
                    [
                        newton.TendonGuide(body=-1, offset=(0.0, 0.0, -half_span)),
                        newton.TendonGuide(
                            body=circle,
                            guide_type=TendonGuideType.ROLLER,
                            radius=radius,
                            axis=(0.0, 1.0, 0.0),
                            orientation=winding,
                            dynamic=True,
                            mu=0.3,
                        ),
                        newton.TendonGuide(body=-1, offset=(0.0, 0.0, half_span)),
                    ],
                    compliance=0.01,
                )
                builder.color()
                model = builder.finalize(device=device)
                for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
                    with test.subTest(radius=radius, half_span=half_span, winding=winding, solver=solver_type.__name__):
                        solver = solver_type(model, iterations=1)
                        state, output = model.state(), model.state()
                        test.assertFalse(solver.tendon_guide_active.numpy()[1])
                        poses = state.body_q.numpy()
                        # Exercise engagement, retention, release, and re-engagement
                        # through real solver steps, including route material updates.
                        for x, expected in (
                            (engaged_x, True),
                            (engaged_x, True),
                            (2.0 * radius, False),
                            (engaged_x, True),
                        ):
                            poses[circle, 0] = x * winding
                            state.body_q.assign(poses)
                            solver.step(state, output, model.control(), None, 1.0 / 600.0)
                            test.assertEqual(bool(output.tendon_guide_active.numpy()[1]), expected)
                            np.testing.assert_array_equal(solver.tendon_segment_active.numpy(), [1, int(expected)])
                            test.assertTrue(np.isfinite(solver.tendon_segment_material_tension.numpy()).all())
                            state, output = output, state


def test_dynamic_route_nonplanar_roundoff(test, device):
    """Decide activation when a nonplanar bypass has converged to float32 precision."""
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
    normal = wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, 1.0))
    tilted = wp.quat_rotate(
        rotation, wp.quat_rotate(wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 1.0e-4), wp.vec3(0.0, 0.0, 1.0))
    )
    for translation in (5.0, 20.0, 50.0):
        with test.subTest(translation=translation):
            placement = wp.transform(wp.vec3(translation), rotation)
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            candidate = builder.add_body(
                xform=wp.transform(wp.transform_point(placement, wp.vec3(0.025, 0.0, 0.0)), rotation), mass=0.0
            )
            points = [(-0.3, -0.1, 0.0), (0.0, 0.0, 0.0), (0.025, 0.0, 0.0), (0.05, 0.0, 0.0), (0.35, -0.1, 0.0)]
            guides = []
            for index, point in enumerate(points):
                guides.append(
                    newton.TendonGuide(
                        body=candidate if index == 2 else -1,
                        offset=wp.vec3() if index == 2 else wp.transform_point(placement, wp.vec3(point)),
                        guide_type=TendonGuideType.ANCHOR if index in (0, 4) else TendonGuideType.ROLLER,
                        axis=wp.vec3(0.0, 0.0, 1.0) if index == 2 else (tilted if index == 3 else normal),
                        radius=0.0 if index in (0, 4) else (0.02 if index == 2 else 0.1),
                        dynamic=index == 2,
                        mu=0.0 if index in (0, 4) else 0.3,
                    )
                )
            builder.add_tendon(guides, compliance=0.01)
            model = builder.finalize(device=device)
            solver = newton.solvers.SolverXPBD(model, iterations=1)
            poses = model.body_q.numpy()
            for prior in (False, True):
                for y, expected in ((-0.09, True), (0.0, False)):
                    poses[candidate, :3] = np.asarray(wp.transform_point(placement, wp.vec3(0.025, y, 0.0)))
                    model.body_q.assign(poses)
                    active = solver.tendon_guide_active.numpy()
                    active[2] = prior
                    solver.tendon_guide_active.assign(active)
                    solver._update_tendon_guide_active(model, model.body_q)
                    test.assertEqual(bool(solver.tendon_guide_active.numpy()[2]), expected)


def test_dynamic_route_missing_bypass_preserves_state(test, device):
    """Keep either previous state for a missing tangent, then resume on valid geometry."""
    with wp.ScopedDevice(device):
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            model, bodies = _build_circle_neighbor_route(device)
            solver = solver_type(model, iterations=1)
            poses = model.body_q.numpy()
            # Containment has no external tangent. Coincident circles have no unique one.
            for distance in (0.0, 0.05):
                for prior in (False, True):
                    radii = model.tendon_guide_radius.numpy()
                    radii[3] = 0.2 if distance else 0.3
                    model.tendon_guide_radius.assign(radii)
                    poses[bodies[2], 2] = poses[bodies[0], 2] + distance
                    poses[bodies[1], :3] = (0.0, 0.0, -0.1)
                    model.body_q.assign(poses)
                    active = solver.tendon_guide_active.numpy()
                    active[2] = prior
                    solver.tendon_guide_active.assign(active)
                    solver._update_tendon_guide_active(model, model.body_q)
                    test.assertEqual(bool(solver.tendon_guide_active.numpy()[2]), prior)
            poses[bodies[1], :3] = (-0.3, 0.0, 0.0)
            # A truly unconverged nonplanar bypass must report the skipped update.
            radii = model.tendon_guide_radius.numpy()
            radii[3] = 0.3
            model.tendon_guide_radius.assign(radii)
            poses[bodies[2], 2] = 0.125
            poses[bodies[2], 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5))
            model.body_q.assign(poses)
            capture = StdOutCapture()
            wp.synchronize_device(device)
            capture.begin()
            try:
                for prior in (False, True):
                    active[2] = prior
                    solver.tendon_guide_active.assign(active)
                    solver._update_tendon_guide_active(model, model.body_q)
                    test.assertEqual(bool(solver.tendon_guide_active.numpy()[2]), prior)
                wp.synchronize_device(device)
            finally:
                message = capture.end()
            if sys.platform != "win32":
                test.assertIn("dynamic ROLLER guide 2 bypass tangent did not converge", message)

            poses[bodies[2], 2] = 0.5
            poses[bodies[2], 3:] = np.asarray(wp.quat_identity())
            model.body_q.assign(poses)
            solver._update_tendon_guide_active(model, model.body_q)
            test.assertTrue(solver.tendon_guide_active.numpy()[2])


def test_missing_circle_tangent_preserves_history_and_reports(test, device):
    """Hold valid local attachments and diagnose an impossible accepted span."""
    with wp.ScopedDevice(device):
        centers = np.array([[0.0, 0.0, -0.125], [0.0, 0.0, 0.125]], dtype=np.float32)
        # Opposite winding requires an internal tangent; distance 0.25 < r_l + r_r.
        history = centers + np.array([[-0.3, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=np.float32)
        seeds = wp.array(history, dtype=wp.vec3)
        points = wp.empty(2, dtype=wp.vec3)
        wp.launch(
            _measure_circle_pair_attachments,
            dim=1,
            inputs=[*map(wp.vec3, centers), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 1.0, 0.0), 0.3, 0.3, 1, -1, seeds],
            outputs=[points],
        )
        np.testing.assert_array_equal(points.numpy(), history)

        model, _bodies = _build_circle_neighbor_route(device)
        solver = newton.solvers.SolverXPBD(model, iterations=1)
        # Directly exercise the shared accepted-pose diagnostic, not a supported model edit.
        orientations = model.tendon_guide_orientation.numpy()
        orientations[3] = -1
        model.tendon_guide_orientation.assign(orientations)
        capture = StdOutCapture()
        wp.synchronize_device(device)
        capture.begin()
        try:
            solver._update_tendon_cone_rows(model, model.body_q, report_unsupported_wrap=True)
            wp.synchronize_device(device)
        finally:
            message = capture.end()
        # Native printf capture is unreliable on Windows; geometry checks above
        # still run there, and Linux checks the diagnostic on CPU and CUDA.
        if sys.platform != "win32":
            test.assertIn("ROLLER guides 1 and 3 have no nonzero common tangent", message)

        # Zero-radius ROLLER guides use point routing, not a circle-pair tangent.
        for radius_l, radius_r in ((0.0, 0.3), (0.3, 0.0), (0.0, 0.0)):
            radii = model.tendon_guide_radius.numpy()
            radii[1], radii[3] = radius_l, radius_r
            model.tendon_guide_radius.assign(radii)
            capture.begin()
            try:
                solver._update_tendon_cone_rows(model, model.body_q, report_unsupported_wrap=True)
                wp.synchronize_device(device)
            finally:
                message = capture.end()
            if sys.platform != "win32":
                test.assertNotIn("no nonzero common tangent", message)


def test_dynamic_route_recovers_from_zero_initial_bypass(test, device):
    """Allow route changes after initially coincident bypass endpoints separate."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        left = builder.add_body(mass=0.0)
        right = builder.add_body(mass=0.0)
        circle = builder.add_body(xform=wp.transform(p=wp.vec3(0.3, 0.0, 0.0)), mass=0.0)
        builder.add_tendon(
            [
                newton.TendonGuide(body=left),
                newton.TendonGuide(
                    body=circle,
                    guide_type=TendonGuideType.ROLLER,
                    radius=0.1,
                    axis=(0.0, 1.0, 0.0),
                    dynamic=True,
                    mu=0.3,
                ),
                newton.TendonGuide(body=right),
            ],
            compliance=0.01,
        )
        builder.color()
        model = builder.finalize(device=device)
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            with test.subTest(solver=solver_type.__name__):
                solver = solver_type(model, iterations=1)
                test.assertFalse(solver.tendon_guide_active.numpy()[1])
                test.assertLessEqual(float(solver.tendon_total_cable.numpy()[0]), 1.0e-6)
                test.assertEqual(float(solver.tendon_guide_route_rest_length.numpy()[1]), 0.0)
                state, output = model.state(), model.state()
                poses = state.body_q.numpy()
                poses[left, 2], poses[right, 2] = -0.5, 0.5
                for x, expected in ((0.25, False), (0.05, True), (0.25, False)):
                    poses[circle, 0] = x
                    state.body_q.assign(poses)
                    solver.step(state, output, model.control(), None, 1.0 / 600.0)
                    test.assertEqual(bool(output.tendon_guide_active.numpy()[1]), expected)
                    np.testing.assert_array_equal(solver.tendon_segment_active.numpy(), [1, int(expected)])
                    test.assertTrue(np.isfinite(solver.tendon_segment_material_tension.numpy()).all())
                    state, output = output, state


def test_dynamic_route_uses_oriented_signed_distance(test, device):
    """A dynamic roller should remain active after crossing its bypass span."""
    with wp.ScopedDevice(device):
        for orientation in (-1, 1):
            model, candidate, candidate_guide = build_oriented_dynamic_route(orientation, device)
            solver = newton.solvers.SolverXPBD(model, iterations=1)
            body_q = model.body_q.numpy()

            active_history = []
            for x in (
                0.25 * orientation,
                0.05 * orientation,
                -0.25 * orientation,
                0.05 * orientation,
                0.25 * orientation,
            ):
                body_q[candidate, :3] = (x, 0.0, 0.0)
                model.body_q.assign(body_q)
                solver._update_tendon_guide_active(model, model.body_q)
                active_history.append(bool(solver.tendon_guide_active.numpy()[candidate_guide]))

            test.assertEqual(
                active_history,
                [
                    False,
                    True,
                    True,
                    True,
                    False,
                ],
                f"orientation={orientation}",
            )


def test_dynamic_route_activation_tolerance_preserves_boundary_state(test, device):
    """Dynamic routing should not chatter inside the activation tolerance."""
    with wp.ScopedDevice(device):
        radius = 0.1
        activation_tol = 1.0e-3
        activation_gap = activation_tol * radius
        for orientation in (-1, 1):
            # Initialization has no inactive history: contact within the full
            # radius must start engaged, even inside the hysteresis band.
            for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
                initial_model, initial_candidate = _build_grazing_route(device, orientation)
                initial_pose = initial_model.body_q.numpy()
                initial_pose[initial_candidate, 0] = (radius - 0.5 * activation_gap) * orientation
                initial_model.body_q.assign(initial_pose)
                initial_solver = solver_type(initial_model, iterations=1, tendon_activation_tol=activation_tol)
                test.assertTrue(initial_solver.tendon_guide_active.numpy()[1])

            model, candidate, candidate_guide = build_oriented_dynamic_route(orientation, device)
            solver = newton.solvers.SolverXPBD(
                model,
                iterations=1,
                tendon_activation_tol=activation_tol,
            )
            body_q = model.body_q.numpy()

            transitions = (
                (radius - 0.5 * activation_gap, False),
                (radius - 1.5 * activation_gap, True),
                (radius - 0.5 * activation_gap, True),
                (radius + 0.5 * activation_gap, False),
            )
            for distance, expected_active in transitions:
                body_q[candidate, :3] = (distance * orientation, 0.0, 0.0)
                model.body_q.assign(body_q)
                solver._update_tendon_guide_active(model, model.body_q)
                actual_active = bool(solver.tendon_guide_active.numpy()[candidate_guide])
                test.assertEqual(actual_active, expected_active)


def test_dynamic_route_requires_projection_on_bypass_span(test, device):
    """A roller beyond either neighboring site should remain inactive."""
    with wp.ScopedDevice(device):
        for orientation in (-1, 1):
            model, candidate, candidate_guide = build_oriented_dynamic_route(orientation, device)
            solver = newton.solvers.SolverXPBD(model, iterations=1)
            body_q = model.body_q.numpy()
            for z in (-0.75, 0.75):
                body_q[candidate, :3] = (-0.25 * orientation, 0.0, z)
                model.body_q.assign(body_q)
                solver._update_tendon_guide_active(model, model.body_q)

                test.assertFalse(
                    solver.tendon_guide_active.numpy()[candidate_guide],
                    f"orientation={orientation}, z={z}",
                )


def test_fixed_route_state_is_preserved(test, device):
    """A fixed guide should ignore runtime writes to the solver-owned route state."""
    with wp.ScopedDevice(device):
        model, _, _, candidate_guide = build_loaded_dynamic_route(True, device)
        solver = newton.solvers.SolverXPBD(model, iterations=8, joint_linear_relaxation=1.0)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        fixed_guide = candidate_guide - 1

        test.assertEqual(int(model.tendon_guide_flags.numpy()[fixed_guide]) & int(TendonGuideFlags.DYNAMIC), 0)
        test.assertTrue(solver.tendon_guide_active.numpy()[fixed_guide])
        guide_active = solver.tendon_guide_active.numpy()
        guide_active[fixed_guide] = False
        solver.tendon_guide_active.assign(guide_active)
        solver.step(state_0, state_1, control, None, 1.0 / 120.0)
        test.assertTrue(solver.tendon_guide_active.numpy()[fixed_guide])


def test_dynamic_route_cuda_graph_capture(test, device):
    """Solver-owned active-set updates should remain CUDA graph-capturable."""
    device = wp.get_device(device)
    if not wp.is_mempool_enabled(device):
        test.skipTest("CUDA graph capture requires the Warp memory pool")

    with wp.ScopedDevice(device):
        # Compile the solver kernels outside capture using a disposable solver state.
        warm_model, warm_candidate, _ = build_force_driven_dynamic_route(device)
        warm_solver = newton.solvers.SolverXPBD(warm_model, iterations=8, joint_linear_relaxation=1.0)
        warm_0, warm_1 = warm_model.state(), warm_model.state()
        newton.eval_fk(warm_model, warm_model.joint_q, warm_model.joint_qd, warm_0)
        warm_force = np.zeros((warm_model.body_count, 6), dtype=np.float32)
        warm_force[warm_candidate] = (-2.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        warm_0.body_f.assign(warm_force)
        warm_solver.step(warm_0, warm_1, warm_model.control(), None, 1.0 / 120.0)

        model, candidate, candidate_guide = build_force_driven_dynamic_route(device)
        solver = newton.solvers.SolverXPBD(model, iterations=8, joint_linear_relaxation=1.0)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_1)
        body_f = np.zeros((model.body_count, 6), dtype=np.float32)
        body_f[candidate] = (-2.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        state_0.body_f.assign(body_f)
        state_1.body_f.assign(body_f)

        with wp.ScopedCapture(device=device) as capture:
            solver.step(state_0, state_1, control, None, 1.0 / 120.0)
            solver.step(state_1, state_0, control, None, 1.0 / 120.0)

        for _ in range(30):
            wp.capture_launch(capture.graph)

        test.assertNotEqual(
            int(solver.tendon_guide_active.numpy()[candidate_guide]),
            0,
            "Captured solver steps should activate a force-driven routing candidate",
        )


def test_mujoco_switch_optional_middle_capstan_activates(test, device):
    """Replay the animated endpoint and switch a middle rolling guide in and out."""
    with wp.ScopedDevice(device):
        example = _run_mujoco_switch_example()
        example.test_final()

        active_history = np.array(example._active_history, dtype=np.int32)
        guide_type = example.model.tendon_guide_type.numpy()
        authored_flags = example.model.tendon_guide_flags.numpy()
        test.assertEqual(guide_type[example.lower_guide], int(newton.TendonGuideType.ROLLER))
        test.assertEqual(guide_type[example.middle_guide], int(newton.TendonGuideType.ROLLER))
        test.assertEqual(int(authored_flags[example.lower_guide]) & int(TendonGuideFlags.DYNAMIC), 0)
        test.assertNotEqual(int(authored_flags[example.middle_guide]) & int(TendonGuideFlags.DYNAMIC), 0)
        test.assertEqual(active_history[0], 0, f"Switch route should start on lower-guide-only path: {active_history}")
        test.assertEqual(active_history[-1], 0, f"Switch route should end on lower-guide-only path: {active_history}")
        test.assertEqual(int(np.max(active_history)), 1, f"Middle capstan should activate: {active_history}")
        test.assertGreaterEqual(example._transition_count, 2)
        test.assertEqual(example._activation_mismatch_count, 0)

        if wp.get_device(device).is_cuda and not wp.config.verify_cuda:
            with wp.ScopedTimer("switch frame", cuda_filter=wp.TIMING_GRAPH, print=False) as timer:
                example.step()
            test.assertEqual(len(timer.timing_results), 1, "The example should replay one simulation graph per frame")


def test_mujoco_switch_preserves_active_route_segments(test, device):
    """Active-set routing should disable and restore the middle candidate segment."""
    with wp.ScopedDevice(device):
        example = _run_mujoco_switch_example()

        test.assertTrue(example._saw_middle_segment_disabled, "Inactive middle guide should be skipped")
        test.assertTrue(example._saw_middle_segment_enabled, "Active middle guide should restore its second segment")
        test.assertLess(
            example._max_inactive_middle_penetration,
            example.middle_radius * example.solver.tendon_activation_tol + 1.0e-5,
        )
        test.assertGreater(example._min_active_tangent_radius, example.middle_radius * 0.80)
        test.assertLess(example._max_active_tangent_radius, example.middle_radius * 1.20)


def test_pinhole_slip_atwood(test, device):
    """A pinhole is a frictionless slip waypoint: heavy descends, light rises."""
    with wp.ScopedDevice(device):
        model, left_idx, right_idx = build_pinhole_atwood(compliance=4.0e-7)
        state = run_model(model, num_frames=80)
        body_q = state.body_q.numpy()
        test.assertTrue(np.isfinite(body_q).all(), "Non-finite pinhole Atwood state")

        left_z = float(body_q[left_idx][2])
        right_z = float(body_q[right_idx][2])
        test.assertGreater(left_z, 2.05, f"Light side should rise through pinhole slip: z={left_z:.4f}")
        test.assertLess(right_z, 1.95, f"Heavy side should descend through pinhole slip: z={right_z:.4f}")


def _pinhole_friction_metrics(mu, num_frames=80):
    model, left_idx, right_idx = build_pinhole_atwood(mass_left=1.0, mass_right=3.0, mu=mu, compliance=4.0e-7)
    state = run_model(model, num_frames=num_frames)
    body_q = state.body_q.numpy()
    left_travel = float(body_q[left_idx][2]) - 2.0
    right_travel = 2.0 - float(body_q[right_idx][2])
    return body_q, left_travel, right_travel


def test_frictional_pinhole_mu_controls_slip_and_locking(test, device):
    """Pinhole friction should interpolate between free slip and locked cable transfer."""
    with wp.ScopedDevice(device):
        low = _pinhole_friction_metrics(mu=0.0)
        mid = _pinhole_friction_metrics(mu=0.1)
        high = _pinhole_friction_metrics(mu=10.0)

        for label, metrics in [("low", low), ("mid", mid), ("high", high)]:
            body_q, _left_travel, right_travel = metrics
            test.assertTrue(np.isfinite(body_q).all(), f"Non-finite pinhole state for {label} mu")
            test.assertGreater(right_travel, 0.03, f"Heavy side should descend for {label} mu: {right_travel:.5f}")

        _, left_low, right_low = low
        _, left_mid, right_mid = mid
        _, _left_high, right_high = high

        test.assertGreater(right_low, 0.25, f"Zero-mu pinhole should freely slip: dz={right_low:.5f}")
        test.assertGreater(left_low, 0.20, f"Zero-mu light side should rise through pinhole: dz={left_low:.5f}")
        test.assertGreater(
            left_mid, 0.08, f"Mid-mu light side should still rise through partial slip: dz={left_mid:.5f}"
        )
        test.assertGreater(
            right_low, right_mid + 0.10, f"Mid mu should slip less than zero mu: {right_low:.5f} vs {right_mid:.5f}"
        )
        test.assertGreater(
            right_mid, right_high + 0.05, f"High mu should lock more than mid mu: {right_mid:.5f} vs {right_high:.5f}"
        )
        test.assertLess(right_high, 0.10, f"High-mu pinhole should lock cable transfer: dz={right_high:.5f}")


def test_slack_pinhole_does_not_redistribute(test, device):
    """Pinholes should transfer only taut excess, not proportionally repartition slack."""
    with wp.ScopedDevice(device):
        model = build_slack_pinhole_route()
        solver = newton.solvers.SolverXPBD(model, iterations=4, joint_linear_relaxation=0.8)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model, include_static_kinematic_pairs=True)
        contacts = collision_pipeline.contacts()

        initial = solver.tendon_segment_material_length.numpy().copy()
        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
        final = solver.tendon_segment_material_length.numpy()

        np.testing.assert_allclose(
            final,
            initial,
            rtol=0.0,
            atol=1.0e-6,
            err_msg=f"Slack pinhole rest lengths should not be repartitioned: {initial} -> {final}",
        )


def test_dynamic_pulley_uses_angular_jacobian(test, device):
    """High friction recovers the no-slip angular Jacobian baseline."""
    with wp.ScopedDevice(device):
        model, left_idx, right_idx, pulley_idx = build_dynamic_pulley_atwood(mu=10.0, compliance=3.0e-8)
        state = run_model(model, num_frames=80)
        body_q = state.body_q.numpy()
        test.assertTrue(np.isfinite(body_q).all(), "Non-finite dynamic pulley Atwood state")

        left_z = float(body_q[left_idx][2])
        right_z = float(body_q[right_idx][2])
        q = body_q[pulley_idx]
        theta = abs(2.0 * np.arctan2(float(q[4]), float(q[6])))

        test.assertGreater(left_z, 2.05, f"Light side should rise: z={left_z:.4f}")
        test.assertLess(right_z, 1.95, f"Heavy side should descend: z={right_z:.4f}")
        test.assertGreater(theta, 0.05, f"Pulley should rotate from the full angular Jacobian: theta={theta:.4f}")


def test_high_inertia_pulley_follows_atwood_law(test, device):
    """Check that a heavy no-slip pulley follows the Atwood law instead of locking the cable.

    A no-slip Atwood machine with pulley inertia ``I = M R^2 / 2`` accelerates the cable at
    ``a = (m_r - m_l) g / (m_l + m_r + M / 2)``, so the rim travels ``a t^2 / 2`` from rest.
    """
    with wp.ScopedDevice(device):
        radius = 0.15
        mass_left = 1.0
        mass_right = 3.0
        pulley_mass = 5000.0
        num_frames = 80
        fps = 60
        model, left_idx, right_idx, pulley_idx = build_dynamic_pulley_atwood(
            mu=10.0,
            mass_left=mass_left,
            mass_right=mass_right,
            pulley_mass=pulley_mass,
            pulley_radius=radius,
            compliance=3.0e-8,
        )
        g = float(np.linalg.norm(model.gravity.numpy()[0]))
        body_mass = model.body_mass.numpy()
        # The box shapes add their own mass, so read the finalized hanging masses from the model.
        m_left = float(body_mass[left_idx])
        m_right = float(body_mass[right_idx])
        state = run_model(model, num_frames=num_frames, fps=fps)
        body_q = state.body_q.numpy()
        test.assertTrue(np.isfinite(body_q).all(), "Non-finite high-inertia pulley state")

        q = body_q[pulley_idx]
        theta = abs(2.0 * np.arctan2(float(q[4]), float(q[6])))
        rim_travel = theta * radius

        duration = num_frames / fps
        accel = (m_right - m_left) * g / (m_left + m_right + 0.5 * pulley_mass)
        expected_travel = 0.5 * accel * duration * duration
        test.assertAlmostEqual(
            rim_travel,
            expected_travel,
            delta=0.1 * expected_travel,
            msg=f"High-inertia no-slip pulley should follow the Atwood law: R*theta={rim_travel:.6f}, "
            f"expected={expected_travel:.6f}",
        )


def test_dynamic_capstan_mu_controls_pulley_rotation(test, device):
    """Dynamic capstan: zero mu slips, mid mu grips partially, high mu approaches no-slip."""
    with wp.ScopedDevice(device):
        low = _dynamic_capstan_metrics(device, mu=0.0)
        # Stay below the sticking threshold: near-threshold angular
        # transients need not be ordered by mu at a single observation time.
        mid = _dynamic_capstan_metrics(device, mu=0.005)
        high = _dynamic_capstan_metrics(device, mu=10.0)

        for label, metrics in [("low", low), ("mid", mid), ("high", high)]:
            body_q, left_travel, right_travel, *_ = metrics
            test.assertTrue(np.isfinite(body_q).all(), f"Non-finite dynamic capstan state for {label} mu")
            test.assertGreater(right_travel, 0.03, f"Heavy side should descend for {label} mu: {right_travel:.5f}")
            test.assertGreater(left_travel, -0.04, f"Light side should not sink for {label} mu: {left_travel:.5f}")

        _, _, _, _, theta_low, _, slip_low = low
        _, _, _, _, theta_mid, rim_mid, slip_mid = mid
        _, _, _, cable_high, theta_high, rim_high, slip_high = high

        test.assertLess(abs(theta_low), 0.035, f"Zero-mu dynamic pulley should not rotate: theta={theta_low:.5f}")
        test.assertGreater(
            theta_mid, theta_low + 0.02, f"Mid-mu pulley should rotate in cable direction: {theta_mid:.5f}"
        )
        test.assertGreater(
            theta_high, theta_mid + 0.03, f"High-mu pulley should rotate more than mid mu: {theta_high:.5f}"
        )
        test.assertLess(
            abs(cable_high - rim_high),
            0.06,
            f"High-mu dynamic capstan should approach no-slip: cable={cable_high:.5f}, rim={rim_high:.5f}",
        )
        test.assertGreater(
            slip_mid, slip_high, f"Dynamic slip should decrease from mid to high mu: {slip_mid:.5f} <= {slip_high:.5f}"
        )
        test.assertGreater(
            slip_low, slip_high, f"High friction should slip less than zero friction: {slip_low:.5f} <= {slip_high:.5f}"
        )
        test.assertGreater(rim_mid, 0.0, f"Mid-mu rim travel should be positive: {rim_mid:.5f}")


def test_kinematic_capstan_mu_controls_slip_and_locking(test, device):
    """Kinematic capstan: low friction lets the cable slip, high friction locks it.

    Measured by peak travel over the run. The compliant cable makes the atwood oscillate, so a
    single-frame travel (or tension ratio) is phase-dependent and unreliable; peak travel is a
    robust slip-vs-lock signal. The finer "more friction slips slightly less" gradient is not
    cleanly observable here (the oscillation amplitudes of the slipping cases overlap) -- the
    capstan tension cone itself is verified precisely by the quasi-static tests
    (test_finite_friction_zero_span_respects_global_capstan_cone, stiff_pinhole_capstan).
    """
    with wp.ScopedDevice(device):
        low = _kinematic_capstan_metrics(device, mu=0.0)
        mid = _kinematic_capstan_metrics(device, mu=0.08)
        high = _kinematic_capstan_metrics(device, mu=10.0)

        for label, metrics in [("low", low), ("mid", mid), ("high", high)]:
            body_q, _, theta = metrics
            test.assertTrue(np.isfinite(body_q).all(), f"Non-finite kinematic capstan state for {label} mu")
            test.assertLess(abs(theta), 1.0e-5, f"Kinematic pulley should not rotate for {label} mu: {theta:.6f}")

        peak_low, peak_mid, peak_high = low[1], mid[1], high[1]

        # mass ratio 3 exceeds the friction cone for low/mid mu (exp(mu*pi) < 3), so the cable slips;
        # for mu=10 the cone vastly exceeds it, so the cable locks.
        test.assertGreater(peak_low, 0.5, f"Zero-mu kinematic capstan should slip freely: peak={peak_low:.4f}")
        test.assertGreater(peak_mid, 0.5, f"Mid-mu cone still below mass ratio, should slip: peak={peak_mid:.4f}")
        test.assertLess(peak_high, 0.1, f"High-mu kinematic capstan should lock the cable: peak={peak_high:.4f}")


def test_kinematic_capstan_hysteresis_matches_capstan_band(test, device):
    """Loading and unloading should hit opposite sides of the capstan friction cone."""
    with wp.ScopedDevice(device):
        history = _capstan_hysteresis_history(mu=0.2)

        loading = history[:31]
        unloading = history[31:]
        peak = loading[-1]
        peak_fix = peak["t_fix"]
        peak_app = peak["t_app"]
        peak_alpha = peak["alpha"]

        test.assertGreater(peak_app, 150.0, f"Benchmark should generate a meaningful applied tension: {peak_app}")
        test.assertAlmostEqual(
            peak_app / peak_fix,
            peak_alpha,
            delta=0.01,
            msg=f"Loading branch should slip at T_app/T_fix=alpha: peak={peak}, ratio={peak_app / peak_fix}",
        )

        # All samples should remain inside the static capstan cone. Once a side
        # tries to exceed the cone, rest length transfers and the active branch
        # lands on the corresponding capstan boundary.
        for sample in history:
            t_fix = sample["t_fix"]
            t_app = sample["t_app"]
            alpha = sample["alpha"]
            if max(t_fix, t_app) < 5.0:
                continue
            test.assertLessEqual(
                t_app,
                alpha * t_fix + 1.0,
                f"Applied side escaped capstan cone: sample={sample}",
            )
            test.assertLessEqual(
                t_fix,
                alpha * t_app + 1.0,
                f"Fixed side escaped capstan cone: sample={sample}",
            )

        loading_ratios = [sample["t_app"] / sample["t_fix"] for sample in loading if sample["t_fix"] > 10.0]
        loading_alphas = [sample["alpha"] for sample in loading if sample["t_fix"] > 10.0]
        max_loading_error = max(abs(ratio - alpha) for ratio, alpha in zip(loading_ratios, loading_alphas, strict=True))
        test.assertLess(max_loading_error, 0.01, f"Loading branch did not track alpha: err={max_loading_error}")

        stick_samples = [sample for sample in unloading if sample["t_app"] > 0.8 * peak_fix]
        test.assertGreaterEqual(len(stick_samples), 5, f"Expected several unloading stick samples: {stick_samples}")
        fixed_variation = max(abs(sample["t_fix"] - peak_fix) for sample in stick_samples)
        test.assertLess(
            fixed_variation,
            1.0,
            f"Fixed-side tension should stay on the static plateau during early unloading: {stick_samples}",
        )

        reverse_threshold = peak_fix / peak_alpha
        reverse_slip = [sample for sample in unloading if 20.0 < sample["t_app"] < 0.9 * reverse_threshold]
        test.assertTrue(
            reverse_slip, f"Expected reverse-slip samples after unloading crosses the lower band: {unloading}"
        )
        reverse_errors = [abs(sample["t_fix"] / sample["t_app"] - sample["alpha"]) for sample in reverse_slip]
        test.assertLess(max(reverse_errors), 0.02, f"Unloading branch did not track alpha: err={reverse_errors}")

        target_app = 0.5 * peak_app
        loading_mid = min(loading, key=lambda sample: abs(sample["t_app"] - target_app))
        unloading_mid = min(unloading, key=lambda sample: abs(sample["t_app"] - target_app))
        test.assertLess(
            abs(loading_mid["t_app"] - unloading_mid["t_app"]),
            5.0,
            f"Could not compare similar applied tensions: loading={loading_mid}, unloading={unloading_mid}",
        )
        test.assertGreater(
            unloading_mid["t_fix"],
            loading_mid["t_fix"] + 40.0,
            f"Expected hysteresis: fixed tension should be higher on unloading at similar applied tension: "
            f"loading={loading_mid}, unloading={unloading_mid}",
        )


def test_pinhole_capstan_force_mode_uses_physical_compliance(test, device):
    """A force-driven pinhole capstan should report stretch tension in newtons."""
    with wp.ScopedDevice(device):
        num_pinholes = 5
        mu = 0.2
        model, right_idx, mass, initial_z = build_pinhole_capstan_force_mode(num_pinholes=num_pinholes, mu=mu)
        solver = newton.solvers.SolverXPBD(model, iterations=40, joint_linear_relaxation=1.0)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        dt = 1.0 / 60.0

        for _ in range(120):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0

        body_q = state_0.body_q.numpy()
        test.assertTrue(np.isfinite(body_q).all(), "Non-finite pinhole capstan force-mode state")

        drop = initial_z - float(body_q[right_idx][2])
        tensions, _att_l, _att_r = _capstan_span_tensions(solver)
        t_fix = float(tensions[0])
        t_app = float(tensions[-1])
        t_lambda = float(-solver.tendon_segment_lambda.numpy()[-1] / dt)
        applied_load = mass * 9.81
        capstan_ratio = np.exp(mu * np.pi)

        test.assertGreater(drop, 0.2, f"Force-driven cable should stretch by a physical amount: dz={drop:.6f}")
        test.assertAlmostEqual(
            t_app,
            t_lambda,
            delta=0.05 * applied_load,
            msg=f"Stretch/compliance tension should match XPBD multiplier readback: {t_app:.3f} vs {t_lambda:.3f}",
        )
        test.assertAlmostEqual(
            t_app,
            applied_load,
            delta=0.15 * applied_load,
            msg=f"Applied-side tension should balance the hanging load: T={t_app:.3f}, load={applied_load:.3f}",
        )
        test.assertLessEqual(t_app, capstan_ratio * t_fix + 5.0, f"Applied side escaped capstan cone: {t_app}, {t_fix}")
        test.assertLessEqual(t_fix, capstan_ratio * t_app + 5.0, f"Fixed side escaped capstan cone: {t_app}, {t_fix}")


def test_simple_cable_gravity_balances_mass_load(test, device):
    """A single cable segment should report the physical stretch tension under gravity."""
    with wp.ScopedDevice(device):
        model, body_idx, mass, compliance, initial_z = build_simple_cable_gravity()
        solver = newton.solvers.SolverXPBD(model, iterations=16, joint_linear_relaxation=1.0)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        dt = 1.0 / 60.0

        for _ in range(300):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0

        body_q = state_0.body_q.numpy()
        test.assertTrue(np.isfinite(body_q).all(), "Non-finite simple cable gravity state")

        tensions, _att_l, _att_r = _capstan_span_tensions(solver)
        tension = float(tensions[0])
        lambda_tension = float(-solver.tendon_segment_lambda.numpy()[0] / dt)
        load = mass * 9.81
        expected_z = initial_z - load * compliance * abs(initial_z)
        z = float(body_q[body_idx][2])

        test.assertAlmostEqual(
            tension,
            load,
            delta=0.05 * load,
            msg=f"Single-segment stretch tension should balance mg: T={tension:.3f}, mg={load:.3f}",
        )
        test.assertAlmostEqual(
            lambda_tension,
            tension,
            delta=0.05 * load,
            msg=f"XPBD lambda tension should match stretch/compliance readback: {lambda_tension:.3f} vs {tension:.3f}",
        )
        test.assertAlmostEqual(
            z,
            expected_z,
            delta=5.0e-3,
            msg=f"Mass should settle near compliance extension: z={z:.6f}, expected={expected_z:.6f}",
        )


def test_simple_cable_gravity_tension_independent_of_relaxation(test, device):
    """Under-relaxed accumulated XPBD rows should converge to the same physical tension."""
    with wp.ScopedDevice(device):
        dt = 1.0 / 60.0
        results = []
        for relaxation in (1.0, 0.8, 0.5, 0.25):
            model, body_idx, mass, _compliance, _initial_z = build_simple_cable_gravity()
            solver = newton.solvers.SolverXPBD(model, iterations=24, joint_linear_relaxation=relaxation)
            state_0 = model.state()
            state_1 = model.state()
            control = model.control()
            collision_pipeline = newton.CollisionPipeline(model)
            contacts = collision_pipeline.contacts()

            for _ in range(420):
                state_0.clear_forces()
                solver.step(state_0, state_1, control, contacts, dt)
                state_0, state_1 = state_1, state_0

            body_q = state_0.body_q.numpy()
            body_qd = state_0.body_qd.numpy()
            test.assertTrue(np.isfinite(body_q).all(), "Non-finite simple cable gravity state")

            tensions, _att_l, _att_r = _capstan_span_tensions(solver)
            tension = float(tensions[0])
            lambda_tension = float(-solver.tendon_segment_lambda.numpy()[0] / dt)
            load = mass * 9.81
            velocity_z = float(body_qd[body_idx][2])
            results.append((relaxation, tension, lambda_tension, load, velocity_z))

            test.assertAlmostEqual(
                tension,
                load,
                delta=0.04 * load,
                msg=(
                    f"Stretch tension should not be scaled by relaxation={relaxation}: T={tension:.3f}, mg={load:.3f}"
                ),
            )
            test.assertAlmostEqual(
                lambda_tension,
                tension,
                delta=0.02 * load,
                msg=(
                    f"XPBD lambda tension should match stretch readback for relaxation={relaxation}: "
                    f"lambda={lambda_tension:.3f}, stretch={tension:.3f}"
                ),
            )
            test.assertLess(
                abs(velocity_z),
                0.02,
                msg=f"Simple cable mass should be near rest before reading tension: vz={velocity_z:.6f}",
            )

        reference = results[0][1]
        for relaxation, tension, _lambda_tension, load, _velocity_z in results[1:]:
            test.assertAlmostEqual(
                tension,
                reference,
                delta=0.03 * load,
                msg=(
                    f"Relaxation should affect convergence speed, not converged tension: "
                    f"relaxation={relaxation}, T={tension:.3f}, reference={reference:.3f}"
                ),
            )


def test_damping_after_slack_takeup(test, device):
    """Check the one-step impulse and diagnostic against a 1 kg mass on one segment."""
    dt = 1.0 / 120.0
    stiffness = 1000.0
    damping = 100.0
    rest = 1.0
    with wp.ScopedDevice(device):
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            for start, speed in ((0.25, 30.0), (0.9, 30.0), (1.1, 30.0), (1.1, 0.0), (1.02, -20.0)):
                with test.subTest(solver=solver_type.__name__, start=start, speed=speed):
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    body = builder.add_body(
                        xform=wp.transform(p=wp.vec3(start, 0.0, 0.0)), mass=1.0, inertia=wp.mat33(np.eye(3))
                    )
                    builder.add_tendon(
                        [
                            newton.TendonGuide(body=-1, guide_type=newton.TendonGuideType.ANCHOR),
                            newton.TendonGuide(
                                body=body,
                                guide_type=newton.TendonGuideType.ANCHOR,
                                material_length=rest,
                            ),
                        ],
                        compliance=1.0 / (stiffness * rest),
                        damping=damping * rest,
                    )
                    builder.color()
                    model = builder.finalize()
                    solver = solver_type(model, iterations=20)
                    state, result = model.state(), model.state()
                    state.body_qd.assign([wp.spatial_vector(speed, 0.0, 0.0, 0.0, 0.0, 0.0)])
                    solver.step(state, result, model.control(), None, dt)

                    # Free motion until taut. On the taut branch, solve momentum balance
                    # with damping proportional to the change in positive elongation.
                    velocity = speed
                    if start + dt * speed > rest:
                        velocity = (speed - dt * stiffness * (start - rest) + damping * max(rest - start, 0.0)) / (
                            1.0 + dt * damping + dt * dt * stiffness
                        )
                        velocity = min(speed, velocity)
                    extension = start + dt * velocity - rest
                    damping_force = damping * (extension - max(start - rest, 0.0)) / dt if extension > 0.0 else 0.0
                    test.assertAlmostEqual(float(result.body_qd.numpy()[body, 0]), velocity, delta=1.0e-3)
                    test.assertAlmostEqual(
                        float(solver.tendon_segment_damping_tension.numpy()[0]), damping_force, delta=0.05
                    )
                    test.assertAlmostEqual(
                        float(solver.tendon_segment_material_tension.numpy()[0]),
                        stiffness * max(extension, 0.0),
                        delta=0.01,
                    )


def test_pretension_during_pinhole_translation(test, device):
    """Keep pretension when material slides through a frictionless pinhole at constant route length."""
    with wp.ScopedDevice(device):
        for solver_cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            for preload, speed, damping in ((1.0, 1.0, 1.0), (5.0, 3.0, 1.0), (1.0, -3.0, 1.0), (10.0, 0.5, 20.0)):
                with test.subTest(solver=solver_cls.__name__, preload=preload, speed=speed, damping=damping):
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    left, right = [
                        builder.add_body(
                            xform=wp.transform(p=wp.vec3(x, 0.0, 0.0)),
                            mass=1.0e4 * damping,
                            inertia=wp.mat33(np.eye(3)),
                        )
                        for x in (-1.0, 1.0)
                    ]
                    material = {"material_length": 1.0 - 0.01 * preload}
                    builder.add_tendon(
                        [
                            newton.TendonGuide(body=left, guide_type=TendonGuideType.ANCHOR),
                            newton.TendonGuide(body=-1, guide_type=TendonGuideType.PINHOLE, **material),
                            newton.TendonGuide(body=right, guide_type=TendonGuideType.ANCHOR, **material),
                        ],
                        compliance=0.01 / material["material_length"],
                        damping=damping * material["material_length"],
                    )
                    builder.color()
                    model = builder.finalize()
                    solver = solver_cls(model, iterations=10)
                    state, result, control = model.state(), model.state(), model.control()
                    state.body_qd.assign([wp.spatial_vector(speed, 0.0, 0.0, 0.0, 0.0, 0.0)] * 2)
                    for _ in range(3):
                        solver.step(state, result, control, None, 1.0 / 60.0)
                        material_force = solver.tendon_segment_material_tension.numpy()
                        damping_force = solver.tendon_segment_damping_tension.numpy()
                        np.testing.assert_allclose(material_force + damping_force, preload, atol=5.0e-4)
                        state, result = result, state


def test_routed_damping_during_pull_and_slide(test, device, *, direct=False):
    """Distinguish elastic elongation from cable translating through frictionless guides."""
    dt, compliance, damping, preload = 1.0 / 60.0, 0.01, 1.0, 5.0

    def add_end(builder, point):
        return builder.add_body(xform=wp.transform(p=wp.vec3(*point)), mass=1.0e5, inertia=wp.mat33(np.eye(3)))

    with wp.ScopedDevice(device):
        for n in (2, 4):
            points = [(-1, 0, 0), (0, 0, 0), (0, -1, 0), (1, -1, 0), (1, -2, 0)][: n + 1]
            for slide in (False, True):
                for solver_cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
                    with test.subTest(segments=n, sliding=slide, solver=solver_cls.__name__):
                        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                        left = add_end(builder, points[0]) if slide else -1
                        right = add_end(builder, points[-1])
                        guides = [newton.TendonGuide(body=left, offset=(0, 0, 0) if slide else points[0])]
                        material = {
                            "material_length": 1.0 - compliance * preload,
                        }
                        guides.extend(
                            newton.TendonGuide(body=-1, offset=p, guide_type=TendonGuideType.PINHOLE, **material)
                            for p in points[1:-1]
                        )
                        guides.append(newton.TendonGuide(body=right, **material))
                        builder.add_tendon(
                            guides,
                            compliance=compliance / material["material_length"],
                            damping=damping * material["material_length"],
                        )
                        builder.color()
                        model = builder.finalize()
                        solver = solver_cls(
                            model, iterations=10, tendon_settle_tol=1.0e-6, tendon_material_direct=direct
                        )
                        state, result, control = model.state(), model.state(), model.control()
                        velocities = state.body_qd.numpy()
                        velocities[right, 1] = -1.0
                        if slide:
                            velocities[left, 0] = 1.0
                        state.body_qd.assign(velocities)
                        for step in range(40):
                            solver.step(state, result, control, None, dt)
                            if step in (0, 4, 39):
                                if direct:
                                    solver.check_tendon_material(result)
                                    if step == 0 and n == 2:
                                        test.assertEqual(int(solver.tendon_cone_sweep_count.numpy()[0]), 0)
                                q = result.body_q.numpy()
                                route = np.array(points, dtype=float)
                                route[-1] = q[right, :3]
                                if slide:
                                    route[0] = q[left, :3]
                                length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
                                spring = preload + (length - n) / (n * compliance)
                                viscous = solver.tendon_segment_damping_tension.numpy()
                                total = solver.tendon_segment_material_tension.numpy() + viscous
                                # Identical segments share the route elongation rate equally.
                                expected = 0.0 if slide else damping / n
                                np.testing.assert_allclose(total - spring, expected, atol=1.0e-3, rtol=0)
                                np.testing.assert_allclose(viscous, expected, atol=5.0e-4, rtol=0)
                                if slide:
                                    np.testing.assert_allclose(total, preload, atol=2.0e-3, rtol=0)
                            state, result = result, state


def _translating_roller_response(device, kinematic, movable_anchor):
    dt, radius, damping = 1.0 / 240, 0.1, 20.0
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    roller = builder.add_body(
        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)),
        mass=1.0e6,
        inertia=wp.mat33(np.eye(3) * 1.0e6),
        is_kinematic=kinematic,
    )
    top = (0.0, 0.0, 0.5)
    anchor = (
        builder.add_body(xform=wp.transform(p=wp.vec3(*top)), mass=1.0, inertia=wp.mat33(np.eye(3)))
        if movable_anchor
        else -1
    )
    # Both segments start taut; the load can respond to the tendon throughout the test.
    material = {"material_length": 0.48}
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(0, 0, -0.5)),
            newton.TendonGuide(
                body=roller,
                guide_type=TendonGuideType.ROLLER,
                axis=(0, 1, 0),
                radius=radius,
                orientation=-1,
                mu=0.0,
                **material,
            ),
            newton.TendonGuide(body=anchor, offset=(0, 0, 0) if movable_anchor else top, **material),
        ],
        compliance=0.001 / 0.48,
        damping=damping * 0.48,
    )
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model, iterations=8)
    state, result, control = model.state(), model.state(), model.control()
    velocities = state.body_qd.numpy()
    velocities[roller, 0] = 1.0
    state.body_qd.assign(velocities)
    strains = []
    for step in range(40):
        if kinematic:
            _set_body_translation(state, roller, ((step + 1) * dt, 0.0, 0.0))
        solver.step(state, result, control, None, dt)
        state, result = result, state
        if step >= 38:
            strains.append(solver.tendon_segment_length.numpy() / solver.tendon_segment_material_length.numpy() - 1.0)
    expected = model.tendon_damping.numpy()[0] * (strains[1] - strains[0]) / dt
    anchor_position = state.body_q.numpy()[anchor, :3] if movable_anchor else None
    return solver.tendon_segment_damping_tension.numpy(), expected, anchor_position


def test_translating_roller_damping(test, device):
    """Driving the same roller by pose or by velocity should damp the same stretch."""
    with wp.ScopedDevice(device):
        for movable_anchor in (False, True):
            with test.subTest(movable_anchor=movable_anchor):
                prescribed, expected, anchor = _translating_roller_response(device, True, movable_anchor)
                dynamic, dynamic_expected, reference = _translating_roller_response(device, False, movable_anchor)
                if movable_anchor:
                    np.testing.assert_allclose(anchor, reference, atol=1.0e-5, rtol=0)
                else:
                    test.assertGreater(float(expected.min()), 1.0)
                    # Differencing float32 lengths amplifies their rounding error by damping / dt.
                    np.testing.assert_allclose(dynamic, dynamic_expected, atol=0.003, rtol=0)
                    np.testing.assert_allclose(prescribed, expected, atol=0.003, rtol=0)
                    np.testing.assert_allclose(prescribed, dynamic, atol=0.003, rtol=0)


def test_frictionless_pinhole_equalizes_damped_tension(test, device):
    """A frictionless route must balance total tension, including axial damping."""
    with wp.ScopedDevice(device):
        compliance = 0.1
        for initial_tension, length_rate in ((0.0, 0.001), (1.0, 0.001), (1.0, 0.1)):
            for damping in (0.0, 5.0, 100.0, 200.0):
                with test.subTest(initial_tension=initial_tension, damping=damping, rate=length_rate):
                    rest_length = 1.0 - compliance * initial_tension
                    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
                    left = builder.add_body(
                        xform=wp.transform(p=wp.vec3(-1.0, 0.0, 0.0)),
                        mass=0.0,
                        is_kinematic=True,
                    )
                    pin = builder.add_body(
                        xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.0)),
                        mass=0.0,
                        is_kinematic=True,
                    )
                    right = builder.add_body(
                        xform=wp.transform(p=wp.vec3(1.0, 0.0, 0.0)),
                        mass=0.0,
                        is_kinematic=True,
                    )
                    route = []
                    route.append(
                        newton.TendonGuide(
                            body=left,
                            guide_type=int(TendonGuideType.ANCHOR),
                        )
                    )
                    route.append(
                        newton.TendonGuide(
                            body=pin,
                            guide_type=int(TendonGuideType.PINHOLE),
                            material_length=rest_length,
                        )
                    )
                    route.append(
                        newton.TendonGuide(
                            body=right,
                            guide_type=int(TendonGuideType.ANCHOR),
                            material_length=rest_length,
                        )
                    )
                    builder.add_tendon(route, compliance=compliance / rest_length, damping=damping * rest_length)

                    model = builder.finalize()
                    solver = newton.solvers.SolverXPBD(
                        model,
                        iterations=1,
                        joint_linear_relaxation=1.0,
                        tendon_max_sweeps=32,
                        tendon_settle_tol=1.0e-3,
                    )
                    state_0, state_1 = model.state(), model.state()
                    body_qd = state_0.body_qd.numpy()
                    body_qd[left, 0] = -length_rate
                    state_0.body_qd.assign(body_qd)
                    dt = 0.01

                    solver.step(state_0, state_1, model.control(), None, dt)

                    tension = -solver.tendon_segment_lambda.numpy() / dt
                    # On a taut frictionless route identical segments in series
                    # share the prescribed length rate, including the fixed-side segment.
                    k = 1.0 / compliance
                    expected_tension = initial_tension + 0.5 * damping * length_rate if initial_tension else 0.0
                    if initial_tension and damping:
                        # The two 1 m segments balance total tension at different material
                        # lengths. Their reciprocal material lengths differ by delta;
                        # the sum of the material lengths remains 2 * rest_length.
                        tangent = rest_length * (k + damping / dt)
                        delta = damping * length_rate / tangent
                        z = (rest_length * delta) ** 2
                        expected_tension += tangent * z / (2 * rest_length * (1 + math.sqrt(1 + z)))
                    # Material lengths are stored in float32 at the one-metre scale.
                    # In the unsaturated branch an ulp is amplified by k + b/dt.
                    force_tol = max(1.0e-5, 2 * float(np.spacing(np.float32(rest_length))) * (k + damping / dt))
                    test.assertAlmostEqual(
                        float(tension[0]),
                        float(tension[1]),
                        delta=force_tol,
                        msg=f"Frictionless spans should balance damped tension: {tension}",
                    )
                    test.assertAlmostEqual(float(tension[0]), expected_tension, delta=force_tol)
                    test.assertAlmostEqual(float(tension[1]), expected_tension, delta=force_tol)
                    test.assertLess(int(solver.tendon_cone_sweep_count.numpy()[0]), 32)


def test_tendon_damping_does_not_generate_compression(test, device):
    """Axial damping may reduce cable tension to zero but cannot make it compressive."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
        left = builder.add_body(
            xform=wp.transform(p=wp.vec3(-1.0, 0.0, 0.0)),
            mass=0.0,
            is_kinematic=True,
        )
        right = builder.add_body(
            xform=wp.transform(p=wp.vec3(1.0, 0.0, 0.0)),
            mass=0.0,
            is_kinematic=True,
        )
        route = []
        route.append(newton.TendonGuide(body=left, guide_type=int(TendonGuideType.ANCHOR)))
        route.append(
            newton.TendonGuide(
                body=right,
                guide_type=int(TendonGuideType.ANCHOR),
                material_length=1.9,
            )
        )
        builder.add_tendon(route, compliance=0.1 / 1.9, damping=2.0 * 1.9)

        model = builder.finalize()
        solver = newton.solvers.SolverXPBD(
            model,
            iterations=1,
            joint_linear_relaxation=1.0,
        )
        state_0, state_1 = model.state(), model.state()
        body_qd = state_0.body_qd.numpy()
        body_qd[left, 0] = 1.0
        state_0.body_qd.assign(body_qd)
        dt = 0.01

        solver.step(state_0, state_1, model.control(), None, dt)

        tension = -float(solver.tendon_segment_lambda.numpy()[0]) / dt
        test.assertAlmostEqual(tension, 0.0, delta=1.0e-6)


def test_xpbd_spin_reaction_bounds_accumulated_impulse(test, device):
    """Bound the total friction impulse and retract it when the cable unloads."""
    with wp.ScopedDevice(device):
        for mu, compliance, material in (
            (0.0, [0.01, 0.01], [100.0, 100.0]),
            (0.1, [0.01, 0.01], [100.0, 100.0]),
            (10.0, [0.01, 0.01], [100.0, 100.0]),
            (0.1, [0.0, 0.0], [1.0e26, 1.0e26]),
            (0.1, [0.0, 0.0], [0.0, 0.0]),
        ):
            with test.subTest(mu=mu, compliance=compliance, material=material):
                lambdas = wp.zeros(2)
                law = TendonElasticity()
                law.compliance = wp.array([compliance[0]], dtype=float)
                law.segment_tendon = wp.zeros(2, dtype=int)
                tension = wp.array(material, dtype=float)
                reaction = wp.zeros(3, dtype=wp.vec3)
                deltas = wp.zeros(1, dtype=wp.spatial_vector)
                inputs = [
                    wp.array([wp.transform_identity()], dtype=wp.transform),
                    wp.array([-1, 0, -1], dtype=int),
                    wp.array([-1, 1, -1], dtype=int),
                    wp.zeros(3, dtype=int),
                    wp.array(
                        [int(TendonGuideType.ANCHOR), int(TendonGuideType.ROLLER), int(TendonGuideType.ANCHOR)],
                        dtype=int,
                    ),
                    wp.array([0.0, 1.0, 0.0], dtype=float),
                    wp.array([1.0, math.exp(min(mu * math.pi, 20.0)), 1.0], dtype=float),
                    wp.ones(3, dtype=bool),
                    wp.zeros(3, dtype=wp.vec3),
                    wp.array([[0.0, 1.0, 0.0]] * 3, dtype=wp.vec3),
                    wp.array([[-1.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=wp.vec3),
                    wp.array([[-1.0, 0.0, 0.0], [1.0, 0.0, -1.0]], dtype=wp.vec3),
                    law,
                    tension,
                    wp.zeros(2),
                    lambdas,
                    0.01,
                    reaction,
                ]
                accumulated = 0.0
                for pair in ([-1.0, 0.0], [-1.0, 0.0], [-2.0, 0.0], [-0.5, -0.5], [0.0, -1.0]):
                    lambdas.assign(np.asarray(pair, dtype=np.float32))
                    deltas.zero_()
                    wp.launch(solve_tendon_slip, dim=3, inputs=inputs, outputs=[deltas])
                    accumulated += float(deltas.numpy()[0, 4])
                    rho = np.exp(min(mu * np.pi, 20.0))
                    forces = np.where(np.asarray(compliance) > 0.0, material, -np.asarray(pair) / 0.01)
                    bound = 0.01 * (rho - 1.0) / (rho + 1.0) * float(forces.sum())
                    expected = np.clip(pair[0] - pair[1], -bound, bound)
                    test.assertAlmostEqual(accumulated, float(expected), delta=1.0e-6)
                # Hard spans carry force in their multipliers, not geometric stretch.
                if 0.0 in compliance:
                    lambdas.zero_()
                tension.zero_()
                deltas.zero_()
                wp.launch(solve_tendon_slip, dim=3, inputs=inputs, outputs=[deltas])
                accumulated += float(deltas.numpy()[0, 4])
                test.assertAlmostEqual(accumulated, 0.0, delta=1.0e-6)
                # A world roller must never write its reaction to the last body.
                inputs[3].fill_(-1)
                tension.fill_(100.0)
                deltas.zero_()
                wp.launch(solve_tendon_slip, dim=3, inputs=inputs, outputs=[deltas])
                np.testing.assert_array_equal(deltas.numpy(), 0.0)

        # Exercise the stretch solver's multipliers too: a hard tendon must
        # transmit its finite load to a movable roller, without using d/c.
        for mu in (0.0, 0.1):
            with test.subTest(full_solver=True, mu=mu):
                model, _, _, pulley = build_dynamic_pulley_atwood(mu=mu, compliance=0.0, damping=0.0)
                solver = newton.solvers.SolverXPBD(
                    model, iterations=32, joint_linear_relaxation=1.0, joint_angular_relaxation=1.0
                )
                state, output = model.state(), model.state()
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
                dt = 1.0 / 60.0
                solver.step(state, output, model.control(), None, dt, observables=obs)
                lambdas = solver.tendon_segment_lambda.numpy()
                test.assertTrue(np.all(lambdas < 0.0), "Both hard spans must carry load")
                np.testing.assert_allclose(obs.tendon_segment_tension.numpy(), -lambdas / dt, rtol=1e-6)
                rho = float(solver.tendon_guide_cap_ratio.numpy()[1])
                bound = 0.15 * (rho - 1.0) / (rho + 1.0) * float(-lambdas.sum())
                expected = np.clip(0.15 * float(lambdas[0] - lambdas[1]), -bound, bound)
                inertia = float(model.body_inertia.numpy()[pulley, 1, 1])
                angular_impulse = inertia * float(output.body_qd.numpy()[pulley, 4])
                test.assertAlmostEqual(angular_impulse, expected, delta=1.0e-5)
                if mu > 0.0:
                    test.assertGreater(angular_impulse, 1.0e-3)
                else:
                    test.assertAlmostEqual(angular_impulse, 0.0, delta=1.0e-7)


def test_xpbd_immovable_hard_span_does_not_accumulate_tension(test, device):
    """Keep a hard span between immovable endpoints from growing its impulse with iterations."""
    dt = 0.01
    k = newton.solvers.SolverXPBD.ObservableKind
    with wp.ScopedDevice(device):
        for movable in (False, True):
            tensions = []
            for iterations in (1, 2, 8):
                with test.subTest(movable=movable, iterations=iterations):
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    body = builder.add_body(
                        xform=wp.transform(p=(1.0, 0.0, 0.0)),
                        mass=1.0 if movable else 0.0,
                        inertia=wp.diag(wp.vec3(0.1 if movable else 0.0)),
                        is_kinematic=not movable,
                    )
                    builder.add_tendon(
                        [newton.TendonGuide(body=-1), newton.TendonGuide(body=body, compliance=0.0, rest_length=0.9)]
                    )
                    model = builder.finalize()
                    solver = newton.solvers.SolverXPBD(model, iterations=iterations)
                    state, output = model.state(), model.state()
                    obs = solver.observables({k.TENDON_SEGMENT_TENSION, k.TENDON_SEGMENT_ELONGATION})
                    solver.step(state, output, model.control(), None, dt, observables=obs)
                    tension = float(obs.tendon_segment_tension.numpy()[0])
                    test.assertTrue(np.isfinite(tension))
                    tensions.append(tension)
                    if not movable:
                        np.testing.assert_allclose(output.body_q.numpy()[body, :3], [1.0, 0.0, 0.0], atol=1.0e-7)
                        np.testing.assert_allclose(obs.tendon_segment_elongation.numpy(), [0.1], atol=1.0e-6)
            if movable:
                # A hard span that can pull its endpoint must still report its reaction.
                test.assertTrue(all(tension > 100.0 for tension in tensions), tensions)
            else:
                # The length error cannot be corrected, so extra iterations must not add impulse.
                np.testing.assert_allclose(tensions, tensions[0], atol=1.0e-6)


def test_xpbd_zero_effective_mass_hard_spans_do_not_accumulate_tension(test, device):
    """Keep other zero-effective-mass hard spans from growing their impulse with iterations."""
    dt = 0.01
    k = newton.solvers.SolverXPBD.ObservableKind

    def same_body(builder):
        # Both guides sit on one dynamic body, so the endpoint Jacobians cancel.
        body = builder.add_body(mass=1.0, inertia=wp.diag(wp.vec3(0.1)))
        builder.add_tendon(
            [
                newton.TendonGuide(body=body, offset=(-0.5, 0.0, 0.0)),
                newton.TendonGuide(body=body, offset=(0.5, 0.0, 0.0), compliance=0.0, rest_length=0.9),
            ]
        )
        return body

    def routed(builder):
        # World anchor -> world pinhole -> hanging body; only the second span can move.
        body = builder.add_body(xform=wp.transform(p=(1.0, -1.0, 0.0)), mass=1.0, inertia=wp.diag(wp.vec3(0.1)))
        builder.add_tendon(
            [
                newton.TendonGuide(body=-1),
                newton.TendonGuide(
                    body=-1, guide_type=int(TendonGuideType.PINHOLE), offset=(1.0, 0.0, 0.0), compliance=0.0
                ),
                newton.TendonGuide(body=body, compliance=0.0),
            ]
        )
        return body

    with wp.ScopedDevice(device):
        for name, build, gravity in (("same_body", same_body, 0.0), ("routed", routed, -9.81)):
            tensions = []
            for iterations in (1, 2, 8):
                with test.subTest(case=name, iterations=iterations):
                    builder = newton.ModelBuilder(gravity=(0.0, gravity, 0.0))
                    build(builder)
                    model = builder.finalize()
                    solver = newton.solvers.SolverXPBD(model, iterations=iterations)
                    state, output = model.state(), model.state()
                    obs = solver.observables({k.TENDON_SEGMENT_TENSION})
                    solver.step(state, output, model.control(), None, dt, observables=obs)
                    seg_tension = obs.tendon_segment_tension.numpy()
                    test.assertTrue(np.all(np.isfinite(seg_tension)))
                    tensions.append(float(seg_tension[0]))
                    if name == "routed":
                        # The span to the hanging body still carries its load.
                        test.assertGreater(float(seg_tension[1]), 1.0)
            # The first span has zero effective mass, so extra iterations must not add impulse.
            np.testing.assert_allclose(tensions, tensions[0], atol=1.0e-6)


def test_tendon_slip_uses_active_route_segments(test, device):
    """The slip cone should use the current routed neighbors and their physical tension."""
    with wp.ScopedDevice(device):
        force_l, force_r = 40.0, 60.0
        mu = 0.1

        body_q = wp.array([wp.transform_identity()], dtype=wp.transform)
        tendon_guide_cone_seg_left = wp.array([-1, -1, 0, -1], dtype=int)
        tendon_guide_cone_seg_right = wp.array([-1, -1, 2, -1], dtype=int)
        tendon_guide_body = wp.array([0, 0, 0, 0], dtype=int)
        tendon_guide_type = wp.array(
            [
                int(TendonGuideType.ANCHOR),
                int(TendonGuideType.ROLLER),
                int(TendonGuideType.ROLLER),
                int(TendonGuideType.ANCHOR),
            ],
            dtype=int,
        )
        tendon_guide_radius = wp.array([0.0, 0.1, 1.0, 0.0], dtype=float)
        tendon_guide_cap_ratio = wp.array([1.0, 1.0, math.exp(mu * math.pi), 1.0], dtype=float)
        tendon_guide_active = wp.array([True, False, True, True], dtype=bool)
        tendon_guide_offset = wp.zeros(4, dtype=wp.vec3)
        tendon_guide_axis = wp.array([wp.vec3(0.0, 1.0, 0.0)] * 4, dtype=wp.vec3)
        seg_attachment_l = wp.array([wp.vec3(-1.0, 0.0, -1.0), wp.vec3(0.0), wp.vec3(1.0, 0.0, 0.0)], dtype=wp.vec3)
        seg_attachment_r = wp.array([wp.vec3(-1.0, 0.0, 0.0), wp.vec3(0.0), wp.vec3(1.0, 0.0, -1.0)], dtype=wp.vec3)
        law = TendonElasticity()
        law.compliance = wp.array([0.01], dtype=float)
        law.segment_tendon = wp.zeros(3, dtype=int)
        seg_material_tension = wp.array([force_l, 0.0, force_r], dtype=float)
        seg_damping_tension = wp.zeros(3, dtype=float)
        seg_lambda = wp.array([-1.0, 0.0, 0.0], dtype=float)
        body_deltas = wp.zeros(1, dtype=wp.spatial_vector)

        wp.launch(
            solve_tendon_slip,
            dim=4,
            inputs=[
                body_q,
                tendon_guide_cone_seg_left,
                tendon_guide_cone_seg_right,
                tendon_guide_body,
                tendon_guide_type,
                tendon_guide_radius,
                tendon_guide_cap_ratio,
                tendon_guide_active,
                tendon_guide_offset,
                tendon_guide_axis,
                seg_attachment_l,
                seg_attachment_r,
                law,
                seg_material_tension,
                seg_damping_tension,
                seg_lambda,
                0.01,
                wp.zeros(4, dtype=wp.vec3),
            ],
            outputs=[body_deltas],
        )

        cap_ratio = math.exp(mu * math.pi)
        beta = (cap_ratio - 1.0) / (cap_ratio + 1.0)
        expected_spin_y = -min(1.0, 0.01 * beta * (force_l + force_r))

        test.assertAlmostEqual(float(body_deltas.numpy()[0, 4]), expected_spin_y, delta=1.0e-6)


def test_same_body_tendon_segment_reports_constitutive_tension(test, device):
    """A segment internal to one rigid body should not acquire effective mass."""
    with wp.ScopedDevice(device):
        length = 1.0e-3
        compliance = 1.0e-8
        rest_length = 0.99 * length

        builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(
            mass=1.0,
            inertia=wp.mat33(
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ),
            lock_inertia=True,
        )
        route = []
        route.append(
            newton.TendonGuide(
                body=body,
                guide_type=int(TendonGuideType.ANCHOR),
                offset=(-0.5 * length, 0.0, 0.0),
            )
        )
        route.append(
            newton.TendonGuide(
                body=body,
                guide_type=int(TendonGuideType.ANCHOR),
                offset=(0.5 * length, 0.0, 0.0),
                material_length=rest_length,
            )
        )
        builder.add_tendon(route, compliance=compliance / rest_length)

        model = builder.finalize()
        solver = newton.solvers.SolverXPBD(model, iterations=1, joint_linear_relaxation=1.0)
        state_0, state_1 = model.state(), model.state()
        initial_pose = state_0.body_q.numpy().copy()
        dt = 1.0 / 120.0

        state_0.clear_forces()
        solver.step(state_0, state_1, model.control(), None, dt)

        span_length = float(
            np.linalg.norm(
                solver.tendon_segment_attachment_r.numpy()[0] - solver.tendon_segment_attachment_l.numpy()[0]
            )
        )
        expected_tension = (span_length - rest_length) / compliance
        lambda_tension = float(-solver.tendon_segment_lambda.numpy()[0] / dt)

        test.assertAlmostEqual(lambda_tension, expected_tension, delta=0.1)
        np.testing.assert_allclose(state_1.body_q.numpy(), initial_pose, rtol=0.0, atol=1.0e-7)


def test_same_body_rolling_route_matches_length_gradient(test, device):
    """Stretch and damping rows must differentiate the complete routed length."""
    with wp.ScopedDevice(device):
        anchor_point = np.array([-0.8, -0.5], dtype=np.float64)
        roller_center_local = np.array([0.1, 0.15], dtype=np.float64)
        attachment_local = np.array([0.5, -0.3], dtype=np.float64)
        radius = 0.12
        angle = 0.23

        builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
        anchor = builder.add_body(
            xform=wp.transform(p=wp.vec3(anchor_point[0], anchor_point[1], 0.0)),
            mass=0.0,
            is_kinematic=True,
        )
        body = builder.add_body(
            xform=wp.transform(q=wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)),
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            lock_inertia=True,
        )
        route = []
        route.append(newton.TendonGuide(body=anchor, guide_type=int(TendonGuideType.ANCHOR)))
        route.append(
            newton.TendonGuide(
                body=body,
                guide_type=int(TendonGuideType.ROLLER),
                radius=radius,
                orientation=-1,
                mu=0.0,
                offset=(*roller_center_local, 0.0),
                material_length=-1.0,
            )
        )
        route.append(
            newton.TendonGuide(
                body=body,
                guide_type=int(TendonGuideType.ANCHOR),
                offset=(*attachment_local, 0.0),
                material_length=-1.0,
            )
        )
        builder.add_tendon(route, compliance=1.0e-3)

        model = builder.finalize()
        solver = newton.solvers.SolverXPBD(model, iterations=1, joint_linear_relaxation=1.0)
        state = model.state()
        attachment_l = solver.tendon_segment_attachment_l.numpy()
        attachment_r = solver.tendon_segment_attachment_r.numpy()
        tangent_left_ref = attachment_r[0, :2].astype(np.float64)
        tangent_right_ref = attachment_l[1, :2].astype(np.float64)

        def rotate(point, q):
            c = math.cos(q)
            s = math.sin(q)
            return np.array([c * point[0] - s * point[1], s * point[0] + c * point[1]])

        def tangent_point(point, center, reference):
            offset = point - center
            distance_sq = float(np.dot(offset, offset))
            base = center + radius * radius * offset / distance_sq
            perpendicular = np.array([-offset[1], offset[0]])
            tangent_offset = radius * math.sqrt(distance_sq - radius * radius) * perpendicular / distance_sq
            candidates = (base + tangent_offset, base - tangent_offset)
            return min(candidates, key=lambda candidate: np.linalg.norm(candidate - reference))

        def routed_length(q):
            center = rotate(roller_center_local, q)
            attachment = rotate(attachment_local, q)
            tangent_left = tangent_point(anchor_point, center, tangent_left_ref)
            tangent_right = tangent_point(attachment, center, tangent_right_ref)
            radial_left = (tangent_left - center) / radius
            radial_right = (tangent_right - center) / radius
            wrap_angle = abs(
                math.atan2(
                    radial_left[0] * radial_right[1] - radial_left[1] * radial_right[0],
                    float(np.dot(radial_left, radial_right)),
                )
            )
            return (
                np.linalg.norm(tangent_left - anchor_point)
                + radius * wrap_angle
                + np.linalg.norm(attachment - tangent_right)
            )

        finite_difference_step = 1.0e-2
        expected_gradient = (
            routed_length(angle + finite_difference_step) - routed_length(angle - finite_difference_step)
        ) / (2.0 * finite_difference_step)

        span_lengths = np.linalg.norm(attachment_r - attachment_l, axis=1)
        solver.tendon_segment_material_length.assign(span_lengths / 1.01)
        solver.tendon_segment_lambda.zero_()
        solver.tendon_segment_delta_lambda.zero_()
        body_deltas = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=model.device)
        zero_inv_mass = wp.zeros(model.body_count, dtype=float, device=model.device)
        zero_inv_inertia = wp.zeros(model.body_count, dtype=wp.mat33, device=model.device)
        dt = 1.0 / 120.0

        wp.launch(
            kernel=solve_tendon_stretch,
            dim=model.tendon_segment_count,
            inputs=[
                state.body_q,
                state.body_qd,
                model.body_com,
                zero_inv_mass,
                zero_inv_inertia,
                model.tendon_guide_body,
                model.tendon_guide_type,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                solver.tendon_segment_material_length,
                solver.tendon_segment_length,
                solver.tendon_segment_attachment_l,
                solver.tendon_segment_attachment_r,
                solver._tendon_elasticity,
                solver.tendon_segment_active_damping,
                solver._tendon_extension_start,
                solver._tendon_other_rates,
                solver.tendon_segment_lambda,
                solver.tendon_segment_delta_lambda,
                solver.tendon_segment_active,
                solver.tendon_segment_active_guide_l,
                solver.tendon_segment_active_guide_r,
                1.0 / dt,
                1.0,
                dt,
            ],
            outputs=[solver.tendon_segment_material_tension, body_deltas],
            device=model.device,
        )

        delta_lambda = solver.tendon_segment_delta_lambda.numpy()
        solved_lengths = np.linalg.norm(
            solver.tendon_segment_attachment_r.numpy() - solver.tendon_segment_attachment_l.numpy(), axis=1
        )
        expected_material_tension = np.maximum(solved_lengths - solver.tendon_segment_material_length.numpy(), 0.0)
        expected_material_tension /= solver.tendon_segment_material_length.numpy() * model.tendon_compliance.numpy()[0]
        np.testing.assert_allclose(
            solver.tendon_segment_material_tension.numpy(),
            expected_material_tension,
            rtol=1.0e-5,
            atol=1.0e-5,
        )
        test.assertAlmostEqual(float(delta_lambda[0]), float(delta_lambda[1]), delta=1.0e-6)
        stretch_gradient = float(body_deltas.numpy()[body, 5] / np.mean(delta_lambda))
        test.assertAlmostEqual(stretch_gradient, expected_gradient, delta=1.0e-4)

        body_qd = np.zeros((model.body_count, 6), dtype=np.float32)
        body_qd[body, 5] = 1.0
        state.body_qd.assign(wp.array(body_qd, dtype=wp.spatial_vector, device=device))
        length_rates = wp.zeros(model.tendon_segment_count, dtype=float, device=model.device)
        wp.launch(
            kernel=_measure_tendon_segment_length_rates,
            dim=model.tendon_segment_count,
            inputs=[
                state.body_q,
                state.body_qd,
                model.body_com,
                model.tendon_guide_body,
                model.tendon_guide_type,
                model.tendon_guide_offset,
                model.tendon_guide_axis,
                solver.tendon_segment_active_guide_l,
                solver.tendon_segment_active_guide_r,
                solver.tendon_segment_attachment_l,
                solver.tendon_segment_attachment_r,
            ],
            outputs=[length_rates],
            device=model.device,
        )
        test.assertAlmostEqual(float(np.sum(length_rates.numpy())), expected_gradient, delta=1.0e-4)


def test_rolling_link_body_preserves_center_motion_jacobian(test, device):
    """A rolling endpoint must retain torque caused by motion of its center."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, 0.0))
        anchor = builder.add_body(xform=wp.transform(p=wp.vec3(0.5, -1.5, 0.0)), mass=0.0)
        link = builder.add_link(
            mass=1.0,
            inertia=wp.mat33(
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ),
            lock_inertia=True,
        )
        joint = builder.add_joint_revolute(
            parent=-1,
            child=link,
            axis=Axis.Z,
            target_ke=0.0,
            target_kd=0.0,
        )
        builder.add_articulation([joint])

        route = []
        route.append(newton.TendonGuide(body=anchor, guide_type=int(TendonGuideType.ANCHOR)))
        route.append(
            newton.TendonGuide(
                body=link,
                guide_type=int(TendonGuideType.ROLLER),
                radius=0.2,
                orientation=-1,
                mu=0.0,
                offset=(2.5, 2.5, 0.0),
                material_length=-1.0,
            )
        )
        route.append(
            newton.TendonGuide(
                body=link,
                guide_type=int(TendonGuideType.ANCHOR),
                offset=(1.5, -2.5, 0.0),
                material_length=-1.0,
            )
        )
        builder.add_tendon(route, compliance=1.0e-3)

        model = builder.finalize()
        solver = newton.solvers.SolverXPBD(model, iterations=8, joint_linear_relaxation=1.0)
        span_lengths = np.linalg.norm(
            solver.tendon_segment_attachment_r.numpy() - solver.tendon_segment_attachment_l.numpy(), axis=1
        )
        # The total routed length increases with positive joint rotation in this
        # geometry, so tension must drive the joint in the negative direction.
        state_0, state_1 = model.state(), model.state()
        solver.reset(state_0)
        state_0.tendon_segment_material_length.assign(span_lengths - 0.01)
        for _ in range(4):
            state_0.clear_forces()
            solver.step(state_0, state_1, model.control(), None, 1.0 / 120.0)
            state_0, state_1 = state_1, state_0

        newton.eval_ik(model, state_0, model.joint_q, model.joint_qd)
        joint_q = int(model.joint_q_start.numpy()[joint])
        test.assertLess(float(model.joint_q.numpy()[joint_q]), -1.0e-3)


def test_signed_rolling_arc_resolves_small_rotations(test, device):
    """Distinguish a stationary contact from small rotations in either direction."""
    radius = 0.1
    angles = 0.7 + np.array([0.0, -1.0e-6, 1.0e-6])
    points = (radius * np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))).astype(np.float32)
    with wp.ScopedDevice(device):
        arcs = wp.empty(len(points), dtype=float)
        wp.launch(_measure_rolling_arcs, dim=len(points), inputs=[wp.array(points, dtype=wp.vec3), radius, arcs])
        actual = arcs.numpy()

    # Use the representable input points as the reference, not the pre-rounding angles.
    radial = points.astype(np.float64)
    expected = radius * np.arctan2(np.cross(radial, radial[0])[:, 2], radial @ radial[0])
    test.assertEqual(actual[0], 0.0)
    np.testing.assert_allclose(actual[1:], expected[1:], rtol=2.0e-5, atol=1.0e-12)


def test_unloaded_motorized_pulley_does_not_drive_slider(test, device):
    """Check that finite friction cannot grip a cable with no paying-out tension."""
    with wp.ScopedDevice(device):
        model, slider_idx, pulley_idx, drive_joint = build_motorized_pulley_drive(mu=10.0)
        state = run_motorized_model(model, drive_joint)
        body_q = state.body_q.numpy()
        test.assertTrue(np.isfinite(body_q).all(), "Non-finite motorized pulley state")

        slider_x = float(body_q[slider_idx][0])
        q = body_q[pulley_idx]
        theta = abs(2.0 * np.arctan2(float(q[5]), float(q[6])))

        test.assertGreater(theta, 0.5, f"Drive pulley should rotate under its target: theta={theta:.4f}")
        test.assertAlmostEqual(slider_x, -0.4, delta=1.0e-6)
        test.assertAlmostEqual(float(state.body_qd.numpy()[slider_idx, 0]), 0.0, delta=5.0e-6)


def test_frictionless_motorized_pulley_does_not_drive_slider(test, device):
    """With mu=0, pulley spin should not inject cable sliding through rolling transfer."""
    with wp.ScopedDevice(device):
        model, slider_idx, pulley_idx, drive_joint = build_motorized_pulley_drive(mu=0.0)
        state = run_motorized_model(model, drive_joint)
        body_q = state.body_q.numpy()
        test.assertTrue(np.isfinite(body_q).all(), "Non-finite frictionless motorized pulley state")

        slider_x = float(body_q[slider_idx][0])
        q = body_q[pulley_idx]
        theta = abs(2.0 * np.arctan2(float(q[5]), float(q[6])))

        test.assertGreater(theta, 0.5, f"Frictionless drive pulley should still rotate: theta={theta:.4f}")
        test.assertAlmostEqual(slider_x, -0.4, delta=1.0e-6)
        test.assertAlmostEqual(float(state.body_qd.numpy()[slider_idx, 0]), 0.0, delta=5.0e-6)


def test_unloaded_motorized_pulley_preserves_rest(test, device):
    """Check that an unloaded spinning pulley does not inject stretch during startup."""
    with wp.ScopedDevice(device):
        model, slider_idx, pulley_idx, drive_joint = build_motorized_pulley_drive(mu=10.0)
        solver = newton.solvers.SolverXPBD(model, iterations=12, joint_linear_relaxation=0.8)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        q_start = int(model.joint_q_start.numpy()[drive_joint])
        initial_x = float(state_0.body_q.numpy()[slider_idx][0])
        initial_rest = solver.tendon_segment_material_length.numpy().copy()
        dt = 1.0 / 60.0 / 10.0
        for _ in range(30):
            control.joint_target_q[q_start : q_start + 1].fill_(1.0)
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0

        body_q = state_0.body_q.numpy()
        slider_dx = float(body_q[slider_idx][0]) - initial_x
        theta = abs(2.0 * np.arctan2(float(body_q[pulley_idx][5]), float(body_q[pulley_idx][6])))

        test.assertGreater(theta, 0.1, f"Pulley should have started rotating: theta={theta:.4f}")
        test.assertAlmostEqual(slider_dx, 0.0, delta=1.0e-5)
        np.testing.assert_allclose(state_0.tendon_segment_material_length.numpy(), initial_rest, atol=1.0e-5, rtol=0)


def test_motorized_pulley_updates_rest_in_first_step(test, device):
    """Check that a pre-tensioned cable grips during the first step of pulley rotation."""
    with wp.ScopedDevice(device):
        model, _, pulley_idx, drive_joint = build_motorized_pulley_drive(mu=10.0)
        model.tendon_compliance.fill_(1.0e-3)
        model.tendon_segment_material_length.fill_(math.sqrt(0.4**2 - 0.1**2) - 0.01)
        solver = newton.solvers.SolverXPBD(model, iterations=12, joint_linear_relaxation=0.8)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        q_start = int(model.joint_q_start.numpy()[drive_joint])
        initial_rest = solver.tendon_segment_material_length.numpy().copy()
        control.joint_target_q[q_start : q_start + 1].fill_(1.0)

        state_0.clear_forces()
        collision_pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0 / 10.0)

        body_q = state_1.body_q.numpy()
        theta = abs(2.0 * np.arctan2(float(body_q[pulley_idx][5]), float(body_q[pulley_idx][6])))
        rest_delta = solver.tendon_segment_material_length.numpy() - initial_rest

        test.assertGreater(theta, 1.0e-3, f"Drive pulley should rotate in the first step: theta={theta:.6f}")
        test.assertGreater(
            float(np.max(np.abs(rest_delta))),
            1.0e-4,
            f"Pulley rotation should transfer rolling rest length in the first step: delta={rest_delta}",
        )


def _moving_rolling_route_material_error(solver_factory, mu, short_segment=None):
    # Keep both spans taut in the depletion case; a slack neighbor would
    # simply refill the short span instead of exercising its rest floor.
    model, _ = build_kinematic_rolling_transport(mu=mu, pre_stretch=0.25 if short_segment is not None else 0.0)
    endpoint = int(model.tendon_guide_body.numpy()[2])
    start_angle = -0.2
    body_q = model.body_q.numpy()
    body_q[endpoint, :3] = np.array([0.4 * math.cos(start_angle), 0.4 * math.sin(start_angle), 0.0], dtype=np.float32)
    model.body_q.assign(body_q)

    solver = solver_factory(model)
    state_0, state_1 = model.state(), model.state()
    solver.reset(state_0)
    if short_segment is not None:
        rest = solver.tendon_segment_material_length.numpy()
        total_rest = float(np.sum(rest))
        rest[short_segment] = 1.0e-5
        rest[1 - short_segment] = total_rest - rest[short_segment]
        state_0.tendon_segment_material_length.assign(rest)

    control = model.control()
    radius = float(model.tendon_guide_radius.numpy()[1])
    normal = model.tendon_guide_axis.numpy()[1]

    def material_length():
        radial_l = solver.tendon_segment_attachment_r.numpy()[0]
        radial_r = solver.tendon_segment_attachment_l.numpy()[1]
        theta = abs(
            math.atan2(
                float(np.dot(np.cross(radial_l, radial_r), normal)),
                float(np.dot(radial_l, radial_r)),
            )
        )
        return float(np.sum(solver.tendon_segment_material_length.numpy())) + theta * radius

    expected_material = material_length()
    max_material_error = 0.0
    min_short_rest = math.inf
    for angle in np.linspace(start_angle, 0.2, 21):
        body_q = state_0.body_q.numpy()
        body_q[endpoint, :3] = np.array([0.4 * math.cos(angle), 0.4 * math.sin(angle), 0.0], dtype=np.float32)
        state_0.body_q.assign(body_q)
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 60.0)
        state_0, state_1 = state_1, state_0
        max_material_error = max(max_material_error, abs(material_length() - expected_material))
        if short_segment is not None:
            min_short_rest = min(min_short_rest, float(solver.tendon_segment_material_length.numpy()[short_segment]))
    return max_material_error, min_short_rest


def test_moving_rolling_route_conserves_material(test, device):
    """Changing a rolling guide's wrap angle should not change total cable material."""
    with wp.ScopedDevice(device):

        def solver_factory(model):
            return newton.solvers.SolverXPBD(model, iterations=4)

        for mu in (0.0, 0.2, 100.0):
            with test.subTest(mu=mu):
                error, _ = _moving_rolling_route_material_error(solver_factory, mu)
                test.assertLess(error, 1.0e-4, f"Cable material drifted by {error} m for mu={mu}")

        for short_segment in (0, 1):
            with test.subTest(short_segment=short_segment):
                error, min_rest = _moving_rolling_route_material_error(solver_factory, 100.0, short_segment)
                test.assertLess(
                    error,
                    1.0e-4,
                    f"Cable material drifted by {error} m when segment {short_segment} started near its minimum rest length",
                )
                test.assertGreaterEqual(min_rest, 0.99e-6)
                if short_segment == 1:
                    test.assertLess(min_rest, 1.1e-6, "The moving route must actually deplete the outgoing span")


def test_kinematic_rolling_transfer_independent_of_iterations(test, device):
    """Prescribed pulley spin should transfer the same material for any XPBD iteration count."""

    def run_once(iterations):
        model, pulley_idx = build_kinematic_rolling_transport(mu=10.0, pre_stretch=0.08)
        solver = newton.solvers.SolverXPBD(model, iterations=iterations, joint_linear_relaxation=1.0)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        initial_rest = solver.tendon_segment_material_length.numpy().copy()
        angle = 0.4
        body_q = state_0.body_q.numpy()
        body_q[pulley_idx, 3:] = np.array([0.0, 0.0, np.sin(0.5 * angle), np.cos(0.5 * angle)], dtype=np.float32)
        state_0.body_q.assign(body_q)

        solver.step(state_0, state_1, control, None, 1.0 / 60.0)
        return solver.tendon_segment_material_length.numpy() - initial_rest

    with wp.ScopedDevice(device):
        reference = run_once(1)
        # R * angle = 0.04 m. Both spans stay taut, with tension ratio 3
        # below the capstan bound.
        np.testing.assert_allclose(np.sort(reference), [-0.04, 0.04], atol=1.0e-6, rtol=0)
        for iterations in (2, 4, 8, 16):
            rest_delta = run_once(iterations)
            np.testing.assert_allclose(
                rest_delta,
                reference,
                rtol=1.0e-6,
                atol=1.0e-6,
                err_msg=(
                    "Rolling material transport should be a time-step update, not an XPBD iteration update: "
                    f"iterations={iterations}, reference={reference}, actual={rest_delta}"
                ),
            )


def test_kinematic_rolling_transfer_independent_of_cone_sweeps(test, device):
    """Prescribed pulley spin should transfer the same material for any cone sweep count.

    Inside the sticking cone, the pre-tensioned cable follows the pulley motion;
    refining the capstan cone must not erode that transport. ``tendon_settle_tol=0``
    forces the full ``tendon_max_sweeps`` budget so the executed count varies.
    """

    def run_once(tendon_max_sweeps):
        model, pulley_idx = build_kinematic_rolling_transport(mu=10.0, pre_stretch=0.08)
        solver = newton.solvers.SolverXPBD(
            model,
            iterations=8,
            joint_linear_relaxation=1.0,
            tendon_max_sweeps=tendon_max_sweeps,
            tendon_settle_tol=0.0,
        )
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        initial_rest = solver.tendon_segment_material_length.numpy().copy()
        angle = 0.4
        body_q = state_0.body_q.numpy()
        body_q[pulley_idx, 3:] = np.array([0.0, 0.0, np.sin(0.5 * angle), np.cos(0.5 * angle)], dtype=np.float32)
        state_0.body_q.assign(body_q)

        solver.step(state_0, state_1, control, None, 1.0 / 60.0)
        rest_delta = solver.tendon_segment_material_length.numpy() - initial_rest
        sweep_count = int(solver.tendon_cone_sweep_count.numpy()[0])
        return rest_delta, sweep_count

    with wp.ScopedDevice(device):
        reference, reference_sweeps = run_once(1)
        # R * angle = 0.04 m. Both spans stay taut, with tension ratio 3
        # below the capstan bound.
        np.testing.assert_allclose(np.sort(reference), [-0.04, 0.04], atol=1.0e-6, rtol=0)
        test.assertEqual(reference_sweeps, 1)
        for tendon_max_sweeps in (2, 4, 8, 16, 64, 256, 512):
            rest_delta, sweep_count = run_once(tendon_max_sweeps)
            np.testing.assert_allclose(
                rest_delta,
                reference,
                rtol=1.0e-5,
                atol=1.0e-6,
                err_msg=(
                    "Rolling material transport should be invariant to the capstan sweep count: "
                    f"tendon_max_sweeps={tendon_max_sweeps}, reference={reference}, actual={rest_delta}"
                ),
            )
            test.assertEqual(sweep_count, tendon_max_sweeps)


def test_frictionless_zero_span_equalizes_global_tension(test, device):
    """A zero-rest middle span should not split a frictionless tendon into tension islands."""
    with wp.ScopedDevice(device):
        model, initial_rest, compliance = build_frictionless_zero_span_route()
        # this test checks tight equalization (rtol 1e-4), so request a tight cone tolerance
        solver = newton.solvers.SolverXPBD(model, iterations=12, joint_linear_relaxation=1.0, tendon_settle_tol=1.0e-6)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        solver.step(state_0, state_1, control, None, 1.0 / 60.0)

        att_l = solver.tendon_segment_attachment_l.numpy()
        att_r = solver.tendon_segment_attachment_r.numpy()
        rest = solver.tendon_segment_material_length.numpy()
        lengths = np.linalg.norm(att_r - att_l, axis=1)
        tensions = np.maximum(lengths - rest, 0.0) / (compliance * np.maximum(rest, 1.0e-6))
        nonzero_span = lengths > 1.0e-5
        available = np.sum(initial_rest, dtype=float) - 1.0e-6 * np.count_nonzero(~nonzero_span)
        expected_tension = (np.sum(lengths[nonzero_span], dtype=float) / available - 1.0) / compliance

        np.testing.assert_allclose(
            np.sum(rest),
            np.sum(initial_rest),
            rtol=1.0e-6,
            atol=1.0e-6,
            err_msg=f"Frictionless serial traversal should preserve total free-span rest length: {rest}",
        )
        np.testing.assert_allclose(
            tensions[nonzero_span],
            expected_tension,
            rtol=1.0e-4,
            atol=1.0e-3,
            err_msg=f"Frictionless nonzero spans should share one global tension: {tensions}, rest={rest}",
        )


def test_finite_friction_zero_span_respects_global_capstan_cone(test, device):
    """A depleted middle span should not strand finite-friction tension islands."""
    with wp.ScopedDevice(device):
        mu = 0.2
        points = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 1.0),
            (2.0, 0.0, 1.0),
        ]
        initial_rest = np.asarray([0.5, 1.0e-6, 0.9, 0.9], dtype=np.float32)
        model, initial_rest, compliance = build_frictionless_zero_span_route(
            mu=mu,
            points=points,
            rest_lengths=initial_rest,
        )
        solver = newton.solvers.SolverXPBD(model, iterations=12, joint_linear_relaxation=1.0)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        solver.step(state_0, state_1, control, None, 1.0 / 60.0)

        att_l = solver.tendon_segment_attachment_l.numpy()
        att_r = solver.tendon_segment_attachment_r.numpy()
        rest = solver.tendon_segment_material_length.numpy()
        lengths = np.linalg.norm(att_r - att_l, axis=1)
        tensions = np.maximum(lengths - rest, 0.0) / (compliance * np.maximum(rest, 1.0e-6))
        nonzero_tensions = tensions[lengths > 1.0e-5]
        capstan_ratio = np.exp(mu * np.pi)

        np.testing.assert_allclose(
            np.sum(rest),
            np.sum(initial_rest),
            rtol=1.0e-6,
            atol=1.0e-6,
            err_msg=f"Finite-friction serial traversal should preserve total free-span rest length: {rest}",
        )
        for left, right in pairwise(nonzero_tensions):
            test.assertLessEqual(
                left,
                capstan_ratio * right + 1.0,
                f"Left tension escaped finite capstan cone: tensions={tensions}, rest={rest}",
            )
            test.assertLessEqual(
                right,
                capstan_ratio * left + 1.0,
                f"Right tension escaped finite capstan cone: tensions={tensions}, rest={rest}",
            )


def test_stiff_pinhole_capstan_matches_euler_eytelwein(test, device):
    """A stiff (low-compliance) cable wrapping a pinhole pulley must still obey the capstan
    equation: under loading the anchor/slider tension ratio approaches exp(-mu*pi).

    Regression for the stiff-cable under-shoot: when the per-segment stretch d = len - rest is
    recomputed as a difference of ~1e-3 m lengths every relaxation sweep, the ~1e-9 m friction
    transfers vanish into float32 cancellation and the cone is over-applied (ratio collapses to
    ~0.5 instead of 0.73). Tracking d as precise state across the sweeps restores the bound.
    """
    with wp.ScopedDevice(device):
        mu, fmax, substeps, fps = 0.1, 10.0, 16, 12
        model, slider = build_stiff_pinhole_capstan(n_pinholes=9, mu=mu, compliance=2.0e-8)
        solver = newton.solvers.SolverXPBD(model, iterations=32, joint_linear_relaxation=1.0)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        compliance = model.tendon_compliance.numpy()[0]

        frame_dt = 1.0 / fps
        sub_dt = frame_dt / substeps
        n_frames = fps  # ramp force 0 -> fmax over 1 s (loading only)
        body_f = np.zeros((model.body_count, 6), dtype=np.float32)
        ratios = []
        for frame in range(n_frames):
            f_cmd = fmax * (frame + 1) / n_frames
            for _ in range(substeps):
                state_0.clear_forces()
                body_f[slider] = (0.0, 0.0, -f_cmd, 0.0, 0.0, 0.0)  # pull slider along -Z
                state_0.body_f.assign(wp.array(body_f, dtype=wp.spatial_vector))
                solver.step(state_0, state_1, control, contacts, sub_dt)
                state_0, state_1 = state_1, state_0
            if 0.6 * fmax <= f_cmd <= 0.95 * fmax:
                att_l = solver.tendon_segment_attachment_l.numpy()
                att_r = solver.tendon_segment_attachment_r.numpy()
                rest = solver.tendon_segment_material_length.numpy()
                tension = np.maximum(np.linalg.norm(att_r - att_l, axis=1) - rest, 0.0) / (rest * compliance)
                ratios.append(tension[0] / max(tension[-1], 1.0e-9))  # T_anchor / T_slider

        ratio = float(np.mean(ratios))
        target = math.exp(-mu * math.pi)  # 0.7304
        # broken kernel collapses to ~0.5 (over-friction); fixed tracks the capstan bound.
        test.assertGreater(
            ratio, 0.66, f"stiff capstan under-shoots Euler-Eytelwein: ratio={ratio:.4f}, target={target:.4f}"
        )
        test.assertLess(
            ratio, 0.81, f"stiff capstan over-shoots Euler-Eytelwein: ratio={ratio:.4f}, target={target:.4f}"
        )


def test_settle_tol_early_out_matches_full_sweeps(test, device):
    """The settle-based cone early-out must not change the converged capstan result.

    The relaxation stops once the final capstan-force residual satisfies the
    absolute and relative tolerances; the default must reach the same Euler-Eytelwein bound as
    forcing the full sweep budget (``tendon_settle_tol=0``). Regression for an early-out that
    fires before the cone has settled and leaves the cable under-relaxed.
    """
    with wp.ScopedDevice(device):
        mu, fmax, substeps, fps = 0.1, 10.0, 24, 12

        def run(settle_tol, max_sweeps):
            model, slider = build_stiff_pinhole_capstan(n_pinholes=7, mu=mu, compliance=2.0e-8)
            solver = newton.solvers.SolverXPBD(
                model,
                iterations=32,
                joint_linear_relaxation=1.0,
                tendon_max_sweeps=max_sweeps,
                tendon_settle_tol=settle_tol,
            )
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            collision_pipeline = newton.CollisionPipeline(model)
            contacts = collision_pipeline.contacts()
            compliance = model.tendon_compliance.numpy()[0]
            sub_dt = (1.0 / fps) / substeps
            body_f = np.zeros((model.body_count, 6), dtype=np.float32)
            ratios = []
            for frame in range(fps):  # ramp force 0 -> fmax over 1 s (loading only)
                f_cmd = fmax * (frame + 1) / fps
                for _ in range(substeps):
                    state_0.clear_forces()
                    body_f[slider] = (0.0, 0.0, -f_cmd, 0.0, 0.0, 0.0)
                    state_0.body_f.assign(wp.array(body_f, dtype=wp.spatial_vector))
                    solver.step(state_0, state_1, control, contacts, sub_dt)
                    state_0, state_1 = state_1, state_0
                if 0.6 * fmax <= f_cmd <= 0.95 * fmax:
                    att_l = solver.tendon_segment_attachment_l.numpy()
                    att_r = solver.tendon_segment_attachment_r.numpy()
                    rest = solver.tendon_segment_material_length.numpy()
                    tension = np.maximum(np.linalg.norm(att_r - att_l, axis=1) - rest, 0.0) / (rest * compliance)
                    ratios.append(tension[0] / max(tension[-1], 1.0e-9))  # T_anchor / T_slider
            return float(np.mean(ratios)), int(solver.tendon_cone_sweep_count.numpy()[0])

        target = math.exp(-mu * math.pi)  # 0.7304
        early, early_sweeps = run(1.0e-3, 256)
        full, full_sweeps = run(0.0, 64)
        test.assertAlmostEqual(
            early, full, delta=0.02, msg=f"early-out ratio {early:.4f} should match full sweeps {full:.4f}"
        )
        test.assertLess(early_sweeps, 256, "Default tolerance should stop before the sweep cap")
        test.assertEqual(full_sweeps, 64, "Zero tolerance should run the requested full sweep budget")
        test.assertGreater(early, 0.66, f"early-out under-shoots capstan bound: {early:.4f}, target={target:.4f}")
        test.assertLess(early, 0.81, f"early-out over-shoots capstan bound: {early:.4f}, target={target:.4f}")


def test_slack_tendon_settles_without_chasing_vanishing_tension(test, device):
    """An almost-slack tendon should not chase a vanishing relative tension scale."""
    with wp.ScopedDevice(device):

        def run(settle_tol, max_sweeps):
            model, initial_rest, _ = build_frictionless_zero_span_route(
                compliance=1.0e-4,
                points=[
                    (0.0, 0.0, 0.0),
                    (1.0, 0.0, 0.0),
                    (2.0, 0.0, 0.0),
                    (3.0, 0.0, 0.0),
                ],
                rest_lengths=[1.001, 0.9999999, 1.001],
            )
            solver = newton.solvers.SolverXPBD(
                model,
                iterations=1,
                tendon_max_sweeps=max_sweeps,
                tendon_settle_tol=settle_tol,
            )
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, model.control(), None, 1.0 / 60.0)
            return (
                solver.tendon_segment_material_length.numpy(),
                int(solver.tendon_cone_sweep_count.numpy()[0]),
                initial_rest,
            )

        early_rest, early_sweeps, initial_rest = run(1.0e-3, 16)
        full_rest, full_sweeps, _ = run(0.0, 64)

        test.assertLess(early_sweeps, 16, f"Slack tendon should settle before the budget, got {early_sweeps} sweeps")
        test.assertEqual(full_sweeps, 64, "Zero tolerance should run the requested full sweep budget")
        np.testing.assert_allclose(early_rest, full_rest, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(np.sum(early_rest), np.sum(initial_rest), rtol=1.0e-6, atol=1.0e-6)


devices = ["cpu"]
if wp.is_cuda_available():
    devices.append("cuda:0")
cuda_devices = [device for device in devices if device.startswith("cuda")]

add_test(TestTendonCapstan, "capstan_example_collision_isolation", devices, test_capstan_example_collision_isolation)
add_test(TestTendonCapstan, "pinhole_slip_atwood", devices, test_pinhole_slip_atwood)
add_test(
    TestTendonCapstan,
    "frictional_pinhole_mu_controls_slip_and_locking",
    devices,
    test_frictional_pinhole_mu_controls_slip_and_locking,
)
add_test(TestTendonCapstan, "slack_pinhole_does_not_redistribute", devices, test_slack_pinhole_does_not_redistribute)
add_test(TestTendonCapstan, "dynamic_pulley_uses_angular_jacobian", devices, test_dynamic_pulley_uses_angular_jacobian)
add_test(
    TestTendonCapstan, "high_inertia_pulley_follows_atwood_law", devices, test_high_inertia_pulley_follows_atwood_law
)
add_test(
    TestTendonCapstan,
    "dynamic_capstan_mu_controls_pulley_rotation",
    devices,
    test_dynamic_capstan_mu_controls_pulley_rotation,
)
add_test(
    TestTendonCapstan,
    "kinematic_capstan_mu_controls_slip_and_locking",
    devices,
    test_kinematic_capstan_mu_controls_slip_and_locking,
)
add_test(
    TestTendonCapstan,
    "kinematic_capstan_hysteresis_matches_capstan_band",
    devices,
    test_kinematic_capstan_hysteresis_matches_capstan_band,
)
add_test(
    TestTendonCapstan,
    "pinhole_capstan_force_mode_uses_physical_compliance",
    devices,
    test_pinhole_capstan_force_mode_uses_physical_compliance,
)
add_test(
    TestTendonCapstan,
    "simple_cable_gravity_balances_mass_load",
    devices,
    test_simple_cable_gravity_balances_mass_load,
)
add_test(
    TestTendonCapstan,
    "simple_cable_gravity_tension_independent_of_relaxation",
    devices,
    test_simple_cable_gravity_tension_independent_of_relaxation,
)
add_test(TestTendonCapstan, "routed_damping_during_pull_and_slide", devices, test_routed_damping_during_pull_and_slide)
add_test(TestTendonCapstan, "translating_roller_damping", devices, test_translating_roller_damping)
add_test(
    TestTendonCapstan,
    "pretension_during_pinhole_translation",
    devices,
    test_pretension_during_pinhole_translation,
)
add_test(
    TestTendonCapstan,
    "damping_after_slack_takeup",
    devices,
    test_damping_after_slack_takeup,
)
add_test(
    TestTendonCapstan,
    "frictionless_pinhole_equalizes_damped_tension",
    devices,
    test_frictionless_pinhole_equalizes_damped_tension,
)
add_test(
    TestTendonCapstan,
    "tendon_damping_does_not_generate_compression",
    devices,
    test_tendon_damping_does_not_generate_compression,
)
add_test(
    TestTendonCapstan,
    "same_body_tendon_segment_reports_constitutive_tension",
    devices,
    test_same_body_tendon_segment_reports_constitutive_tension,
)
add_test(
    TestTendonCapstan,
    "same_body_rolling_route_matches_length_gradient",
    devices,
    test_same_body_rolling_route_matches_length_gradient,
)
add_test(
    TestTendonCapstan,
    "rolling_link_body_preserves_center_motion_jacobian",
    devices,
    test_rolling_link_body_preserves_center_motion_jacobian,
)
add_test(
    TestTendonCapstan,
    "force_driven_dynamic_route_updates_inside_solver",
    devices,
    test_force_driven_dynamic_route_updates_inside_solver,
)
add_test(
    TestTendonCapstan,
    "dynamic_route_activation_uses_accepted_pose",
    devices,
    test_dynamic_route_activation_uses_accepted_pose,
)
add_test(TestTendonCapstan, "dynamic_route_signed_arc_inventory", devices, test_dynamic_route_signed_arc_inventory)
add_test(TestTendonCapstan, "segment_observables", devices, test_segment_observables)
add_test(
    TestTendonCapstan, "dynamic_route_deactivation_signed_arc", devices, test_dynamic_route_deactivation_signed_arc
)
add_test(
    TestTendonCapstan,
    "fixed_negative_wrap_keeps_unsigned_reference",
    devices,
    test_fixed_negative_wrap_keeps_unsigned_reference,
)
add_test(TestTendonCapstan, "fixed_half_turn_material_reference", devices, test_fixed_half_turn_material_reference)
add_test(TestTendonCapstan, "fixed_roller_turns_capstan", devices, test_fixed_roller_turns_capstan)
add_test(TestTendonCapstan, "dynamic_roller_wind_release_reengage", devices, test_dynamic_roller_wind_release_reengage)
add_test(TestTendonCapstan, "dynamic_roller_winds_from_tangency", devices, test_dynamic_roller_winds_from_tangency)
add_test(TestTendonCapstan, "engagement_split_preserves_material", devices, test_engagement_split_preserves_material)
add_test(TestTendonCapstan, "dynamic_roller_first_step_across_pi", devices, test_dynamic_roller_first_step_across_pi)
add_test(TestTendonCapstan, "dynamic_roller_authored_long_arc", devices, test_dynamic_roller_authored_long_arc)
add_test(TestTendonCapstan, "fixed_roller_initial_long_arc", devices, test_fixed_roller_initial_long_arc)
add_test(TestTendonCapstan, "translated_roller_initial_wrap", devices, test_translated_roller_initial_wrap)
add_test(TestTendonCapstan, "translated_axis_aligned_wraps", devices, test_translated_axis_aligned_wraps)
add_test(TestTendonCapstan, "fixed_roller_wind_unwind", devices, test_fixed_roller_wind_unwind)
add_test(TestTendonCapstan, "circle_pair_tangents_match_geometry", devices, test_circle_pair_tangents_match_geometry)
add_test(
    TestTendonCapstan,
    "dynamic_route_recovers_from_zero_initial_bypass",
    devices,
    test_dynamic_route_recovers_from_zero_initial_bypass,
)
add_test(
    TestTendonCapstan,
    "missing_circle_tangent_preserves_history_and_reports",
    devices,
    test_missing_circle_tangent_preserves_history_and_reports,
)
add_test(TestTendonCapstan, "dynamic_route_overlapping_neighbors", devices, test_dynamic_route_overlapping_neighbors)
add_test(TestTendonCapstan, "dynamic_route_nonplanar_roundoff", devices, test_dynamic_route_nonplanar_roundoff)
add_test(
    TestTendonCapstan,
    "dynamic_route_accepts_short_spans_and_small_radii",
    devices,
    test_dynamic_route_accepts_short_spans_and_small_radii,
)
add_test(
    TestTendonCapstan,
    "dynamic_route_missing_bypass_preserves_state",
    devices,
    test_dynamic_route_missing_bypass_preserves_state,
)
add_test(
    TestTendonCapstan,
    "xpbd_tendon_diagnostics_match_final_pose",
    devices,
    test_xpbd_tendon_diagnostics_match_final_pose,
)
add_test(
    TestTendonCapstan, "xpbd_tendon_observables_after_rebound", devices, test_xpbd_tendon_observables_after_rebound
)
add_test(
    TestTendonCapstan,
    "dynamic_route_neighbor_matrix_conserves_material",
    devices,
    test_dynamic_route_neighbor_matrix_conserves_material,
)
add_test(
    TestTendonCapstan,
    "dynamic_route_initial_state_matches_geometry",
    devices,
    test_dynamic_route_initial_state_matches_geometry,
)
add_test(
    TestTendonCapstan,
    "inactive_dynamic_route_preserves_authored_rest_length",
    devices,
    test_inactive_dynamic_route_preserves_authored_rest_length,
)
add_test(
    TestTendonCapstan,
    "inactive_dynamic_route_preserves_mixed_rest_length",
    devices,
    test_inactive_dynamic_route_preserves_mixed_rest_length,
)
add_test(
    TestTendonCapstan,
    "xpbd_reset_restores_tendon_material_state",
    devices,
    test_xpbd_reset_restores_tendon_material_state,
)
add_test(
    TestTendonCapstan,
    "dynamic_route_uses_oriented_signed_distance",
    devices,
    test_dynamic_route_uses_oriented_signed_distance,
)
add_test(
    TestTendonCapstan,
    "dynamic_route_activation_tolerance_preserves_boundary_state",
    devices,
    test_dynamic_route_activation_tolerance_preserves_boundary_state,
)
add_test(
    TestTendonCapstan,
    "dynamic_route_requires_projection_on_bypass_span",
    devices,
    test_dynamic_route_requires_projection_on_bypass_span,
)
add_test(TestTendonCapstan, "fixed_route_state_is_preserved", devices, test_fixed_route_state_is_preserved)
add_test(TestTendonCapstan, "dynamic_route_cuda_graph_capture", cuda_devices, test_dynamic_route_cuda_graph_capture)
add_test(
    TestTendonCapstan,
    "loaded_dynamic_route_matches_fixed_route",
    devices,
    test_loaded_dynamic_route_matches_fixed_route,
)
add_test(
    TestTendonCapstan,
    "mujoco_switch_optional_middle_capstan_activates",
    devices,
    test_mujoco_switch_optional_middle_capstan_activates,
)
add_test(
    TestTendonCapstan,
    "mujoco_switch_preserves_active_route_segments",
    devices,
    test_mujoco_switch_preserves_active_route_segments,
)
add_test(
    TestTendonCapstan,
    "tendon_slip_uses_active_route_segments",
    devices,
    test_tendon_slip_uses_active_route_segments,
)
add_test(
    TestTendonCapstan,
    "signed_rolling_arc_resolves_small_rotations",
    devices,
    test_signed_rolling_arc_resolves_small_rotations,
)
add_test(
    TestTendonCapstan,
    "unloaded_motorized_pulley_does_not_drive_slider",
    devices,
    test_unloaded_motorized_pulley_does_not_drive_slider,
)
add_test(
    TestTendonCapstan,
    "frictionless_motorized_pulley_does_not_drive_slider",
    devices,
    test_frictionless_motorized_pulley_does_not_drive_slider,
)
add_test(
    TestTendonCapstan,
    "unloaded_motorized_pulley_preserves_rest",
    devices,
    test_unloaded_motorized_pulley_preserves_rest,
)
add_test(
    TestTendonCapstan,
    "motorized_pulley_updates_rest_in_first_step",
    devices,
    test_motorized_pulley_updates_rest_in_first_step,
)
add_test(
    TestTendonCapstan,
    "moving_rolling_route_conserves_material",
    devices,
    test_moving_rolling_route_conserves_material,
)
add_test(
    TestTendonCapstan,
    "kinematic_rolling_transfer_independent_of_iterations",
    devices,
    test_kinematic_rolling_transfer_independent_of_iterations,
)
add_test(
    TestTendonCapstan,
    "kinematic_rolling_transfer_independent_of_cone_sweeps",
    devices,
    test_kinematic_rolling_transfer_independent_of_cone_sweeps,
)
add_test(
    TestTendonCapstan,
    "frictionless_zero_span_equalizes_global_tension",
    devices,
    test_frictionless_zero_span_equalizes_global_tension,
)
add_test(
    TestTendonCapstan,
    "finite_friction_zero_span_respects_global_capstan_cone",
    devices,
    test_finite_friction_zero_span_respects_global_capstan_cone,
)
add_test(
    TestTendonCapstan,
    "stiff_pinhole_capstan_matches_euler_eytelwein",
    devices,
    test_stiff_pinhole_capstan_matches_euler_eytelwein,
)
add_test(
    TestTendonCapstan,
    "settle_tol_early_out_matches_full_sweeps",
    devices,
    test_settle_tol_early_out_matches_full_sweeps,
)
add_test(
    TestTendonCapstan,
    "slack_tendon_settles_without_chasing_vanishing_tension",
    devices,
    test_slack_tendon_settles_without_chasing_vanishing_tension,
)


add_test(
    TestTendonCapstan,
    "xpbd_spin_reaction_bounds_accumulated_impulse",
    devices,
    test_xpbd_spin_reaction_bounds_accumulated_impulse,
)
add_test(
    TestTendonCapstan,
    "xpbd_immovable_hard_span_does_not_accumulate_tension",
    devices,
    test_xpbd_immovable_hard_span_does_not_accumulate_tension,
)
add_test(
    TestTendonCapstan,
    "xpbd_zero_effective_mass_hard_spans_do_not_accumulate_tension",
    devices,
    test_xpbd_zero_effective_mass_hard_spans_do_not_accumulate_tension,
)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
