# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shirt pattern, work surface and contact model for the bimanual folding example."""

import hashlib
from dataclasses import dataclass

import numpy as np
import warp as wp
from pxr import Usd

import newton
import newton.examples


@dataclass
class TabletopShirt:
    """Tabletop positions and material landmarks indexed by the original USD vertex IDs."""

    positions: np.ndarray
    upper_panel: np.ndarray
    side_seam: np.ndarray  # Material contour between the two sides in the laid-out pose.
    collar_rim: np.ndarray
    hem_rim: np.ndarray
    cuff_rims: tuple[np.ndarray, np.ndarray]


def add_shirt_and_table(builder, scale=0.5):
    """Place the Franka garment on a level table, at a uniform fraction of its authored size."""
    stage = Usd.Stage.Open(newton.examples.get_asset("unisex_shirt.usd"))
    mesh = newton.usd.get_mesh(stage.GetPrimAtPath("/root/shirt"))
    points = np.asarray(mesh.vertices, dtype="<f4")
    indices = np.asarray(mesh.indices, dtype="<i4")
    source_hash = hashlib.sha256(points.tobytes() + indices.tobytes()).hexdigest()
    with np.load(newton.examples.get_asset("unisex_shirt_tabletop.npz")) as placement:
        if source_hash != placement["source_hash"].item():
            raise ValueError(
                "The tabletop pose and landmarks require the original unisex shirt point and triangle order."
            )
        # The preparation laid out the two sides of the original connected
        # surface using their intrinsic triangle metrics, then let every vertex
        # settle under gravity against the table and the other ply. Only the
        # front-down initial pose and material labels come from that checkpoint.
        shirt = TabletopShirt(
            positions=placement["positions"] * (scale / 0.5),
            upper_panel=placement["upper_panel"],
            side_seam=placement["side_seam"],
            collar_rim=placement["collar_rim"],
            hem_rim=placement["hem_rim"],
            cuff_rims=(placement["left_cuff"], placement["right_cuff"]),
        )
        colors = np.where(placement["upper_face"][:, None], (0.16, 0.53, 0.57), (0.12, 0.42, 0.47))
    first_particle = builder.particle_count
    first_edge = builder.edge_count
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=0.01 * scale,  # Authored in centimeters, simulation runs in meters.
        vel=wp.vec3(0.0),
        vertices=points,
        indices=indices,
        density=0.18,
        tri_ke=320.0,
        tri_ka=320.0,
        tri_kd=0.002,
        edge_ke=0.0014,
        edge_kd=0.0002,
        particle_radius=0.0012,
        color=colors,
        label="T-shirt",
    )
    # Like the Franka example, the shirt has no preferred bending angle.
    builder.edge_rest_angle[first_edge:] = [0.0] * (builder.edge_count - first_edge)
    builder.particle_q[first_particle:] = shirt.positions.tolist()
    cfg = newton.ModelBuilder.ShapeConfig(ke=3.0e3, kd=0.01, mu=0.38, margin=0.0)
    builder.add_shape_box(
        body=-1,
        xform=wp.transform((0.0, 0.0, -0.10), wp.quat_identity()),
        hx=0.40,
        hy=0.40,
        hz=0.10,
        cfg=cfg,
        color=(0.49, 0.43, 0.35),
        label="table",
    )
    return shirt


def create_cloth_solver(model):
    """Solve both articulated arms and the shirt with the same contact forces."""
    model.soft_contact_ke = 2.0e3
    model.soft_contact_kd = 0.01
    model.soft_contact_mu = 0.60
    # The stock fingertip can enter a triangle while all three vertices
    # are outside particle contact range. Include edge and face contacts.
    pipeline = newton.CollisionPipeline(
        model,
        enable_rigid_soft_full_surface_contact=True,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        soft_contact_gap=0.0015,
        soft_contact_max=32 * model.particle_count,
        max_triangle_pairs=131072,
    )
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(
        model,
        iterations=8,
        particle_adaptive_initialization=True,
        particle_self_contact_relative_truncation=True,
        rigid_body_contact_buffer_size=4096,
        # The folded garment can put more than 5,000 face and edge
        # candidates on one stock finger during the final squeeze.
        rigid_body_particle_contact_buffer_size=8192,
        # At full rack pressure a linear contact spring lets the metal
        # cross the fabric midsurface even with an active face witness.
        # Increase resistance as the signed separation approaches zero.
        rigid_soft_contact_use_log_barrier=True,
        friction_epsilon=0.002,
        particle_enable_self_contact=True,
        # A one-ring neighbor can cross a disjoint face along tightly
        # curved cuffs and underarms. Keep these pairs in self-contact.
        particle_topological_contact_filter_threshold=0,
        particle_self_contact_margin=0.0008,
        particle_self_contact_gap=0.0008,
        collision_frequency_type={
            newton.solvers.SolverBase.CollisionSlot.SOFT_SELF_CONTACT: newton.solvers.SolverBase.CollisionFrequencyType.PRE_INIT,
        },
    )
    return solver, pipeline, contacts
