# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from .base import TransmissionBase

if TYPE_CHECKING:
    from ...sim.builder import ModelBuilder
    from ...sim.model import Model


@wp.func
def _site_world(
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body: wp.uint32,
    pose: wp.transform,
):
    """Return the site's world rotation and its offset from the body's center of mass."""
    body_pose = body_q[body]
    rot = wp.transform_get_rotation(body_pose) * wp.transform_get_rotation(pose)
    lever = wp.transform_vector(body_pose, wp.transform_get_translation(pose) - body_com[body])
    return rot, lever


@wp.kernel
def _transmission_site_kernel(
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    forces: wp.array[float],
    computed_forces: wp.array[float],
    pos_indices: wp.array2d[wp.uint32],
    effort_indices: wp.array2d[wp.uint32],
    pose: wp.array[wp.transform],
    gear: wp.array[wp.spatial_vector],
    output: wp.array[wp.spatial_vector],
    computed_output: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    rot, lever = _site_world(body_q, body_com, pos_indices[0, i], pose[i])
    g = gear[i]
    force = wp.quat_rotate(rot, wp.spatial_top(g))
    wrench = wp.spatial_vector(force, wp.quat_rotate(rot, wp.spatial_bottom(g)) + wp.cross(lever, force))
    body = effort_indices[0, i]
    wp.atomic_add(output, body, forces[i] * wrench)
    if computed_output:
        wp.atomic_add(computed_output, body, computed_forces[i] * wrench)


@wp.kernel
def _transmission_site_state_kernel(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    pos_indices: wp.array2d[wp.uint32],
    dof_indices: wp.array2d[wp.uint32],
    pose: wp.array[wp.transform],
    gear: wp.array[wp.spatial_vector],
    output_positions: wp.array[float],
    output_velocities: wp.array[float],
):
    i = wp.tid()
    if output_positions:
        output_positions[i] = 0.0
    if not body_qd:
        output_velocities[i] = 0.0
        return
    rot, lever = _site_world(body_q, body_com, pos_indices[0, i], pose[i])
    twist = body_qd[dof_indices[0, i]]
    angular = wp.spatial_bottom(twist)
    linear = wp.spatial_top(twist) + wp.cross(angular, lever)
    g = gear[i]
    output_velocities[i] = wp.dot(wp.spatial_top(g), wp.quat_rotate_inv(rot, linear)) + wp.dot(
        wp.spatial_bottom(g), wp.quat_rotate_inv(rot, angular)
    )


class TransmissionSite(TransmissionBase):
    """Transmission that applies the actuator effort as a wrench at a site on a body.

    Each actuator pushes one body at a site, a frame fixed to the body.
    Actuator ``i`` with effort :math:`u_i` applies the force and moment

    .. math::

        F = u_i \\, R \\, f_i, \\qquad T = u_i \\, R \\, \\tau_i

    at its site, where :math:`g_i = (f_i, \\tau_i)` is the ``gear`` of the
    actuator in the site frame and :math:`R` the current world rotation of
    the site. For example, an actuator that pushes along the site z axis and
    twists about it with a torque :math:`c` per unit effort has
    :math:`f_i = (0, 0, 1)` and :math:`\\tau_i = (0, 0, c)`. The body receives the wrench
    :math:`(F, T + r \\times F)` about its center of mass, where :math:`r` is
    the offset of the site from the center of mass, so the moment stays
    correct when the center of mass changes.

    The actuator position is 0 and the actuator velocity is
    :math:`\\dot s_i = f_i \\cdot v + \\tau_i \\cdot \\omega`, with the
    velocity :math:`v` of the site and the angular velocity :math:`\\omega` of
    the body in the site frame, so the transmission conserves power.

    The transmission reads and writes per-body arrays, indexed by the body
    indices the actuator gets as *indices*:

    - *body_q_attr*: body poses, ``wp.array[wp.transform]``, the body
      frame in the world frame, which :meth:`compute` reads from
      ``sim_state`` as a custom state input in every step.
    - *state_pos_attr*: the same body poses, which the transmission uses to
      map the body velocities onto the actuator velocity.
    - *state_vel_attr*: body velocities, ``wp.array[wp.spatial_vector]``,
      ``(linear, angular)`` in the world frame with the linear velocity of
      the center of mass.
    - *control_output_attr*: body wrenches, ``wp.array[wp.spatial_vector]``,
      ``(force, moment)`` in the world frame with the moment about the
      center of mass. The transmission adds to it, so the caller clears it.

    A sensor in front of this transmission must return the measured body
    state at the body indices, since the transmission also uses them to look
    up *body_com*.

    With Newton, pass :attr:`State.body_q <newton.State.body_q>` and
    :attr:`State.body_qd <newton.State.body_qd>`, re-pointed whenever the
    states swap, :attr:`Control.body_f <newton.Control.body_f>` as the
    control output (``control_output_attr="body_f"``), and
    :attr:`Model.body_com <newton.Model.body_com>` as *body_com*.
    :meth:`~newton.ModelBuilder.add_actuator` does this for a site, e.g.
    ``add_actuator(ActuatorControlPD, transmission=(TransmissionSite, {"site": "rotor", "gear": [0, 0, 1, 0, 0, 0.01]}))``.
    """

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        if "gear" not in args:
            raise ValueError("TransmissionSite requires gear")
        return {"gear": args["gear"]}

    def __init__(
        self,
        pose: wp.array[wp.transform],
        gear: wp.array[wp.spatial_vector],
        body_com: wp.array[wp.vec3],
        body_q_attr: str = "body_q",
    ):
        """Initialize a site transmission.

        Args:
            pose: Pose of each actuator's site in the frame of its body,
                shape ``(N,)``, e.g. the transform of a site from
                :meth:`~newton.ModelBuilder.add_site`.
            gear: Force and moment per unit actuator effort, ``(force,
                moment)`` in the site frame, shape ``(N,)``.
            body_com: Center of mass of every body in its body frame [m],
                e.g. :attr:`Model.body_com <newton.Model.body_com>`. The
                transmission keeps the reference, so it sees later changes.
            body_q_attr: Attribute on ``sim_state`` holding the body poses.

        Raises:
            ValueError: *pose* or *gear* is not a 1-D array of the right dtype.
        """
        for name, array, dtype in (("pose", pose, wp.transform), ("gear", gear, wp.spatial_vector)):
            if array.ndim != 1 or array.dtype != dtype:
                raise ValueError(f"{name} must be a 1-D array of {dtype.__name__}, got {array.ndim}-D {array.dtype}")
        self.pose = pose
        """Pose of each actuator's site in the frame of its body, shape ``(N,)``."""
        self.gear = gear
        """Force and moment per unit actuator effort in the site frame, shape ``(N,)``."""
        self.body_com = body_com
        """Center of mass of every body in its body frame [m]."""
        self.body_q_attr = body_q_attr
        """Attribute on ``sim_state`` holding the body poses."""
        self.custom_state_inputs = (body_q_attr,)

    @classmethod
    def attribute_frequencies(cls) -> TransmissionBase.Frequencies:
        from ...sim.model import Model  # noqa: PLC0415

        return cls.Frequencies(*(Model.AttributeFrequency.BODY,) * 3)

    @classmethod
    def _builder_index_frequencies(cls) -> tuple[Model.AttributeFrequency, Model.AttributeFrequency]:
        from ...sim.model import Model  # noqa: PLC0415

        return Model.AttributeFrequency.SHAPE, Model.AttributeFrequency.SHAPE

    @classmethod
    def _resolve_builder_target(
        cls, builder: ModelBuilder, index: Any, pos_index: Any, args: dict[str, Any]
    ) -> tuple[Any, Any, dict[str, Any]]:
        from ...geometry import ShapeFlags  # noqa: PLC0415

        name = cls.__name__
        if index is not None or pos_index is not None:
            raise ValueError(f"add_actuator: {name} takes its body from 'site'; omit index and pos_index")
        args = dict(args)
        site = args.pop("site", None)
        if site is None:
            raise ValueError(f"add_actuator: {name} requires 'site', a site index or label")
        if isinstance(site, str):
            matches = builder._find_label("shape_label", site, builder.shape_world, builder.current_world)
            if len(matches) != 1:
                problem = "unknown" if not matches else f"ambiguous ({len(matches)} shapes with this)"
                raise ValueError(f"add_actuator: {name} 'site' references {problem} label '{site}'")
            site = matches[0]
        if not 0 <= site < builder.shape_count or not builder.shape_flags[site] & ShapeFlags.SITE:
            raise ValueError(f"add_actuator: {name} 'site' {site} is not a site")
        if builder.shape_body[site] < 0:
            raise ValueError(f"add_actuator: site {site} is not attached to a body")
        return site, None, args

    @classmethod
    def _resolve_builder_args(
        cls, args: dict[str, Any], joint_count: int
    ) -> tuple[dict[str, Any], dict[str, list[Any]]]:
        resolved = cls.resolve_arguments(args)
        unrecognized = set(args) - set(resolved)
        if unrecognized:
            raise ValueError(
                f"add_actuator: {cls.__name__} got unknown parameter(s): {', '.join(sorted(unrecognized))}"
            )
        gear = tuple(float(v) for v in np.asarray(resolved.pop("gear"), dtype=np.float64).reshape(-1))
        if len(gear) != 6:
            raise ValueError(f"add_actuator: {cls.__name__} 'gear' has {len(gear)} values, expected 6")
        return resolved, {"gear": [gear]}

    @classmethod
    def _from_builder(
        cls,
        builder: ModelBuilder,
        model: Model,
        indices: list[Any],
        pos_indices: list[Any],
        args: list[dict[str, list[Any]]],
        shared: dict[str, Any],
        device: wp.Device,
        requires_grad: bool,
    ) -> tuple[TransmissionBase, list[Any], list[Any]]:
        bodies = [builder.shape_body[site] for site in indices]
        for site, body in zip(indices, bodies, strict=True):
            if body < 0:
                raise ValueError(f"{cls.__name__}: site {site} is not attached to a body")
        transmission = cls(
            pose=wp.array([builder.shape_transform[site] for site in indices], dtype=wp.transform, device=device),
            gear=wp.array(
                [actuator["gear"][0] for actuator in args],
                dtype=wp.spatial_vector,
                device=device,
                requires_grad=requires_grad,
            ),
            body_com=model.body_com,
            **shared,
        )
        return transmission, bodies, bodies

    def finalize(self, device: wp.Device, num_actuators: int, num_joints: int, requires_grad: bool = False) -> None:
        if num_joints != 1:
            raise ValueError(f"TransmissionSite takes one body per actuator, got {num_joints}")
        for name, array in (("pose", self.pose), ("gear", self.gear)):
            if array.shape[0] != num_actuators:
                raise ValueError(f"{name} shape {tuple(array.shape)} must be ({num_actuators},)")
        self._positions = wp.zeros(num_actuators, dtype=wp.float32, device=device, requires_grad=requires_grad)
        self._velocities = wp.zeros(num_actuators, dtype=wp.float32, device=device, requires_grad=requires_grad)
        self._motor_velocities = wp.zeros(num_actuators, dtype=wp.float32, device=device, requires_grad=requires_grad)
        self._indices = wp.array(np.arange(num_actuators, dtype=np.uint32), device=device)

    def compute(
        self,
        positions: wp.array[wp.transform] | None,
        velocities: wp.array[wp.spatial_vector] | None,
        pos_indices: wp.array2d[wp.uint32],
        dof_indices: wp.array2d[wp.uint32],
        forces: wp.array[float],
        computed_forces: wp.array[float],
        effort_indices: wp.array2d[wp.uint32],
        output: wp.array[wp.spatial_vector],
        computed_output: wp.array[wp.spatial_vector] | None,
        device: wp.Device | None = None,
        custom_state_inputs: dict[str, Any] | None = None,
    ) -> None:
        body_q = (custom_state_inputs or {}).get(self.body_q_attr)
        if body_q is None:
            raise ValueError(f"TransmissionSite reads the body poses; pass them in sim_state as {self.body_q_attr!r}")
        wp.launch(
            kernel=_transmission_site_kernel,
            dim=forces.shape[0],
            inputs=[
                body_q,
                self.body_com,
                forces,
                computed_forces,
                pos_indices,
                effort_indices,
                self.pose,
                self.gear,
            ],
            outputs=[output, computed_output],
            device=device,
        )

    def _launch_state(self, positions, velocities, pos_indices, dof_indices, out_positions, out_velocities, device):
        if positions is None and velocities is not None:
            raise ValueError("TransmissionSite maps the body velocities through the body poses; pass both")
        wp.launch(
            kernel=_transmission_site_state_kernel,
            dim=out_velocities.shape[0],
            inputs=[positions, velocities, self.body_com, pos_indices, dof_indices, self.pose, self.gear],
            outputs=[out_positions, out_velocities],
            device=device,
        )

    def compute_state(
        self,
        positions: wp.array[wp.transform],
        velocities: wp.array[wp.spatial_vector],
        pos_indices: wp.array2d[wp.uint32],
        dof_indices: wp.array2d[wp.uint32],
        device: wp.Device | None = None,
    ) -> tuple[wp.array[float], wp.array[wp.uint32], wp.array[float], wp.array[wp.uint32]]:
        out_positions, out_velocities = self._positions, self._velocities
        if self._positions.requires_grad:
            out_positions, out_velocities = wp.empty_like(out_positions), wp.empty_like(out_velocities)
        self._launch_state(positions, velocities, pos_indices, dof_indices, out_positions, out_velocities, device)
        return out_positions, self._indices, out_velocities, self._indices

    def compute_velocity(
        self,
        positions: wp.array[wp.transform],
        velocities: wp.array[wp.spatial_vector],
        pos_indices: wp.array2d[wp.uint32],
        dof_indices: wp.array2d[wp.uint32],
        device: wp.Device | None = None,
    ) -> tuple[wp.array[float], wp.array[wp.uint32]]:
        out_velocities = self._motor_velocities
        if out_velocities.requires_grad:
            out_velocities = wp.empty_like(out_velocities)
        self._launch_state(positions, velocities, pos_indices, dof_indices, None, out_velocities, device)
        return out_velocities, self._indices
