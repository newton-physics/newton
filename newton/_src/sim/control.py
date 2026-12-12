# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

if TYPE_CHECKING:
    from .model import Model


class Control:
    """Time-varying control data for a :class:`Model`.

    Carries joint torques, control inputs, muscle activations, and tri/tet
    activation forces. Create via :func:`newton.Model.control()`.

    Position and velocity targets live on :attr:`joint_target_q` and
    :attr:`joint_target_qd`, matching the coordinate layout of
    :attr:`State.joint_q` and DOF layout of :attr:`State.joint_qd`, respectively.
    """

    def __init__(self):
        self.joint_f: wp.array | None = None
        """
        Array of generalized joint forces [N or N·m, depending on joint type] with shape ``(joint_dof_count,)``
        and type ``float``.

        The degrees of freedom for FREE, DISTANCE, and ROD joints are included in this array and have the same
        convention as the :attr:`body_f` array where the 6D wrench is defined as
        ``(f_x, f_y, f_z, t_x, t_y, t_z)``, where ``f_x``, ``f_y``, and ``f_z`` are the components
        of the force vector (linear) [N] and ``t_x``, ``t_y``, and ``t_z`` are the
        components of the torque vector (angular) [N·m]. For FREE, DISTANCE, and ROD joints, the wrench is applied in world
        frame with the child body's center of mass (COM) as reference point.
        """
        self.body_f: wp.array | None = None
        """External rigid body wrenches [N, N·m], shape ``(body_count,)``, dtype :class:`spatial_vector`.

        First three entries: linear force [N] in world frame applied at the body's center of mass (COM).
        Last three: torque (moment) [N·m] in world frame. Solvers read it and never write it, so a wrench
        written once is applied in every step until the caller clears it.
        """
        self.joint_target_q: wp.array | None = None
        """Joint position targets [m or rad, with unit quaternions for rotations
        of ball and free joints], shape ``(joint_coord_count,)``.
        Matches :attr:`State.joint_q`; index via :attr:`Model.joint_target_q_start`.
        """

        self.joint_target_qd: wp.array | None = None
        """Joint velocity targets [m/s or rad/s], shape ``(joint_dof_count,)``.
        Matches :attr:`~newton.State.joint_qd`.
        """

        self.particle_target_q: wp.array[wp.vec3] | None = None
        """Kinematic particle position targets [m], world frame, shape ``(particle_count,)``.

        Matches :attr:`~newton.State.particle_q`. Read only for particles flagged
        ``ParticleFlags.ACTIVE | ParticleFlags.KINEMATIC``; other entries are ignored.
        The target is the end-of-step position of the current ``solver.step()`` call.
        If this array is ``None`` or no Control is passed, kinematic particles hold their ``state_in`` position with zero velocity.

        .. experimental::

            ``Control.particle_target_q`` is experimental; see
            :attr:`ParticleFlags.KINEMATIC <newton.ParticleFlags.KINEMATIC>`.
        """

        self.joint_act: wp.array | None = None
        """Per-DOF feedforward actuation input, shape ``(joint_dof_count,)``, type ``float`` (optional).

        This is an additive feedforward term used by actuators (e.g. :class:`ActuatorPD`) in their control law
        before PD/PID correction is applied.
        """

        self.tri_activations: wp.array | None = None
        """Array of triangle element activations [dimensionless] with shape ``(tri_count,)`` and type ``float``."""

        self.tet_activations: wp.array | None = None
        """Array of tetrahedral element activations [dimensionless] with shape ``(tet_count,)`` and type ``float``."""

        self.muscle_activations: wp.array | None = None
        """
        Array of muscle activations [dimensionless, 0 to 1] with shape ``(muscle_count,)`` and type ``float``.

        .. deprecated:: 1.9
            Legacy muscles are deprecated; see :meth:`newton.ModelBuilder.add_muscle`.
        """

        self._attribute_frequency: dict[str, Model.AttributeFrequency | str] = {}

    def get_attribute_frequency(self, name: str) -> Model.AttributeFrequency | str:
        """
        Get the frequency of an attribute.

        Args:
            name: Name of the attribute.

        Returns:
            The frequency of the attribute.
                Either a Model.AttributeFrequency enum value or a string for custom frequencies.

        Raises:
            KeyError: If the attribute frequency is not known, e.g. on a
                Control that was not created by :meth:`Model.control() <newton.Model.control>`.
        """
        if name not in self._attribute_frequency:
            raise KeyError(f"Attribute frequency of '{name}' is not known")
        return self._attribute_frequency[name]

    def clear(self, model: Model | None = None) -> None:
        """Reset all control inputs to zero, except the position targets below.

        This includes the per-actuator targets and feedforward
        (``actuator_target_pos``, ``actuator_target_vel`` and
        ``actuator_feedforward``) of actuators with a transmission, and the
        per-actuator positions and velocities (``actuator_pos`` and
        ``actuator_vel``) of actuators with
        :attr:`FeedbackSpace.ACTUATOR <newton.actuators.FeedbackSpace.ACTUATOR>`.

        ``joint_target_q`` is special: zeroing it corrupts
        FREE/BALL/DISTANCE quaternion slots (``(0,0,0,0)`` is not a valid
        rotation). Pass ``model`` to restore it from ``model.joint_target_q``
        instead. Without ``model`` it falls back to the legacy zero-fill.

        ``particle_target_q`` is never zeroed, since that would drive kinematic
        particles to the origin. Pass ``model`` to restore it from
        ``model.particle_q``; without ``model`` it is left unchanged.

        Args:
            model: Optional source :class:`Model` whose ``joint_target_q`` and
                ``particle_q`` seed this Control. Required for models with
                FREE/BALL/DISTANCE joints.
        """

        if self.joint_f is not None:
            self.joint_f.zero_()
        if self.body_f is not None:
            self.body_f.zero_()
        if self.tri_activations is not None:
            self.tri_activations.zero_()
        if self.tet_activations is not None:
            self.tet_activations.zero_()
        if self.muscle_activations is not None:
            self.muscle_activations.zero_()
        if self.joint_target_q is not None:
            if model is not None and model.joint_target_q is not None:
                wp.copy(self.joint_target_q, model.joint_target_q)
            else:
                self.joint_target_q.zero_()
        if self.joint_target_qd is not None:
            self.joint_target_qd.zero_()
        if self.joint_act is not None:
            self.joint_act.zero_()
        for name in (
            "actuator_target_pos",
            "actuator_target_vel",
            "actuator_feedforward",
            "actuator_pos",
            "actuator_vel",
        ):
            array = getattr(self, name, None)
            if isinstance(array, wp.array):
                array.zero_()
        if self.particle_target_q is not None and model is not None and model.particle_q is not None:
            wp.copy(self.particle_target_q, model.particle_q)
        self._clear_namespaced_arrays()

    def _clear_namespaced_arrays(self) -> None:
        """Clear all wp.array attributes in namespaced containers (e.g., control.mujoco.ctrl)."""
        from .model import Model  # noqa: PLC0415

        for attr in self.__dict__.values():
            if isinstance(attr, Model.AttributeNamespace):
                for value in attr.__dict__.values():
                    if isinstance(value, wp.array):
                        value.zero_()
