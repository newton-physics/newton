# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import warp as wp

if TYPE_CHECKING:
    from ...sim.builder import ModelBuilder
    from ...sim.model import Model


def _row0(rows: wp.array2d[wp.uint32]) -> wp.array[wp.uint32]:
    """Return ``rows[0]``, also for ``(joints, 0)`` rows, which Warp cannot index."""
    if rows.shape[1] == 0:
        return wp.empty(0, dtype=rows.dtype, device=rows.device)
    return rows[0]


class TransmissionBase:
    """Maps between the joints an actuator drives and its one actuator coordinate.

    A transmission maps the state at the start of :meth:`Actuator.step()
    <newton.actuators.Actuator.step>`, after the optional sensor, and the
    effort at its end. First, :meth:`compute_state` maps the joint positions
    and velocities of the actuator
    (:attr:`Actuator.pos_indices <newton.actuators.Actuator.pos_indices>` and
    :attr:`Actuator.indices <newton.actuators.Actuator.indices>`), measured
    by the sensor if the actuator has one, onto one actuator position and
    velocity, e.g. the motor angle behind a gearbox or the mean finger
    position of a gripper. The control, clamps and motor all
    work with these actuator coordinates. With a sensor,
    :meth:`compute_velocity` also maps the simulated joint state onto the
    actuator velocity that the clamps and the motor read, e.g. the motor
    velocity for back-EMF. Last, :meth:`compute` maps the actuator effort
    onto the joints in
    :attr:`Actuator.effort_indices <newton.actuators.Actuator.effort_indices>`,
    by default the same DOFs.

    The maps must be consistent, so that the actuator effort times the
    actuator velocity equals the summed joint effort times joint velocity,
    unless the transmission models losses, which only reduce the joint
    effort. For example, with a gear ratio of 3, a joint at 0.1 rad is a
    motor at 0.3 rad, and a clamp limit of 2 N·m allows 6 N·m at the joint.

    Subclasses must override :meth:`resolve_arguments`, :meth:`compute_state`,
    :meth:`compute_velocity` and :meth:`compute`.
    """

    class Frequencies(NamedTuple):
        """Frequencies of the arrays a transmission reads and writes."""

        positions: Model.AttributeFrequency
        """Frequency of the positions :meth:`TransmissionBase.compute_state` reads."""
        velocities: Model.AttributeFrequency
        """Frequency of the velocities :meth:`TransmissionBase.compute_state` reads."""
        output: Model.AttributeFrequency
        """Frequency of the output :meth:`TransmissionBase.compute` writes."""

    SHARED_PARAMS: ClassVar[set[str]] = set()

    custom_state_inputs: tuple[str, ...] = ()
    """Names of the ``sim_state`` arrays :meth:`compute` needs to apply the effort, e.g. the body poses.

    :class:`~newton.actuators.Actuator` reads them from ``sim_state`` in
    every step, whatever its state attributes and feedback space, and
    passes them to :meth:`compute` as the keyword argument
    ``custom_state_inputs``, a dict keyed by name. They are indexed like
    the positions in :meth:`compute_state`.
    """

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Resolve user-provided arguments with defaults.

        With :meth:`~newton.ModelBuilder.add_actuator`, every parameter not
        in :attr:`SHARED_PARAMS` holds one value per joint, or one
        value for all of them, and is passed to the constructor as a
        ``(joints, N)`` array.

        Args:
            args: User-provided arguments.

        Returns:
            Complete arguments with defaults filled in.
        """
        raise NotImplementedError(f"{cls.__name__} must implement resolve_arguments")

    @classmethod
    def attribute_frequencies(cls) -> TransmissionBase.Frequencies:
        """Return the frequencies of the positions and velocities the transmission reads and of its output.

        Returns:
            The frequencies, per joint by default.
        """
        from ...sim.model import Model  # noqa: PLC0415

        frequency = Model.AttributeFrequency
        return cls.Frequencies(frequency.JOINT_COORD, frequency.JOINT_DOF, frequency.JOINT_DOF)

    @classmethod
    def _builder_index_frequencies(cls) -> tuple[Model.AttributeFrequency, Model.AttributeFrequency]:
        """Return the frequencies of the *index* and *pos_index* that ModelBuilder.add_actuator stores."""
        frequencies = cls.Frequencies(*cls.attribute_frequencies())
        return frequencies.velocities, frequencies.positions

    @classmethod
    def _resolve_builder_target(
        cls, builder: ModelBuilder, index: Any, pos_index: Any, args: dict[str, Any]
    ) -> tuple[Any, Any, dict[str, Any]]:
        """Return the *index*, *pos_index* and remaining parameters given to ModelBuilder.add_actuator."""
        return index, pos_index, args

    @classmethod
    def _resolve_builder_args(
        cls, args: dict[str, Any], joint_count: int
    ) -> tuple[dict[str, Any], dict[str, list[Any]]]:
        """Split the parameters given to ModelBuilder.add_actuator into shared and per-joint parameters."""
        resolved = cls.resolve_arguments(args)
        unrecognized = set(args) - set(resolved)
        if unrecognized:
            raise ValueError(
                f"add_actuator: {cls.__name__} got unknown parameter(s): {', '.join(sorted(unrecognized))}"
            )
        shared, per_joint = {}, {}
        for name, value in resolved.items():
            if name in cls.SHARED_PARAMS:
                shared[name] = value
                continue
            values = [value] * joint_count if np.ndim(value) == 0 else list(value)
            if len(values) != joint_count:
                raise ValueError(
                    f"add_actuator: {cls.__name__} '{name}' has {len(values)} value(s) for {joint_count} joint(s)"
                )
            per_joint[name] = values
        return shared, per_joint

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
        """Construct the transmission of a group of actuators at ModelBuilder.finalize.

        Args:
            builder: The builder.
            model: The model being finalized.
            indices: The *index* of each actuator that ModelBuilder.add_actuator stored.
            pos_indices: The *pos_index* of each actuator.
            args: The per-joint parameters of each actuator.
            shared: The shared parameters.
            device: Warp device.
            requires_grad: Whether the arrays need gradients.

        Returns:
            The transmission and the *indices* and *pos_indices* of the actuators.
        """
        arrays = {
            key: wp.array(
                np.asarray([actuator[key] for actuator in args], dtype=np.float32).T.copy(),
                dtype=wp.float32,
                device=device,
                requires_grad=requires_grad,
            )
            for key in (args[0] if args else ())
        }
        return cls(**arrays, **shared), indices, pos_indices

    def finalize(self, device: wp.Device, num_actuators: int, num_joints: int, requires_grad: bool = False) -> None:
        """Called by :class:`~newton.actuators.Actuator` after construction.

        Args:
            device: Warp device to use.
            num_actuators: Number of actuators.
            num_joints: Number of joints per actuator.
            requires_grad: Whether buffers the transmission allocates need gradients.
        """

    def compute(
        self,
        positions: wp.array[float],
        velocities: wp.array[float],
        pos_indices: wp.array2d[wp.uint32],
        dof_indices: wp.array2d[wp.uint32],
        forces: wp.array[float],
        computed_forces: wp.array[float],
        effort_indices: wp.array2d[wp.uint32],
        output: wp.array[float],
        computed_output: wp.array[float] | None,
        device: wp.Device | None = None,
    ) -> None:
        """Accumulate the mapped effort into the output arrays.

        Receives the state of the step, read from ``state_pos_attr`` and
        ``state_vel_attr`` of :class:`~newton.actuators.Actuator`, so a
        transmission whose ratios depend on the pose can evaluate them where
        the effort acts. The positions are the simulation's, even with a
        sensor. State it always needs, whatever those attributes, it declares
        in :attr:`custom_state_inputs`.

        Args:
            positions: Joint positions [m or rad], or ``None`` if the actuator
                reads none, e.g. with
                :attr:`FeedbackSpace.ACTUATOR <newton.actuators.FeedbackSpace.ACTUATOR>`.
            velocities: Joint velocities [m/s or rad/s], or ``None`` if the
                actuator reads none.
            pos_indices: Index of each joint of each actuator into
                *positions*, shape ``(joints, N)``.
            dof_indices: DOF of each joint of each actuator, shape
                ``(joints, N)``.
            forces: Applied effort of each actuator [N or N·m], shape ``(N,)``.
            computed_forces: Raw pre-clamp effort of each actuator [N or N·m],
                shape ``(N,)``.
            effort_indices: Output DOF of each joint of each actuator, shape
                ``(joints, N)``.
            output: DOF-indexed array receiving the mapped applied effort.
            computed_output: DOF-indexed array receiving the mapped raw effort,
                or ``None`` to skip it.
            device: Warp device for kernel launches.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement compute")

    def compute_state(
        self,
        positions: wp.array[float],
        velocities: wp.array[float],
        pos_indices: wp.array2d[wp.uint32],
        dof_indices: wp.array2d[wp.uint32],
        device: wp.Device | None = None,
    ) -> tuple[wp.array[float], wp.array[wp.uint32], wp.array[float], wp.array[wp.uint32]]:
        """Return the actuator position and velocity of each actuator.

        Args:
            positions: Joint positions [m or rad].
            velocities: Joint velocities [m/s or rad/s].
            pos_indices: Index of each joint of each actuator into
                *positions*, shape ``(joints, N)``.
            dof_indices: DOF of each joint of each actuator, shape
                ``(joints, N)``.
            device: Warp device for kernel launches.

        Returns:
            An array of actuator positions [m or rad], the index of each
            actuator into it, an array of actuator velocities [m/s or
            rad/s] and the index of each actuator into it; each index array
            has shape ``(N,)``.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement compute_state")

    def compute_velocity(
        self,
        positions: wp.array[float],
        velocities: wp.array[float],
        pos_indices: wp.array2d[wp.uint32],
        dof_indices: wp.array2d[wp.uint32],
        device: wp.Device | None = None,
    ) -> tuple[wp.array[float], wp.array[wp.uint32]]:
        """Return the actuator velocity of each actuator for the simulated joint state.

        Called only for actuators with a sensor, after :meth:`compute_state`
        in the same step, which then receives the measured joint state. The
        transmission must not write into the arrays :meth:`compute_state`
        returned, which the control reads afterwards.

        Args:
            positions: Joint positions [m or rad].
            velocities: Joint velocities [m/s or rad/s].
            pos_indices: Index of each joint of each actuator into
                *positions*, shape ``(joints, N)``.
            dof_indices: DOF of each joint of each actuator, shape
                ``(joints, N)``.
            device: Warp device for kernel launches.

        Returns:
            An array of actuator velocities [m/s or rad/s] and the index of
            each actuator into it, shape ``(N,)``.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement compute_velocity")
