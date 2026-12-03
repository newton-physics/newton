# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import warp as wp

if TYPE_CHECKING:
    from ...sim.model import Model
    from ...solvers.solver import SolverBase
    from ..actuator import Actuator


class CommandInterfaceBase:
    """Base class for actuator command interfaces.

    A command interface models how the commands reach the actuator, e.g. a
    communication delay. An :class:`~newton.actuators.Actuator` has at most
    one command interface.

    Subclasses must override :meth:`resolve_arguments` and :meth:`compute`.
    Stateful subclasses also override :meth:`is_stateful`, :meth:`state` and
    :meth:`update_state`.
    """

    @dataclass
    class State:
        """Base state for command interfaces."""

        def reset(self, mask: wp.array[wp.bool] | None = None) -> None:
            """Reset state to initial values.

            Args:
                mask: Boolean mask of length N. ``True`` entries are reset.
                    ``None`` resets all.
            """

    SHARED_PARAMS: ClassVar[set[str]] = set()

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Resolve user-provided arguments with defaults.

        Args:
            args: User-provided arguments.

        Returns:
            Complete arguments with defaults filled in. Return integer
            parameters as ``int`` and real parameters as ``float``:
            :meth:`~newton.ModelBuilder.finalize` stores a parameter as an
            ``int32`` array only when all its values are ``int``.
        """
        raise NotImplementedError(f"{cls.__name__} must implement resolve_arguments")

    def finalize(self, device: wp.Device, num_actuators: int, requires_grad: bool = False) -> None:
        """Called by :class:`~newton.actuators.Actuator` after construction.

        Args:
            device: Warp device to use.
            num_actuators: Number of actuators.
            requires_grad: Allocate output arrays with gradient support.
        """

    def bind(self, *, model: Model, solver: SolverBase, actuator: Actuator) -> None:
        """Prepare resources that need the finalized model, its solver or the owning actuator.

        Called by :meth:`Actuator.bind() <newton.actuators.Actuator.bind>` after
        the solver is constructed and before actuator states are allocated. The
        default does nothing. Override to retain runtime resources; write
        parameter arrays in place rather than reassigning them, so views held by
        the implicit effort mode stay valid. See :ref:`actuator-runtime-binding`.

        Args:
            model: Model that owns the actuator.
            solver: Solver constructed for that model.
            actuator: Actuator this component belongs to, e.g. for its index mappings.
        """

    def compute(
        self,
        target_pos: wp.array[float],
        target_vel: wp.array[float],
        feedforward: wp.array[float] | None,
        target_pos_indices: wp.array[wp.uint32],
        target_vel_indices: wp.array[wp.uint32],
        state: CommandInterfaceBase.State | None,
        dt: float | None = None,
    ) -> tuple[wp.array[float], wp.array[float], wp.array[float]]:
        """Return the transformed targets of each actuator.

        Actuator ``i`` reads ``target_pos[target_pos_indices[i]]``,
        ``target_vel[target_vel_indices[i]]`` and
        ``feedforward[target_vel_indices[i]]``.

        Args:
            target_pos: Target positions [m or rad].
            target_vel: Target velocities [m/s or rad/s].
            feedforward: Feedforward effort [N or N·m], or ``None``.
            target_pos_indices: Index of each actuator into *target_pos*.
            target_vel_indices: Index of each actuator into *target_vel* and
                *feedforward*.
            state: Command interface state (``None`` if stateless).
            dt: Timestep [s].

        Returns:
            Target positions, target velocities and feedforward, one entry
            per actuator, shape ``(N,)``; the feedforward is zero when
            *feedforward* is ``None``.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement compute")

    def is_stateful(self) -> bool:
        """Return True if this command interface maintains internal state."""
        return False

    def is_graphable(self) -> bool:
        """Return True if :meth:`compute` and :meth:`update_state` can be captured in a CUDA graph."""
        return True

    def state(self, num_actuators: int, device: wp.Device) -> CommandInterfaceBase.State | None:
        """Create and return a new state object, or None if stateless."""
        return None

    def update_state(
        self,
        target_pos: wp.array[float],
        target_vel: wp.array[float],
        feedforward: wp.array[float] | None,
        target_pos_indices: wp.array[wp.uint32],
        target_vel_indices: wp.array[wp.uint32],
        current_state: CommandInterfaceBase.State | None,
        next_state: CommandInterfaceBase.State | None,
    ) -> None:
        """Advance internal state after the actuator step.

        Receives the same targets as :meth:`compute`.

        Args:
            target_pos: Target positions [m or rad].
            target_vel: Target velocities [m/s or rad/s].
            feedforward: Feedforward effort [N or N·m], or ``None``.
            target_pos_indices: Index of each actuator into *target_pos*.
            target_vel_indices: Index of each actuator into *target_vel* and
                *feedforward*.
            current_state: Current command interface state.
            next_state: Next command interface state to write.
        """
