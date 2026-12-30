# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, ClassVar

import warp as wp

from ..space import OutputSpace


@wp.kernel
def _pass_duty_slope_kernel(
    src_duty: wp.array[float],
    dst_duty: wp.array[float],
    src_slope: wp.array[float],
    dst_slope: wp.array[float],
):
    i = wp.tid()
    slope = float(0.0)
    if dst_duty[i] == src_duty[i]:
        slope = src_slope[i]
    dst_slope[i] = slope


class ClampingBase:
    """Base class for actuator output effort clamping.

    Clamping stages are stacked on top of a control to constrain
    actuator output effort — symmetric limits, velocity-dependent
    saturation, position-dependent curves, etc.  They read from a
    source effort buffer and write bounded values to a destination buffer.
    Each clamp declares its input space. DUTY clamps run before an explicit
    motor model; EFFORT clamps model limits without a motor. An actuator
    rejects clamps whose space differs from the control output.

    **Validation contract:**  :meth:`resolve_arguments` validates scalar
    parameter values before they are batched into Warp arrays.
    ``__init__`` receives pre-built arrays and validates shapes only —
    reading back array contents would force a synchronous device-to-host
    copy on every construction.
    """

    input_space: OutputSpace = OutputSpace.EFFORT
    """Space accepted by this clamp. Physical effort clamps keep the default."""

    SHARED_PARAMS: ClassVar[set[str]] = set()

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Resolve user-provided arguments with defaults.

        Args:
            args: User-provided arguments.

        Returns:
            Complete arguments with defaults filled in.
        """
        raise NotImplementedError(f"{cls.__name__} must implement resolve_arguments")

    def finalize(self, device: wp.Device, num_actuators: int) -> None:
        """Called by :class:`~newton.actuators.Actuator` after construction to set up device-specific resources.

        Override in subclasses that need to move arrays to a specific device.

        Args:
            device: Warp device to use.
            num_actuators: Number of actuators this clamping manages.
        """

    evaluate_clamp: ClassVar[wp.Function | None] = None
    """``@wp.func`` bounding effort inside the implicit solve, at the predicted
    end-of-step state. ``None`` means the clamp has no implicit form::

        evaluate_clamp(value, q, qd, params: wp.array2d[float], i: int, base: int) -> wp.float64

    ``params[i, base:]`` holds this clamp's parameters; see :meth:`bind_params`.

    Clamps apply in list order, innermost first. Order matters only when a
    clamp's feasible interval excludes zero, which :class:`ClampingEffortSpeed` can
    do above its velocity limit.
    """

    def param_width(self) -> int:
        """Columns this clamp occupies in the packed parameter array."""
        return 0

    def bind_params(self, block: wp.array2d[float]) -> None:
        """Fill *block* with this clamp's parameters and wire attributes to it.

        ``block`` is this clamp's ``(N, param_width())`` slice of the effort
        mode's packed array. Re-pointing the user-facing arrays (e.g.
        ``clamp.max_effort``) at its columns keeps later writes visible to the
        solve kernel.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support implicit actuation")

    def modify_forces(
        self,
        src_forces: wp.array[float],
        dst_forces: wp.array[float],
        positions: wp.array[float],
        velocities: wp.array[float],
        pos_indices: wp.array[wp.uint32],
        vel_indices: wp.array[wp.uint32],
        device: wp.Device | None = None,
        *,
        supply_voltage: wp.array[float] | None = None,
    ) -> None:
        """Read effort from *src*, apply clamping, write to *dst*.

        When src and dst are the same array, this is an in-place update.
        The Actuator uses different arrays for the first clamping
        (to preserve the raw control output) and the same array
        for subsequent clampings.

        Args:
            src_forces: Input effort buffer [N or N·m] to read. Shape ``(N,)``.
            dst_forces: Output effort buffer [N or N·m] to write. Shape ``(N,)``.
            positions: Actuator positions [m or rad], measured by the
                sensor if the actuator has one, see
                :meth:`TransmissionBase.compute_state <newton.actuators.TransmissionBase.compute_state>`.
            velocities: Actuator velocities [m/s or rad/s] of the simulated
                joints, see
                :meth:`TransmissionBase.compute_velocity <newton.actuators.TransmissionBase.compute_velocity>`.
            pos_indices: Index of each actuator into *positions*.
            vel_indices: Index of each actuator into *velocities*.
            device: Warp device for kernel launches.
            supply_voltage: Supply voltage [V], shape (N,), passed to DUTY clamps
                when the actuator has a motor.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement modify_forces")

    def modify_duty_slope(
        self,
        src_duty: wp.array[float],
        dst_duty: wp.array[float],
        src_slope: wp.array[float],
        dst_slope: wp.array[float],
        supply_voltage: wp.array[float],
        velocities: wp.array[float],
        vel_indices: wp.array[wp.uint32],
        device: wp.Device | None = None,
    ) -> None:
        """Write the derivative of the clamped duty over the supply voltage to *dst_slope*.

        Called for DUTY clamps by :class:`~newton.actuators.ActuatorSystem` after
        :meth:`modify_forces` wrote *dst_duty* from *src_duty* at *supply_voltage*.
        The motor reports its supply current slope from it. The default suits a
        clamp whose bounds do not depend on the supply voltage: the slope passes
        through where the duty is unchanged and is zero where the clamp acts.
        Override it for bounds that depend on the supply voltage.

        Args:
            src_duty: Duty before this clamp, shape ``(N,)``.
            dst_duty: Duty after this clamp, shape ``(N,)``.
            src_slope: Derivative of *src_duty* over the supply voltage [1/V], shape ``(N,)``.
            dst_slope: Derivative of *dst_duty* over the supply voltage [1/V], shape ``(N,)``.
            supply_voltage: Supply voltage [V], shape ``(N,)``.
            velocities: Actuator velocities [m/s or rad/s], as for :meth:`modify_forces`.
            vel_indices: Index of each actuator into *velocities*.
            device: Warp device for kernel launches.
        """
        wp.launch(
            _pass_duty_slope_kernel,
            dim=len(src_duty),
            inputs=[src_duty, dst_duty, src_slope],
            outputs=[dst_slope],
            device=device,
        )
