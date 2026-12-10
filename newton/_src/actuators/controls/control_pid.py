# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import warp as wp

from ..space import OutputSpace
from .base import (
    ActuatorControlBase,
    _const_effort_alias,
    _deprecated_const_effort,
    _masked_zero_1d,
    _resolve_deprecated_const_effort,
)


@wp.func
def _pid_evaluate_force(
    q: wp.float64,
    qd: wp.float64,
    target_q: wp.float64,
    target_qd: wp.float64,
    feedforward: wp.float64,
    params: wp.array2d[float],
    i: wp.int32,
) -> wp.float64:
    """PD force law over ``params[i] = [kp, kd, bias_eff]``, where
    ``bias_eff = bias + ki * integral`` is folded in per step by
    :meth:`ActuatorControlPID.prepare_implicit`.
    """
    kp = wp.float64(params[i, 0])
    kd = wp.float64(params[i, 1])
    bias_eff = wp.float64(params[i, 2])
    return bias_eff + feedforward + kp * (target_q - q) + kd * (target_qd - qd)


@wp.kernel(enable_backward=False)
def _pid_prepare_kernel(
    positions: wp.array[float],
    target_pos: wp.array[float],
    pos_indices: wp.array[wp.uint32],
    target_pos_indices: wp.array[wp.uint32],
    ki: wp.array[float],
    integral_max: wp.array[float],
    bias: wp.array[float],
    integral_prev: wp.array[float],
    dt: float,
    params: wp.array2d[float],
    next_integral: wp.array[float],
):
    """Advance the integral and fold ``ki*integral`` into the constant column.

    Uses the current-step error with anti-windup clamping.
    """
    i = wp.tid()
    e_q = target_pos[target_pos_indices[i]] - positions[pos_indices[i]]
    integral = wp.clamp(integral_prev[i] + e_q * dt, -integral_max[i], integral_max[i])
    bias_i = float(0.0)
    if bias:
        bias_i = bias[i]
    params[i, 2] = bias_i + ki[i] * integral
    next_integral[i] = integral


@wp.kernel
def _pid_effort_kernel(
    current_pos: wp.array[float],
    current_vel: wp.array[float],
    target_pos: wp.array[float],
    target_vel: wp.array[float],
    feedforward: wp.array[float],
    pos_indices: wp.array[wp.uint32],
    vel_indices: wp.array[wp.uint32],
    target_pos_indices: wp.array[wp.uint32],
    target_vel_indices: wp.array[wp.uint32],
    kp: wp.array[float],
    ki: wp.array[float],
    kd: wp.array[float],
    integral_max: wp.array[float],
    bias: wp.array[float],
    dt: float,
    current_integral: wp.array[float],
    efforts: wp.array[float],
    next_integral: wp.array[float],
):
    """effort = bias + feedforward + kp*(target_pos - current_pos) + ki*integral(target_pos - current_pos) + kd*(target_vel - current_vel)."""
    i = wp.tid()
    pos_idx = pos_indices[i]
    vel_idx = vel_indices[i]
    tgt_pos_idx = target_pos_indices[i]
    tgt_vel_idx = target_vel_indices[i]

    position_error = target_pos[tgt_pos_idx] - current_pos[pos_idx]
    velocity_error = target_vel[tgt_vel_idx] - current_vel[vel_idx]

    integral = current_integral[i] + position_error * dt
    integral = wp.clamp(integral, -integral_max[i], integral_max[i])

    bias_i = float(0.0)
    if bias:
        bias_i = bias[i]

    ff = float(0.0)
    if feedforward:
        ff = feedforward[tgt_vel_idx]

    effort = bias_i + ff + kp[i] * position_error + ki[i] * integral + kd[i] * velocity_error
    efforts[i] = effort
    next_integral[i] = integral


class ActuatorControlPID(ActuatorControlBase):
    """Stateful proportional-integral-derivative actuator control.

    Effort law::

        effort = bias + feedforward + kp * (target_pos - current_pos)
               + ki * integral(target_pos - current_pos) + kd * (target_vel - current_vel)

    Maintains an integral term with anti-windup clamping.

    Implicit actuation folds the integral term into a per-step constant (see
    :meth:`prepare_implicit`); the rest solves as :class:`ActuatorControlPD`.
    """

    @dataclass
    class State(ActuatorControlBase.State):
        """Integral state for the PID control."""

        integral: wp.array[float] | None = None
        """Accumulated integral of position error [m·s or rad·s], shape ``(N,)``."""

        def reset(self, mask: wp.array[wp.bool] | None = None) -> None:
            if mask is None:
                self.integral.zero_()
                return
            if mask.dtype is not wp.bool or mask.ndim != 1:
                raise ValueError("PID reset mask must be a one-dimensional Boolean array")
            if len(mask) != len(self.integral):
                raise ValueError(
                    f"PID reset mask length ({len(mask)}) must match integral length ({len(self.integral)})"
                )
            if mask.device != self.integral.device:
                raise ValueError(
                    f"PID reset mask device ({mask.device}) must match integral device ({self.integral.device})"
                )
            wp.launch(
                _masked_zero_1d,
                dim=len(mask),
                inputs=[self.integral, mask],
                device=self.integral.device,
            )

    SHARED_PARAMS: ClassVar[set[str]] = {"output_space"}

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        kp = args.get("kp", 0.0)
        if kp < 0:
            raise ValueError(f"kp must be non-negative, got {kp}")
        ki = args.get("ki", 0.0)
        if ki < 0:
            raise ValueError(f"ki must be non-negative, got {ki}")
        kd = args.get("kd", 0.0)
        if kd < 0:
            raise ValueError(f"kd must be non-negative, got {kd}")
        integral_max = args.get("integral_max", math.inf)
        if integral_max < 0:
            raise ValueError(f"integral_max must be non-negative, got {integral_max}")
        return {
            "output_space": OutputSpace(args.get("output_space", OutputSpace.EFFORT)),
            "kp": kp,
            "ki": ki,
            "kd": kd,
            "integral_max": integral_max,
            "bias": _resolve_deprecated_const_effort("ActuatorControlPID.resolve_arguments()", args),
        }

    def __init__(
        self,
        kp: wp.array[float],
        ki: wp.array[float],
        kd: wp.array[float],
        integral_max: wp.array[float],
        bias: wp.array[float] | None = None,
        *,
        output_space: OutputSpace = OutputSpace.EFFORT,
        const_effort: wp.array[float] | None = None,
    ):
        """Initialize the PID control.

        Args:
            kp: Proportional gains [N/m or N·m/rad]. Shape ``(N,)``.
            ki: Integral gains [N/(m·s) or N·m/(rad·s)]. Shape ``(N,)``.
            kd: Derivative gains [N·s/m or N·m·s/rad]. Shape ``(N,)``.
            integral_max: Anti-windup limits [m·s or rad·s]. Shape ``(N,)``.
            bias: Constant bias in the selected output units. Shape ``(N,)``. ``None`` to skip.
            output_space: EFFORT or DUTY. Gains and feedforward must produce
                these units; DUTY gains use duty in place of N or N·m above.
            const_effort: Deprecated in Newton 1.9; use ``bias`` instead.
        """
        bias = _deprecated_const_effort("ActuatorControlPID()", bias, const_effort)
        if kp.shape != ki.shape:
            raise ValueError(f"kp shape {kp.shape} must match ki shape {ki.shape}")
        if kp.shape != kd.shape:
            raise ValueError(f"kp shape {kp.shape} must match kd shape {kd.shape}")
        if kp.shape != integral_max.shape:
            raise ValueError(f"kp shape {kp.shape} must match integral_max shape {integral_max.shape}")
        if bias is not None and bias.shape != kp.shape:
            raise ValueError(f"bias shape {bias.shape} must match kp shape {kp.shape}")
        self.output_space = OutputSpace(output_space)
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_max = integral_max
        self.bias = bias
        """Constant bias in the selected output units, shape ``(N,)``, or ``None``."""
        self._next_integral: wp.array[float] | None = None
        self._requires_grad = False
        self._param_pack: wp.array2d[float] | None = None

    def finalize(self, device: wp.Device, num_actuators: int, requires_grad: bool = False) -> None:
        self._requires_grad = requires_grad
        self._next_integral = wp.zeros(num_actuators, dtype=wp.float32, device=device, requires_grad=requires_grad)

    def is_stateful(self) -> bool:
        return True

    def is_graphable(self) -> bool:
        return True

    evaluate_force = _pid_evaluate_force

    const_effort = _const_effort_alias

    def bind_params(self) -> wp.array2d[float]:
        # Same pack every time; a new one would also strand prepare_implicit().
        if self._param_pack is not None:
            return self._param_pack
        pack = wp.zeros(
            (len(self.kp), 3),
            dtype=float,
            device=self.kp.device,
            requires_grad=self.kp.requires_grad,
        )
        pack[:, 0].assign(self.kp)
        pack[:, 1].assign(self.kd)
        self.kp = pack[:, 0]
        self.kd = pack[:, 1]
        self._param_pack = pack
        return pack

    def prepare_implicit(
        self,
        positions: wp.array[float],
        velocities: wp.array[float],
        target_pos: wp.array[float],
        target_vel: wp.array[float],
        pos_indices: wp.array[wp.uint32],
        vel_indices: wp.array[wp.uint32],
        target_pos_indices: wp.array[wp.uint32],
        target_vel_indices: wp.array[wp.uint32],
        control_state: ActuatorControlPID.State | None,
        dt: float,
        inv_mass: wp.array[float] | None = None,
        device: wp.Device | None = None,
        *,
        custom_inputs: dict[str, Any] | None = None,
    ) -> None:
        """Fold ``ki*integral`` into the pack's constant column.

        Advances the integral with the current-step error and anti-windup
        clamping. The implicit solve then holds that contribution constant.
        """
        if control_state is None:
            raise RuntimeError("Implicit ActuatorControlPID requires control state (integral)")
        wp.launch(
            _pid_prepare_kernel,
            dim=len(self._next_integral),
            inputs=[
                positions,
                target_pos,
                pos_indices,
                target_pos_indices,
                self.ki,
                self.integral_max,
                self.bias,
                control_state.integral,
                float(dt),
            ],
            outputs=[self._param_pack, self._next_integral],
            device=device or self.kp.device,
        )

    def state(self, num_actuators: int, device: wp.Device) -> ActuatorControlPID.State:
        return ActuatorControlPID.State(
            integral=wp.zeros(num_actuators, dtype=wp.float32, device=device, requires_grad=self._requires_grad),
        )

    def compute(
        self,
        positions: wp.array[float],
        velocities: wp.array[float],
        target_pos: wp.array[float],
        target_vel: wp.array[float],
        feedforward: wp.array[float] | None,
        pos_indices: wp.array[wp.uint32],
        vel_indices: wp.array[wp.uint32],
        target_pos_indices: wp.array[wp.uint32],
        target_vel_indices: wp.array[wp.uint32],
        output: wp.array[float],
        state: ActuatorControlPID.State,
        dt: float,
        device: wp.Device | None = None,
        *,
        custom_inputs: dict[str, Any] | None = None,
    ) -> None:
        wp.launch(
            kernel=_pid_effort_kernel,
            dim=len(output),
            inputs=[
                positions,
                velocities,
                target_pos,
                target_vel,
                feedforward,
                pos_indices,
                vel_indices,
                target_pos_indices,
                target_vel_indices,
                self.kp,
                self.ki,
                self.kd,
                self.integral_max,
                self.bias,
                dt,
                state.integral,
            ],
            outputs=[output, self._next_integral],
            device=device,
        )

    def update_state(
        self,
        current_state: ActuatorControlPID.State,
        next_state: ActuatorControlPID.State,
    ) -> None:
        wp.copy(next_state.integral, self._next_integral)
