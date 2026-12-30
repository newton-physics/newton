# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import warp as wp

from newton.actuators import ActuatorControlBase, OutputSpace


@wp.kernel
def _cascade_kernel(
    positions: wp.array[float],
    velocities: wp.array[float],
    target_pos: wp.array[float],
    target_vel: wp.array[float],
    feedforward: wp.array[float],
    pos_indices: wp.array[wp.uint32],
    vel_indices: wp.array[wp.uint32],
    target_pos_indices: wp.array[wp.uint32],
    target_vel_indices: wp.array[wp.uint32],
    kp_pos: wp.array[float],
    kp_vel: wp.array[float],
    ki_vel: wp.array[float],
    integral_max: wp.array[float],
    integral: wp.array[float],
    dt: float,
    output: wp.array[float],
    next_integral: wp.array[float],
):
    i = wp.tid()
    tgt_vel_idx = target_vel_indices[i]
    v_cmd = target_vel[tgt_vel_idx] + kp_pos[i] * (target_pos[target_pos_indices[i]] - positions[pos_indices[i]])
    v_err = v_cmd - velocities[vel_indices[i]]
    v_integral = wp.clamp(integral[i] + v_err * dt, -integral_max[i], integral_max[i])
    ff = float(0.0)
    if feedforward:
        ff = feedforward[tgt_vel_idx]
    output[i] = ff + kp_vel[i] * v_err + ki_vel[i] * v_integral
    next_integral[i] = v_integral


class CustomCascadeControl(ActuatorControlBase):
    """Cascaded position and velocity loop of the vendor's servo controllers.

    Control law::

        v_cmd = target_vel + kp_pos * (target_pos - q)
        effort = feedforward + kp_vel * (v_cmd - v) + ki_vel * integral(v_cmd - v)

    The velocity loop integral is clamped to ``[-integral_max, integral_max]``.
    """

    @dataclass
    class State(ActuatorControlBase.State):
        """Velocity loop integral of the cascaded control."""

        integral: wp.array[float] | None = None
        """Integral of the velocity error [rad or m], shape ``(N,)``."""

        def reset(self, mask: wp.array[wp.bool] | None = None) -> None:
            if mask is None:
                self.integral.zero_()
                return
            if mask.dtype is not wp.bool or mask.ndim != 1 or len(mask) != len(self.integral):
                raise ValueError(f"Reset mask must be a Boolean array of length {len(self.integral)}")
            if mask.device != self.integral.device:
                raise ValueError(f"Reset mask must be on device {self.integral.device}")
            wp.launch(_masked_zero, dim=len(mask), inputs=[self.integral, mask], device=self.integral.device)

    SHARED_PARAMS: ClassVar[set[str]] = {"output_space"}

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        output_space = OutputSpace(args.get("output_space", OutputSpace.EFFORT))
        if output_space is not OutputSpace.EFFORT:
            raise ValueError("CustomCascadeControl outputs an effort only")
        resolved = {
            "kp_pos": args.get("kp_pos", 0.0),
            "kp_vel": args.get("kp_vel", 0.0),
            "ki_vel": args.get("ki_vel", 0.0),
            "integral_max": args.get("integral_max", math.inf),
        }
        for name, value in resolved.items():
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        return {"output_space": output_space, **resolved}

    def __init__(
        self,
        kp_pos: wp.array[float],
        kp_vel: wp.array[float],
        ki_vel: wp.array[float],
        integral_max: wp.array[float],
        *,
        output_space: OutputSpace = OutputSpace.EFFORT,
    ):
        """Initialize the cascaded control.

        Args:
            kp_pos: Position loop gains [1/s]. Shape ``(N,)``.
            kp_vel: Velocity loop proportional gains [N·s/m or N·m·s/rad]. Shape ``(N,)``.
            ki_vel: Velocity loop integral gains [N/m or N·m/rad]. Shape ``(N,)``.
            integral_max: Bounds of the velocity loop integral [m or rad]. Shape ``(N,)``.
            output_space: Must be EFFORT, the only output of this control.
        """
        if OutputSpace(output_space) is not OutputSpace.EFFORT:
            raise ValueError("CustomCascadeControl outputs an effort only")
        for name, array in (("kp_vel", kp_vel), ("ki_vel", ki_vel), ("integral_max", integral_max)):
            if array.shape != kp_pos.shape:
                raise ValueError(f"{name} shape {array.shape} must match kp_pos shape {kp_pos.shape}")
        self.kp_pos = kp_pos
        self.kp_vel = kp_vel
        self.ki_vel = ki_vel
        self.integral_max = integral_max
        self._next_integral: wp.array[float] | None = None
        self._requires_grad = False

    def finalize(self, device: wp.Device, num_actuators: int, requires_grad: bool = False) -> None:
        self._requires_grad = requires_grad
        self._next_integral = wp.zeros(num_actuators, dtype=float, device=device, requires_grad=requires_grad)

    def is_stateful(self) -> bool:
        return True

    def is_graphable(self) -> bool:
        return True

    def state(self, num_actuators: int, device: wp.Device) -> CustomCascadeControl.State:
        return CustomCascadeControl.State(
            integral=wp.zeros(num_actuators, dtype=float, device=device, requires_grad=self._requires_grad)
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
        state: CustomCascadeControl.State,
        dt: float,
        device: wp.Device | None = None,
        *,
        custom_inputs: dict[str, Any] | None = None,
    ) -> None:
        wp.launch(
            _cascade_kernel,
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
                self.kp_pos,
                self.kp_vel,
                self.ki_vel,
                self.integral_max,
                state.integral,
                dt,
            ],
            outputs=[output, self._next_integral],
            device=device,
        )

    def update_state(self, current_state: CustomCascadeControl.State, next_state: CustomCascadeControl.State) -> None:
        wp.copy(next_state.integral, self._next_integral)


@wp.kernel
def _masked_zero(data: wp.array[float], mask: wp.array[wp.bool]):
    i = wp.tid()
    if mask[i]:
        data[i] = 0.0
