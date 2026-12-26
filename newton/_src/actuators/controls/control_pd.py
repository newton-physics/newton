# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, ClassVar

import warp as wp

from ..space import OutputSpace
from .base import ActuatorControlBase, _const_effort_alias, _deprecated_const_effort, _resolve_deprecated_const_effort


@wp.func
def _pd_evaluate_force(
    q: wp.float64,
    qd: wp.float64,
    target_q: wp.float64,
    target_qd: wp.float64,
    feedforward: wp.float64,
    params: wp.array2d[float],
    i: wp.int32,
) -> wp.float64:
    """Uniform force entry point for the implicit solver (params = [kp, kd, bias])."""
    kp = wp.float64(params[i, 0])
    kd = wp.float64(params[i, 1])
    bias = wp.float64(params[i, 2])
    return bias + feedforward + kp * (target_q - q) + kd * (target_qd - qd)


@wp.kernel
def _pd_effort_kernel(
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
    kd: wp.array[float],
    bias: wp.array[float],
    efforts: wp.array[float],
):
    """effort = bias + feedforward + kp*(target_pos - current_pos) + kd*(target_vel - current_vel)."""
    i = wp.tid()
    pos_idx = pos_indices[i]
    vel_idx = vel_indices[i]
    tgt_pos_idx = target_pos_indices[i]
    tgt_vel_idx = target_vel_indices[i]

    position_error = target_pos[tgt_pos_idx] - current_pos[pos_idx]
    velocity_error = target_vel[tgt_vel_idx] - current_vel[vel_idx]

    bias_i = float(0.0)
    if bias:
        bias_i = bias[i]

    ff = float(0.0)
    if feedforward:
        ff = feedforward[tgt_vel_idx]

    effort = bias_i + ff + kp[i] * position_error + kd[i] * velocity_error
    efforts[i] = effort


class ActuatorControlPD(ActuatorControlBase):
    """Stateless proportional-derivative actuator control.

    Effort law::

        effort = bias + feedforward + kp * (target_pos - current_pos) + kd * (target_vel - current_vel)
    """

    SHARED_PARAMS: ClassVar[set[str]] = {"output_space"}

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        kp = args.get("kp", 0.0)
        if kp < 0:
            raise ValueError(f"kp must be non-negative, got {kp}")
        kd = args.get("kd", 0.0)
        if kd < 0:
            raise ValueError(f"kd must be non-negative, got {kd}")
        return {
            "kp": kp,
            "kd": kd,
            "bias": _resolve_deprecated_const_effort("ActuatorControlPD.resolve_arguments()", args),
            "output_space": OutputSpace(args.get("output_space", OutputSpace.EFFORT)),
        }

    def __init__(
        self,
        kp: wp.array[float],
        kd: wp.array[float],
        bias: wp.array[float] | None = None,
        *,
        output_space: OutputSpace = OutputSpace.EFFORT,
        const_effort: wp.array[float] | None = None,
    ):
        """Initialize the PD control.

        Args:
            kp: Proportional gains [N/m or N·m/rad]. Shape ``(N,)``.
            kd: Derivative gains [N·s/m or N·m·s/rad]. Shape ``(N,)``.
            bias: Constant bias in the selected output units. Shape ``(N,)``. ``None`` to skip.
            output_space: EFFORT or DUTY. Gains and feedforward must produce
                these units; DUTY gains use duty in place of N or N·m above.
            const_effort: Deprecated in Newton 1.9; use ``bias`` instead.
        """
        bias = _deprecated_const_effort("ActuatorControlPD()", bias, const_effort)
        if kp.shape != kd.shape:
            raise ValueError(f"kp shape {kp.shape} must match kd shape {kd.shape}")
        if bias is not None and bias.shape != kp.shape:
            raise ValueError(f"bias shape {bias.shape} must match kp shape {kp.shape}")
        self.output_space = OutputSpace(output_space)
        self.kp = kp
        self.kd = kd
        self.bias = bias
        """Constant bias in the selected output units, shape ``(N,)``, or ``None``."""
        self._param_pack: wp.array2d[float] | None = None

    evaluate_force = _pd_evaluate_force

    const_effort = _const_effort_alias

    def bind_params(self) -> wp.array2d[float]:
        # Same pack every time: a new one would detach later writes from the solve.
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
        if self.bias is not None:
            pack[:, 2].assign(self.bias)
        self.kp = pack[:, 0]
        self.kd = pack[:, 1]
        self.bias = pack[:, 2]
        self._param_pack = pack
        return pack

    def is_stateful(self) -> bool:
        return False

    def is_graphable(self) -> bool:
        return True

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
        state: ActuatorControlBase.State | None,
        dt: float,
        device: wp.Device | None = None,
        *,
        custom_inputs: dict[str, Any] | None = None,
    ) -> None:
        wp.launch(
            kernel=_pd_effort_kernel,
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
                self.kd,
                self.bias,
            ],
            outputs=[output],
            device=device,
        )
