# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Prepare Newton inputs for Differentiable MuJoCo Warp steps."""

from dataclasses import fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any

import warp as wp

if TYPE_CHECKING:
    from mujoco_warp import Data as MjWarpData
    from mujoco_warp import Model as MjWarpModel

    from ...sim import Model


def _clone_data(value: Any) -> Any:
    if isinstance(value, wp.array):
        return wp.clone(value, requires_grad=False)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: _clone_data(getattr(value, field.name)) for field in fields(value)})
    return value


@wp.kernel
def _copy_mass(mapping: wp.array2d[int], mass: wp.array[float], mass_out: wp.array2d[float]):
    world, body = wp.tid()
    index = mapping[world, body]
    if index >= 0:
        mass_out[world, body] = mass[index]


@wp.kernel
def _copy_dof_parameters(
    mapping: wp.array2d[int],
    armature: wp.array[float],
    damping: wp.array[float],
    armature_out: wp.array2d[float],
    damping_out: wp.array2d[float],
):
    world, dof = wp.tid()
    index = mapping[world, dof]
    if index >= 0:
        armature_out[world, dof] = armature[index]
        damping_out[world, dof] = damping[index]


def make_step_buffers(model: "MjWarpModel", data: "MjWarpData"):
    """Keep one output and the inputs Newton writes for each recorded step."""
    # The step only reads its input, so unchanged collision and solver buffers
    # can be shared across the rollout.
    data_in = replace(
        data,
        qpos=wp.clone(data.qpos, requires_grad=True),
        qvel=wp.clone(data.qvel, requires_grad=True),
        ctrl=wp.empty_like(data.ctrl, requires_grad=True),
        qfrc_applied=wp.empty_like(data.qfrc_applied, requires_grad=True),
        xfrc_applied=wp.empty_like(data.xfrc_applied, requires_grad=True),
        overflow=wp.empty_like(data.overflow),
    )
    parameters = (
        wp.empty_like(model.opt.timestep),
        wp.clone(model.body_mass, requires_grad=True),
        wp.clone(model.dof_armature, requires_grad=True),
        wp.clone(model.dof_damping, requires_grad=True),
    )
    return data_in, _clone_data(data), parameters


def update_parameters(
    model: "Model",
    mjw_model: "MjWarpModel",
    body_map: wp.array2d[int],
    dof_map: wp.array2d[int],
) -> None:
    """Record the parameter mapping so gradients reach the Newton model."""
    wp.launch(_copy_mass, body_map.shape, inputs=[body_map, model.body_mass], outputs=[mjw_model.body_mass])
    wp.launch(
        _copy_dof_parameters,
        dof_map.shape,
        inputs=[dof_map, model.joint_armature, model.joint_damping],
        outputs=[mjw_model.dof_armature, mjw_model.dof_damping],
    )
