# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for Newton actuators."""

import bisect
import json
import math
import os
import shutil
import tempfile
import types
import unittest
import warnings
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton import NewtonDeprecationWarning, NewtonWarning
from newton._src.actuators import effort_mode_implicit
from newton._src.actuators.utils import load_metadata
from newton._src.utils.import_usd import parse_usd
from newton.actuators import (
    Actuator,
    ActuatorControlBase,
    ActuatorControlNeuralGRU,
    ActuatorControlNeuralLSTM,
    ActuatorControlNeuralMLP,
    ActuatorControlPD,
    ActuatorControlPID,
    ActuatorParsed,
    ActuatorSensorBase,
    ActuatorSensorEncoder,
    ClampingBase,
    ClampingCurrentDuty,
    ClampingEffortSpeed,
    ClampingMaxEffort,
    ClampingPositionBased,
    CommandInterfaceDelay,
    FeedbackSpace,
    JointSpaceResponse,
    MotorDC,
    OutputSpace,
    PowerSupplyBattery,
    PowerSupplyDCSource,
    TransmissionFixed,
    TransmissionSite,
    parse_actuator_prim,
)
from newton.selection import ArticulationView
from newton.tests.unittest_utils import MUJOCO_MODULES, get_test_devices, has_module, requires

if has_module("pxr.Usd"):
    from pxr import Usd


if has_module("torch"):
    import torch as _torch

    class _LSTMNet(_torch.nn.Module):
        """Minimal LSTM network for exercising the Torch checkpoint path."""

        def __init__(self, hidden: int = 8, layers: int = 1, bidirectional: bool = False):
            super().__init__()
            self.lstm = _torch.nn.LSTM(2, hidden, layers, batch_first=True, bidirectional=bidirectional)
            self.dec = _torch.nn.Linear(hidden, 1)

        def forward(
            self,
            x: _torch.Tensor,
            hc: tuple[_torch.Tensor, _torch.Tensor],
        ) -> tuple[_torch.Tensor, tuple[_torch.Tensor, _torch.Tensor]]:
            out, (h, c) = self.lstm(x, hc)
            return self.dec(out[:, -1, :]), (h, c)


def _onnx_modules():
    """Lazily import ONNX modules used by test model builders."""
    import onnx  # noqa: PLC0415
    from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415

    return onnx, TensorProto, helper, numpy_helper


def _build_mlp_onnx(
    path: str,
    weights: np.ndarray,
    bias: np.ndarray,
    metadata: dict | None = None,
    batch_dim: int | None = None,
) -> None:
    """Build a single-Gemm ONNX MLP at ``path``."""
    onnx_mod, TensorProto, helper, numpy_helper = _onnx_modules()

    in_dim = int(weights.shape[1])
    out_dim = int(weights.shape[0])

    x_vi = helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_dim, in_dim])
    y_vi = helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_dim, out_dim])
    W_init = numpy_helper.from_array(weights.astype(np.float32), name="W")
    b_init = numpy_helper.from_array(bias.astype(np.float32), name="b")
    gemm = helper.make_node("Gemm", ["input", "W", "b"], ["output"], alpha=1.0, beta=1.0, transB=1)
    graph = helper.make_graph([gemm], "mlp", [x_vi], [y_vi], initializer=[W_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    if metadata is not None:
        meta_prop = model.metadata_props.add()
        meta_prop.key = "metadata"
        meta_prop.value = json.dumps(metadata)
    onnx_mod.checker.check_model(model)
    onnx_mod.save(model, path)


def _build_elu_mlp_onnx(path: str, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> None:
    """Build a two-layer ONNX MLP with an ELU activation at ``path``."""
    onnx_mod, TensorProto, helper, numpy_helper = _onnx_modules()

    inits = [numpy_helper.from_array(a, n) for a, n in ((w1, "W1"), (b1, "b1"), (w2, "W2"), (b2, "b2"))]
    n1 = helper.make_node("Gemm", ["input", "W1", "b1"], ["hl"], alpha=1.0, beta=1.0, transB=1)
    n2 = helper.make_node("Elu", ["hl"], ["ael"], alpha=1.0)
    n3 = helper.make_node("Gemm", ["ael", "W2", "b2"], ["output"], alpha=1.0, beta=1.0, transB=1)
    x_vi = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, int(w1.shape[1])])
    y_vi = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, int(w2.shape[0])])
    graph = helper.make_graph([n1, n2, n3], "elu_mlp", [x_vi], [y_vi], initializer=inits)
    onnx_mod.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)


def _build_lstm_onnx(
    path: str,
    hidden_size: int = 8,
    num_layers: int = 1,
    metadata: dict | None = None,
    rng_seed: int = 0,
) -> None:
    """Build a small ONNX LSTM policy model for drive tests."""
    if num_layers != 1:
        raise NotImplementedError("test fixture currently supports num_layers=1")

    onnx_mod, TensorProto, helper, numpy_helper = _onnx_modules()

    rng = np.random.default_rng(rng_seed)
    input_size = 2

    W = (rng.standard_normal((1, 4 * hidden_size, input_size)) * 0.3).astype(np.float32)
    R = (rng.standard_normal((1, 4 * hidden_size, hidden_size)) * 0.3).astype(np.float32)
    B = (rng.standard_normal((1, 8 * hidden_size)) * 0.05).astype(np.float32)
    Wd = (rng.standard_normal((1, hidden_size)) * 0.3).astype(np.float32)
    bd = np.zeros((1,), dtype=np.float32)

    x_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, None, input_size])
    h_in = helper.make_tensor_value_info("h_in", TensorProto.FLOAT, [num_layers, None, hidden_size])
    c_in = helper.make_tensor_value_info("c_in", TensorProto.FLOAT, [num_layers, None, hidden_size])
    y_out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 1])
    h_out = helper.make_tensor_value_info("h_out", TensorProto.FLOAT, [num_layers, None, hidden_size])
    c_out = helper.make_tensor_value_info("c_out", TensorProto.FLOAT, [num_layers, None, hidden_size])

    initializers = [
        numpy_helper.from_array(W, name="W"),
        numpy_helper.from_array(R, name="R"),
        numpy_helper.from_array(B, name="B"),
        numpy_helper.from_array(Wd, name="Wd"),
        numpy_helper.from_array(bd, name="bd"),
    ]

    lstm = helper.make_node(
        "LSTM",
        ["input", "W", "R", "B", "", "h_in", "c_in"],
        ["Y", "h_out", "c_out"],
        hidden_size=hidden_size,
        layout=0,
    )
    squeeze_axes = numpy_helper.from_array(np.array([0, 1], dtype=np.int64), name="squeeze_axes")
    initializers.append(squeeze_axes)
    sq = helper.make_node("Squeeze", ["Y", "squeeze_axes"], ["Y_2d"])
    dec = helper.make_node("Gemm", ["Y_2d", "Wd", "bd"], ["output"], alpha=1.0, beta=1.0, transB=1)

    graph = helper.make_graph(
        [lstm, sq, dec], "lstm_test", [x_in, h_in, c_in], [y_out, h_out, c_out], initializer=initializers
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    full_meta = {
        "input_name": "input",
        "hidden_in_name": "h_in",
        "cell_in_name": "c_in",
        "output_name": "output",
        "hidden_out_name": "h_out",
        "cell_out_name": "c_out",
        "num_layers": num_layers,
        "hidden_size": hidden_size,
    }
    if metadata is not None:
        full_meta.update(metadata)
    meta_prop = model.metadata_props.add()
    meta_prop.key = "metadata"
    meta_prop.value = json.dumps(full_meta)
    onnx_mod.checker.check_model(model)
    onnx_mod.save(model, path)


def _build_gru_onnx(
    path: str,
    input_size: int,
    hidden_size: int,
    metadata: dict[str, Any],
    layer_count: int = 1,
    output_size: int = 1,
    output_scale: float = 2.5,
    apply_tanh: bool = True,
    include_bias: bool = True,
    linear_before_reset: int = 1,
    rng_seed: int = 1946,
) -> dict[str, Any]:
    """Build a GRU plus scalar-head ONNX checkpoint and return its weights."""
    onnx_mod, TensorProto, helper, numpy_helper = _onnx_modules()
    rng = np.random.default_rng(rng_seed)

    x_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, None, input_size])
    graph_inputs = [x_in]
    graph_outputs = []
    initializers = []
    nodes = []
    layers = []
    layer_input = "input"

    for layer_index in range(layer_count):
        layer_input_size = input_size if layer_index == 0 else hidden_size
        weight_ih = (rng.standard_normal((1, 3 * hidden_size, layer_input_size)) * 0.3).astype(np.float32)
        weight_hh = (rng.standard_normal((1, 3 * hidden_size, hidden_size)) * 0.3).astype(np.float32)
        bias = (
            (rng.standard_normal((1, 6 * hidden_size)) * 0.05).astype(np.float32)
            if include_bias
            else np.zeros((1, 6 * hidden_size), dtype=np.float32)
        )
        layers.append((weight_ih, weight_hh, bias))

        weight_ih_name = f"gru_{layer_index}_W"
        weight_hh_name = f"gru_{layer_index}_R"
        bias_name = f"gru_{layer_index}_B"
        hidden_in_name = f"hidden_in_{layer_index}"
        hidden_out_name = f"hidden_out_{layer_index}"
        sequence_name = f"sequence_{layer_index}"
        squeezed_name = f"sequence_squeezed_{layer_index}"
        axes_name = f"direction_axis_{layer_index}"

        graph_inputs.append(helper.make_tensor_value_info(hidden_in_name, TensorProto.FLOAT, [1, None, hidden_size]))
        graph_outputs.append(helper.make_tensor_value_info(hidden_out_name, TensorProto.FLOAT, [1, None, hidden_size]))
        initializers.extend(
            [
                numpy_helper.from_array(weight_ih, name=weight_ih_name),
                numpy_helper.from_array(weight_hh, name=weight_hh_name),
                numpy_helper.from_array(np.array([1], dtype=np.int64), name=axes_name),
            ]
        )
        if include_bias:
            initializers.append(numpy_helper.from_array(bias, name=bias_name))
        gru_inputs = [layer_input, weight_ih_name, weight_hh_name, bias_name if include_bias else ""]
        nodes.append(
            helper.make_node(
                "GRU",
                [*gru_inputs, "", hidden_in_name],
                [sequence_name, hidden_out_name],
                hidden_size=hidden_size,
                linear_before_reset=linear_before_reset,
            )
        )
        nodes.append(helper.make_node("Squeeze", [sequence_name, axes_name], [squeezed_name]))
        layer_input = squeezed_name

    final_axes_name = "sequence_axis"
    initializers.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name=final_axes_name))
    nodes.append(helper.make_node("Squeeze", [layer_input, final_axes_name], ["features"]))

    head_weight = (rng.standard_normal((output_size, hidden_size)) * 0.3).astype(np.float32)
    head_bias = (rng.standard_normal((output_size,)) * 0.05).astype(np.float32)
    initializers.extend(
        [
            numpy_helper.from_array(head_weight, name="head_weight"),
            numpy_helper.from_array(head_bias, name="head_bias"),
        ]
    )
    nodes.append(helper.make_node("Gemm", ["features", "head_weight", "head_bias"], ["head"], transB=1))
    output_name = "head"
    if apply_tanh:
        nodes.append(helper.make_node("Tanh", [output_name], ["bounded_head"]))
        output_name = "bounded_head"
    if output_scale != 1.0:
        initializers.append(numpy_helper.from_array(np.array(output_scale, dtype=np.float32), name="output_scale"))
        nodes.append(helper.make_node("Mul", [output_name, "output_scale"], ["effort"]))
        output_name = "effort"

    graph_outputs.insert(0, helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [None, output_size]))
    graph = helper.make_graph(nodes, "gru", graph_inputs, graph_outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    meta_prop = model.metadata_props.add()
    meta_prop.key = "metadata"
    meta_prop.value = json.dumps(metadata)
    onnx_mod.checker.check_model(model)
    onnx_mod.save(model, path)
    return {
        "layers": layers,
        "head_weight": head_weight,
        "head_bias": head_bias,
        "apply_tanh": apply_tanh,
        "output_scale": output_scale,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Regularize the fixtures' idealized point masses without changing their
# effective dynamics from the inertia that validation previously synthesized.


_POINT_MASS_INERTIA = wp.mat33(1.0e-6, 0.0, 0.0, 0.0, 1.0e-6, 0.0, 0.0, 0.0, 1.0e-6)


def _write_dof_values(
    model: newton.Model,
    array: wp.array[float],
    dof_indices: Sequence[int] | np.ndarray,
    values: Sequence[float] | np.ndarray,
) -> None:
    """Write scalar values into specific DOF positions of a Warp array."""
    arr_np = array.numpy()
    for dof, val in zip(dof_indices, values, strict=True):
        arr_np[dof] = val
    wp.copy(array, wp.array(arr_np, dtype=float, device=model.device))


@wp.kernel
def _bias_force_kernel(
    gravity_force: wp.array[float],
    coriolis_force: wp.array[float],
    bias_force: wp.array[float],
):
    """Bias force ``g + C qd`` from the two outputs of :func:`newton.eval_inverse_dynamics_passive`."""
    i = wp.tid()
    bias_force[i] = gravity_force[i] + coriolis_force[i]


_IN_PLANE_GRAVITY = (0.0, -9.81, 0.0)
_NO_GRAVITY = (0.0, 0.0, 0.0)


def _build_pendulum(device: wp.Device, worlds: int = 1, gravity: bool = False) -> newton.Model:
    """Single revolute joint with an offset COM — one scalar DOF.

    Args:
        device: Device to finalize the model on.
        worlds: Number of identical worlds to replicate the pendulum into.
        gravity: Pull along -Y, in the plane the hinge turns in. Off by default.
    """
    g = _IN_PLANE_GRAVITY if gravity else _NO_GRAVITY
    template = newton.ModelBuilder(gravity=g)
    body = template.add_link(com=wp.vec3(0.5, 0.0, 0.0), inertia=_POINT_MASS_INERTIA, mass=1.0)
    joint = template.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z)
    template.add_articulation([joint])
    if worlds == 1:
        return template.finalize(device=device)
    builder = newton.ModelBuilder(gravity=g)
    builder.replicate(template, worlds, spacing=(0.0, 0.0, 0.0))
    return builder.finalize(device=device)


def _two_link_builder(armature: float = 0.0, dummy_body: bool = False, gravity: bool = False) -> newton.ModelBuilder:
    """Builder for a two-link revolute chain — one articulation, two coupled DOFs.

    Args:
        armature: Rotor inertia added to each joint.
        dummy_body: Add a hinged body before the chain, outside the articulation.
            MuJoCo orders articulated bodies first, so ``mjc_dof_to_newton_dof``
            becomes a permutation rather than the identity.
        gravity: Pull along -Y, in the plane the hinges turn in. Off by default.
    """
    builder = newton.ModelBuilder(gravity=_IN_PLANE_GRAVITY if gravity else _NO_GRAVITY)
    if dummy_body:
        dummy = builder.add_link(inertia=_POINT_MASS_INERTIA, mass=1.0)
        builder.add_joint_revolute(parent=-1, child=dummy, axis=newton.Axis.Z)
    base = builder.add_link(com=wp.vec3(0.3, 0.0, 0.0), inertia=_POINT_MASS_INERTIA, mass=2.0)
    tip = builder.add_link(com=wp.vec3(0.25, 0.0, 0.0), inertia=_POINT_MASS_INERTIA, mass=1.0)
    j0 = builder.add_joint_revolute(parent=-1, child=base, axis=newton.Axis.Z, armature=armature)
    j1 = builder.add_joint_revolute(
        parent=base,
        child=tip,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.6, 0.0, 0.0), wp.quat_identity()),
        armature=armature,
    )
    builder.add_articulation([j0, j1])
    return builder


def _build_two_link(
    device: wp.Device, dummy_body: bool = False, worlds: int = 1, gravity: bool = False
) -> newton.Model:
    """Two-link revolute chain — one articulation, two inertially coupled DOFs.

    Args:
        device: Device to finalize the model on.
        dummy_body: See :func:`_two_link_builder`.
        worlds: Number of identical worlds to replicate the chain into.
        gravity: See :func:`_two_link_builder`.
    """
    template = _two_link_builder(dummy_body=dummy_body, gravity=gravity)
    if worlds == 1:
        return template.finalize(device=device)
    builder = newton.ModelBuilder(gravity=_IN_PLANE_GRAVITY if gravity else _NO_GRAVITY)
    builder.replicate(template, worlds, spacing=(0.0, 0.0, 0.0))
    return builder.finalize(device=device)


def _build_chain(device: wp.Device, links: int = 8, worlds: int = 2) -> newton.Model:
    """Revolute chain with alternating axes, large enough for the CUDA tile inverse and block solve."""
    template = newton.ModelBuilder(gravity=_NO_GRAVITY)
    parent = -1
    joints = []
    for i in range(links):
        body = template.add_link(com=wp.vec3(0.0, 0.0, -0.05), inertia=_POINT_MASS_INERTIA, mass=0.2 + 0.05 * i)
        joints.append(
            template.add_joint_revolute(
                parent=parent,
                child=body,
                axis=(newton.Axis.X, newton.Axis.Y, newton.Axis.Z)[i % 3],
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1 if parent >= 0 else 0.0), wp.quat_identity()),
            )
        )
        parent = body
    template.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=_NO_GRAVITY)
    builder.replicate(template, worlds, spacing=(0.0, 0.0, 0.0))
    return builder.finalize(device=device)


def _assert_worlds_match(
    test_case: unittest.TestCase,
    model: newton.Model,
    array: wp.array[float],
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    """Assert every world's slice of a per-DOF array equals world 0's."""
    per_world = _arm_values(model, array).reshape(model.world_count, -1)
    for world in range(1, model.world_count):
        np.testing.assert_allclose(per_world[world], per_world[0], rtol=rtol, atol=atol)


def _response_at(model: newton.Model, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Coupled response A = inv(H) at pose *q*, evaluated on a scratch state."""
    scratch = model.state()
    scratch.joint_q.assign(np.asarray(q, dtype=np.float32))
    scratch.joint_qd.assign(np.asarray(qd, dtype=np.float32))
    newton.eval_fk(model, scratch.joint_q, scratch.joint_qd, scratch)
    n = model.joint_dof_count
    return np.linalg.inv(newton.eval_mass_matrix(model, scratch).numpy()[0, :n, :n])


def _arm_dofs(model: newton.Model) -> np.ndarray:
    """DOF indices belonging to an articulation, in order.

    Equal to ``arange(joint_dof_count)`` unless the model was built with
    ``dummy_body=True``, which prepends a standalone body that is not actuated
    and cannot be: implicit actuation rejects DOFs outside an articulation.
    """
    art_start = model.articulation_start.numpy()
    art_end = model.articulation_end.numpy()
    qd_start = model.joint_qd_start.numpy()
    spans = [np.arange(qd_start[art_start[a]], qd_start[art_end[a]]) for a in range(model.articulation_count)]
    return np.concatenate(spans).astype(np.uint32) if spans else np.empty(0, dtype=np.uint32)


def _set_arm(model: newton.Model, array: wp.array[float], values: Sequence[float] | np.ndarray) -> None:
    """Write *values* into the articulation's slice of a per-DOF array."""
    buf = array.numpy()
    buf[_arm_dofs(model).astype(np.int64)] = np.asarray(values, dtype=np.float32)
    array.assign(buf)


def _arm_values(model: newton.Model, array: wp.array[float]) -> np.ndarray:
    """Read the articulation's slice out of a per-DOF array."""
    return array.numpy()[_arm_dofs(model).astype(np.int64)]


def _mujoco_solver(test_case: unittest.TestCase, model: newton.Model) -> newton.solvers.SolverMuJoCo:
    """Build :class:`SolverMuJoCo`, tolerating the standalone-root advisory.

    Models built with ``dummy_body=True`` carry a joint outside any articulation.
    That is what makes MuJoCo reorder the DOFs, and the solver says so on
    conversion.
    """
    if model.articulation_count and len(_arm_dofs(model)) != model.joint_dof_count:
        with test_case.assertWarnsRegex(UserWarning, "standalone world roots"):
            return newton.solvers.SolverMuJoCo(model, disable_contacts=True)
    return newton.solvers.SolverMuJoCo(model, disable_contacts=True)


def _refresh_from_mujoco(
    response: JointSpaceResponse, solver: newton.solvers.SolverMuJoCo, state: newton.State | None = None
) -> None:
    """Refresh *response* from the inertia of MuJoCo's last step, factorized here."""
    import mujoco_warp

    def solve_inverse(x: wp.array2d[float], y: wp.array2d[float]) -> None:
        mujoco_warp.solve_m(solver.mjw_model, solver.mjw_data, x, y)

    mujoco_warp.factor_m(solver.mjw_model, solver.mjw_data)
    response.refresh_from_solve(solve_inverse, dof_map=solver.mjc_dof_to_newton_dof, state=state)


def _response_at_state(model: newton.Model, state: newton.State) -> np.ndarray:
    """Coupled response A = inv(H) at the pose held by *state*."""
    return _response_at(model, state.joint_q.numpy(), state.joint_qd.numpy())


def _expected_implicit_pd(
    model: newton.Model,
    state: newton.State,
    kp: float,
    kd: float,
    target: float,
    dt: float,
) -> float:
    """Closed-form single-DOF implicit PD effort from the pose held by *state*."""
    alpha = _response_at_state(model, state)[0, 0]
    q = float(state.joint_q.numpy()[0])
    qd = float(state.joint_qd.numpy()[0])
    return (kp * (target - q - dt * qd) - kd * qd) / (1.0 + alpha * dt * kd + alpha * dt * dt * kp)


def _make_implicit_actuator(
    model: newton.Model,
    device: wp.Device,
    kp: wp.array[float],
    kd: wp.array[float],
    max_effort: Sequence[float] | np.ndarray | None = None,
    **kwargs: Any,
) -> tuple[Actuator, JointSpaceResponse]:
    """Build an implicit PD Actuator over all DOFs, with an optional max-effort clamp.

    Returns the actuator together with the response provider driving its solve.
    """
    clamping = None
    if max_effort is not None:
        clamping = [ClampingMaxEffort(max_effort=wp.array(max_effort, dtype=float, device=device))]
    response = kwargs.setdefault("response", JointSpaceResponse(model))
    actuator = Actuator(
        indices=wp.array(_arm_dofs(model), dtype=wp.uint32, device=device),
        control=ActuatorControlPD(kp=kp, kd=kd),
        clamping=clamping,
        control_target_pos_attr="joint_target_q",
        control_target_vel_attr="joint_target_qd",
    )
    actuator.set_effort_mode_implicit(**kwargs)
    return actuator, response


def _refresh_and_step(
    actuator: Actuator,
    response: JointSpaceResponse,
    state: newton.State,
    control: newton.Control,
    dt: float,
) -> None:
    """Refresh the response at *state*, then step the actuator — the simulation order."""
    response.refresh(state)
    actuator.step(state, control, dt=dt)


# ---------------------------------------------------------------------------
# 1. Controls
# ---------------------------------------------------------------------------


class TestActuatorControlPD(unittest.TestCase):
    """PD control: f = constant + act + kp*(target_pos - q) + kd*(target_vel - v)."""

    def test_compute(self):
        """Construct drive directly and call compute() with all terms."""
        n = 2
        kp_vals = [100.0, 200.0]
        kd_vals = [10.0, 20.0]
        const_vals = [5.0, -3.0]
        q = [0.3, -0.5]
        qd = [1.0, -2.0]
        tgt_pos = [1.0, 0.5]
        tgt_vel = [0.0, 1.0]
        ff = [3.0, -1.0]

        def _f(vals: Sequence[float]) -> wp.array[float]:
            return wp.array(vals, dtype=wp.float32)

        indices = wp.array(list(range(n)), dtype=wp.uint32)
        ctrl = ActuatorControlPD(kp=_f(kp_vals), kd=_f(kd_vals), bias=_f(const_vals))
        forces = wp.zeros(n, dtype=wp.float32)

        ctrl.compute(
            positions=_f(q),
            velocities=_f(qd),
            target_pos=_f(tgt_pos),
            target_vel=_f(tgt_vel),
            feedforward=_f(ff),
            pos_indices=indices,
            vel_indices=indices,
            target_pos_indices=indices,
            target_vel_indices=indices,
            output=forces,
            state=None,
            dt=0.01,
        )

        result = forces.numpy()
        for i in range(n):
            expected = const_vals[i] + ff[i] + kp_vals[i] * (tgt_pos[i] - q[i]) + kd_vals[i] * (tgt_vel[i] - qd[i])
            self.assertAlmostEqual(result[i], expected, places=4, msg=f"DOF {i}")


class TestActuatorControlPID(unittest.TestCase):
    """PID control: f = const + act + kp*e + ki*integral + kd*de."""

    def test_compute(self):
        """Construct drive directly and call compute() over multiple steps."""
        kp, ki, kd, const = 50.0, 10.0, 5.0, 2.0
        dt = 0.01
        q, qd = [0.0], [0.0]
        tgt_pos, tgt_vel = [1.0], [0.0]
        pos_error = tgt_pos[0] - q[0]
        vel_error = tgt_vel[0] - qd[0]
        device = wp.get_device()

        def _f(vals: Sequence[float]) -> wp.array[float]:
            return wp.array(vals, dtype=wp.float32, device=device)

        indices = wp.array([0], dtype=wp.uint32, device=device)
        ctrl = ActuatorControlPID(
            kp=_f([kp]),
            ki=_f([ki]),
            kd=_f([kd]),
            integral_max=_f([math.inf]),
            bias=_f([const]),
        )
        ctrl.finalize(device, 1)

        state_0 = ctrl.state(1, device)
        state_1 = ctrl.state(1, device)
        self.assertFalse(ctrl._next_integral.requires_grad)
        self.assertFalse(state_0.integral.requires_grad)

        integral = 0.0
        for step_i in range(3):
            forces = wp.zeros(1, dtype=wp.float32, device=device)
            integral += pos_error * dt
            expected = const + kp * pos_error + ki * integral + kd * vel_error

            ctrl.compute(
                positions=_f(q),
                velocities=_f(qd),
                target_pos=_f(tgt_pos),
                target_vel=_f(tgt_vel),
                feedforward=None,
                pos_indices=indices,
                vel_indices=indices,
                target_pos_indices=indices,
                target_vel_indices=indices,
                output=forces,
                state=state_0,
                dt=dt,
                device=device,
            )
            ctrl.update_state(state_0, state_1)
            state_0, state_1 = state_1, state_0

            self.assertAlmostEqual(forces.numpy()[0], expected, places=4, msg=f"step {step_i}")

    def test_integral_gradient_with_fixed_gains(self):
        """Gains without gradients still pass target gradients through the integral.

        With ``kp = 2``, ``ki = 3``, ``dt = 0.1``, ``q = 0`` and targets 10, 20, 30,
        the last effort is ``2 * 30 + 0.3 * 60`` = 78; its derivative is
        ``ki * dt`` = 0.3 for each earlier target and 2.3 for the last.
        """
        device = wp.get_device()
        gains = [wp.full(1, v, dtype=float, device=device) for v in (2.0, 3.0, 0.0, math.inf)]
        actuator = Actuator(
            wp.array([0], dtype=wp.uint32, device=device), control=ActuatorControlPID(*gains), requires_grad=True
        )
        sim_state = {
            "joint_q": wp.zeros(1, dtype=float, device=device),
            "joint_qd": wp.zeros(1, dtype=float, device=device),
        }
        targets = [wp.full(1, t, dtype=float, device=device, requires_grad=True) for t in (10.0, 20.0, 30.0)]
        controls = [
            {
                "joint_target_q": t,
                "joint_target_qd": wp.zeros(1, dtype=float, device=device),
                "joint_f": wp.zeros(1, dtype=float, device=device, requires_grad=True),
            }
            for t in targets
        ]
        act_states = [actuator.state() for _ in range(4)]
        self.assertTrue(act_states[0].control_state.integral.requires_grad)
        with wp.Tape() as tape:
            for k, control in enumerate(controls):
                actuator.step(sim_state, control, act_states[k], act_states[k + 1], dt=0.1)
        tape.backward(grads={controls[-1]["joint_f"]: wp.ones(1, dtype=float, device=device)})
        np.testing.assert_allclose(controls[-1]["joint_f"].numpy(), [78.0], rtol=1e-6)
        np.testing.assert_allclose([t.grad.numpy()[0] for t in targets], [0.3, 0.3, 2.3], rtol=1e-5)


def _actuator_dofs(model):
    """Return the DOF of each actuator of *model*, indexed like per-actuator arrays."""
    dofs = np.full(model.actuator_count, -1)
    for actuator in model.actuators:
        dofs[actuator.actuator_indices.numpy()] = np.atleast_2d(actuator.indices.numpy())[0]
    return dofs


def _delay_of(actuator):
    """Return the actuator's CommandInterfaceDelay, or None."""
    return actuator.command_interface if isinstance(actuator.command_interface, CommandInterfaceDelay) else None


def _delay_state_of(actuator_state):
    """Return the actuator state's CommandInterfaceDelay.State, or None."""
    state = actuator_state.command_interface_state
    return state if isinstance(state, CommandInterfaceDelay.State) else None


@requires("onnx", "warp_nn")
class TestActuatorControlNeuralGRU(unittest.TestCase):
    """ActuatorControlNeuralGRU ONNX loading and Warp-NN inference."""

    FEATURES = ("position", "position_error", "velocity", "bias_force")
    ALL_FEATURES = (
        "position",
        "target_position",
        "position_error",
        "velocity",
        "target_velocity",
        "velocity_error",
        "bias_force",
    )
    CUSTOM_INPUT = "bias_force"
    SAMPLE_DT = 0.02

    def setUp(self):
        self.device = wp.get_device()
        self._tmp_dir = tempfile.mkdtemp()
        self._networks: dict[str, dict[str, Any]] = {}

    def tearDown(self):
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _metadata(self, input_columns: Sequence[str] | None = None) -> dict[str, Any]:
        input_columns = self.FEATURES if input_columns is None else input_columns
        return {
            "model_type": "gru",
            "input_columns": list(input_columns),
            "custom_inputs": [self.CUSTOM_INPUT] if self.CUSTOM_INPUT in input_columns else [],
            "sample_dt_s": self.SAMPLE_DT,
            "normalization": {
                "inputs": {
                    "mean": dict(zip(self.ALL_FEATURES, (0.5, 0.9, -0.25, 1.0, -1.5, 0.75, -2.0), strict=True)),
                    "std": dict(zip(self.ALL_FEATURES, (2.0, 1.75, 0.5, 4.0, 3.0, 2.5, 5.0), strict=True)),
                },
                "targets": {"mean": {"torque": 7.0}, "std": {"torque": 3.0}},
            },
        }

    def _save_gru(self, filename: str = "gru.onnx", metadata=None, **kwargs) -> str:
        path = os.path.join(self._tmp_dir, filename)
        metadata = self._metadata() if metadata is None else metadata
        input_columns = metadata.get("input_columns")
        default_input_size = len(input_columns) if isinstance(input_columns, list) and input_columns else 4
        self._networks[path] = _build_gru_onnx(
            path,
            input_size=kwargs.pop("input_size", default_input_size),
            hidden_size=kwargs.pop("hidden_size", 4),
            metadata=metadata,
            **kwargs,
        )
        return path

    def _mutate_gru(self, source: str, filename: str, edit: Callable[[Any], None]) -> str:
        onnx_mod, _, _, _ = _onnx_modules()
        model = onnx_mod.load(source)
        edit(model)
        path = os.path.join(self._tmp_dir, filename)
        onnx_mod.save(model, path)
        if source in self._networks:
            self._networks[path] = self._networks[source]
        return path

    def _write_single_joint_gru_usd(self, model_path: str, filename: str) -> str:
        """Write a single-joint GRU fixture using typed USD physics APIs."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage_path = os.path.join(self._tmp_dir, filename)
        stage = Usd.Stage.CreateNew(stage_path)
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

        UsdGeom.Xform.Define(stage, "/World/Robot")

        base = UsdGeom.Xform.Define(stage, "/World/Robot/Base")
        base_rigid_body = UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        base_rigid_body.CreateKinematicEnabledAttr(True)
        base_mass = UsdPhysics.MassAPI.Apply(base.GetPrim())
        base_mass.CreateMassAttr(1.0)
        base_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01, 0.01, 0.01))

        link = UsdGeom.Xform.Define(stage, "/World/Robot/Link")
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        link_mass = UsdPhysics.MassAPI.Apply(link.GetPrim())
        link_mass.CreateMassAttr(0.5)
        link_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.005, 0.005, 0.005))

        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Robot/Joint")
        joint.CreateBody0Rel().SetTargets([base.GetPath()])
        joint.CreateBody1Rel().SetTargets([link.GetPath()])
        joint.CreateAxisAttr("Z")

        actuator = stage.DefinePrim("/World/Robot/Actuator", "NewtonActuator")
        schemas = Sdf.TokenListOp()
        schemas.prependedItems = ["NewtonNeuralControlAPI"]
        actuator.SetMetadata("apiSchemas", schemas)
        actuator.CreateRelationship("newton:targets").SetTargets([Sdf.Path("/World/Robot/Joint")])
        actuator.CreateAttribute("newton:modelPath", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(os.path.basename(model_path))
        )
        stage.GetRootLayer().Save()
        return stage_path

    def _make_case(self, model_path: str, n: int) -> types.SimpleNamespace:
        indices = np.array([3, 1, 5][:n], dtype=np.uint32)
        pos_indices = np.array([4, 0, 2][:n], dtype=np.uint32)
        target_indices = np.array([2, 4, 0][:n], dtype=np.uint32)
        position = np.array([-1.0, 0.5, 2.0, -0.25, 1.25, -2.0], dtype=np.float32)
        velocity = np.array([0.1, -0.4, 0.7, 1.1, -1.3, 0.2], dtype=np.float32)
        target = np.array([1.0, -1.5, 0.2, 2.0, 0.5, -0.7], dtype=np.float32)
        target_velocity = np.array([0.9, -1.7, 2.5, -0.2, 1.2, 3.4], dtype=np.float32)
        bias_force = np.array([3.0, -2.5, 0.0, 4.5, -1.0, 2.0], dtype=np.float32)
        actuator = Actuator(
            indices=wp.array(indices, dtype=wp.uint32, device=self.device),
            pos_indices=wp.array(pos_indices, dtype=wp.uint32, device=self.device),
            target_pos_indices=wp.array(target_indices, dtype=wp.uint32, device=self.device),
            control=ActuatorControlNeuralGRU(model_path),
        )
        state = types.SimpleNamespace(
            joint_q=wp.array(position, dtype=wp.float32, device=self.device),
            joint_qd=wp.array(velocity, dtype=wp.float32, device=self.device),
        )
        control = types.SimpleNamespace(
            joint_target_q=wp.array(target, dtype=wp.float32, device=self.device),
            joint_target_qd=wp.array(target_velocity, dtype=wp.float32, device=self.device),
            joint_act=wp.full(6, 456.0, dtype=wp.float32, device=self.device),
            joint_f=wp.zeros(6, dtype=wp.float32, device=self.device),
            bias_force=wp.array(bias_force, dtype=wp.float32, device=self.device),
        )
        return types.SimpleNamespace(
            actuator=actuator,
            state=state,
            control=control,
            state_a=actuator.state(),
            state_b=actuator.state(),
            indices=indices,
            pos_indices=pos_indices,
            target_indices=target_indices,
            position=position,
            velocity=velocity,
            target=target,
            target_velocity=target_velocity,
            target_vel_indices=indices,
            bias_force=bias_force,
            network=self._networks[model_path],
        )

    def _expected(self, metadata, case, hidden=None, target_vel_indices=None):
        keys = metadata["input_columns"]
        stats = metadata["normalization"]["inputs"]
        position = case.position[case.pos_indices]
        velocity = case.velocity[case.indices]
        if target_vel_indices is None:
            target_vel_indices = case.target_vel_indices
        target_velocity = case.target_velocity[target_vel_indices]
        values = {
            "position": position,
            "target_position": case.target[case.target_indices],
            "position_error": case.target[case.target_indices] - position,
            "velocity": velocity,
            "target_velocity": target_velocity,
            "velocity_error": target_velocity - velocity,
        }
        # The caller-supplied column is keyed by whatever name the checkpoint chose.
        for name in metadata.get("custom_inputs", ()):
            values[name] = case.bias_force[case.indices]
        raw = np.stack(tuple(values[key] for key in keys), axis=1)
        means = np.array([stats["mean"][key] for key in keys], dtype=np.float32)
        stds = np.array([stats["std"][key] for key in keys], dtype=np.float32)
        layer_input = (raw - means) / stds
        layers = case.network["layers"]
        if hidden is None:
            hidden = np.zeros((len(layers), len(case.indices), layers[0][1].shape[2]), dtype=np.float32)
        next_hidden = []
        for layer_index, (weight_ih, weight_hh, bias) in enumerate(layers):
            size = weight_hh.shape[2]
            input_gates = layer_input @ weight_ih[0].T + bias[0, : 3 * size]
            hidden_gates = hidden[layer_index] @ weight_hh[0].T + bias[0, 3 * size :]
            z = 1.0 / (1.0 + np.exp(-(input_gates[:, :size] + hidden_gates[:, :size])))
            r = 1.0 / (1.0 + np.exp(-(input_gates[:, size : 2 * size] + hidden_gates[:, size : 2 * size])))
            candidate = np.tanh(input_gates[:, 2 * size :] + r * hidden_gates[:, 2 * size :])
            layer_input = (1.0 - z) * candidate + z * hidden[layer_index]
            next_hidden.append(layer_input)
        output = layer_input @ case.network["head_weight"].T + case.network["head_bias"]
        if case.network["apply_tanh"]:
            output = np.tanh(output)
        output *= case.network["output_scale"]
        targets = metadata["normalization"]["targets"]
        return output[:, 0] * targets["std"]["torque"] + targets["mean"]["torque"], np.stack(next_hidden)

    def _step(self, case):
        case.control.joint_f.zero_()
        case.actuator.step(case.state, case.control, case.state_a, case.state_b, dt=self.SAMPLE_DT)
        return case.control.joint_f.numpy()[case.indices], case.state_b.control_state.hidden.numpy()

    def _compute_direct(self, case, state, dt=SAMPLE_DT, target_vel_indices=None, feedforward=None):
        forces = wp.zeros(len(case.indices), dtype=wp.float32, device=self.device)
        custom_inputs = {"bias_force": feedforward} if feedforward is not None else None
        if target_vel_indices is None:
            target_vel_indices = case.actuator.indices
        elif not isinstance(target_vel_indices, wp.array):
            target_vel_indices = wp.array(target_vel_indices, dtype=wp.uint32, device=self.device)
        case.actuator.control.compute(
            case.state.joint_q,
            case.state.joint_qd,
            case.control.joint_target_q,
            case.control.joint_target_qd,
            feedforward,
            case.actuator.pos_indices,
            case.actuator.indices,
            case.actuator.target_pos_indices,
            target_vel_indices,
            forces,
            state,
            dt,
            self.device,
            custom_inputs=custom_inputs,
        )
        return forces

    def test_scalar_vectorized_and_stacked_inference(self):
        """Match a reference GRU for scalar, vectorized, and stacked-layer checkpoints."""
        for n, layers in ((1, 1), (3, 1), (3, 2)):
            with self.subTest(batch=n, layers=layers):
                metadata = self._metadata()
                path = self._save_gru(f"gru_{n}_{layers}.onnx", metadata, layer_count=layers)
                case = self._make_case(path, n)
                expected_effort, expected_hidden = self._expected(metadata, case)

                effort, hidden = self._step(case)

                np.testing.assert_allclose(effort, expected_effort, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(hidden, expected_hidden, rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(
                    np.delete(case.control.joint_f.numpy(), case.indices.astype(np.int64)), 0.0
                )

    def test_arbitrary_ordered_feature_subsets(self):
        """Assemble network input for any ordered subset of the supported features."""
        feature_sets = (
            ("target_velocity",),
            ("velocity_error", "position", "bias_force"),
            ("target_position", "position_error"),
            tuple(reversed(self.ALL_FEATURES)),
        )
        for index, features in enumerate(feature_sets):
            with self.subTest(features=features):
                metadata = self._metadata(features)
                path = self._save_gru(f"feature_subset_{index}.onnx", metadata)
                case = self._make_case(path, 3)

                effort, hidden = self._step(case)
                expected_effort, expected_hidden = self._expected(metadata, case)

                np.testing.assert_allclose(effort, expected_effort, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(hidden, expected_hidden, rtol=1e-5, atol=1e-6)

    def test_target_velocity_features_use_nonsequential_indices(self):
        """Gather target-velocity features through the actuator's own target indices."""
        features = ("target_velocity", "velocity_error")
        metadata = self._metadata(features)
        path = self._save_gru("target_velocity_indices.onnx", metadata)
        case = self._make_case(path, 3)
        target_vel_indices = np.array([5, 0, 2], dtype=np.uint32)

        forces = self._compute_direct(case, case.state_a.control_state, target_vel_indices=target_vel_indices)

        expected, _ = self._expected(metadata, case, target_vel_indices=target_vel_indices)
        np.testing.assert_allclose(forces.numpy(), expected, rtol=1e-5, atol=1e-6)

    def test_output_head_and_target_normalization(self):
        """Denormalize the network output into physical torque using the target statistics."""
        metadata = self._metadata()
        metadata["normalization"]["targets"] = {"mean": {"torque": -3.0}, "std": {"torque": 4.0}}
        path = self._save_gru("linear_head.onnx", metadata, output_scale=1.0, apply_tanh=False)
        case = self._make_case(path, 2)

        effort, _ = self._step(case)

        np.testing.assert_allclose(effort, self._expected(metadata, case)[0], rtol=1e-5, atol=1e-6)

    def test_gru_without_bias(self):
        """Evaluate a bias-free GRU with inferred hidden size and internal Y_h."""
        metadata = self._metadata(self.FEATURES[:-1])
        source = self._save_gru("no_gru_bias.onnx", metadata, input_size=3, include_bias=False)

        def omit_optional_fields(model):
            gru = next(node for node in model.graph.node if node.op_type == "GRU")
            del gru.attribute[next(i for i, attr in enumerate(gru.attribute) if attr.name == "hidden_size")]
            del model.graph.output[1:]

        path = self._mutate_gru(source, "no_optional_fields.onnx", omit_optional_fields)
        case = self._make_case(path, 2)

        effort, hidden = self._step(case)
        expected_effort, expected_hidden = self._expected(metadata, case)

        np.testing.assert_allclose(effort, expected_effort, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(hidden, expected_hidden, rtol=1e-5, atol=1e-6)

    def test_hidden_state_evolves_and_resets(self):
        """Advance hidden state across steps and zero it on full and masked resets."""
        path = self._save_gru("state.onnx")
        case = self._make_case(path, 3)
        _, hidden_first = self._step(case)
        case.state_a, case.state_b = case.state_b, case.state_a
        _, hidden_second = self._step(case)
        self.assertFalse(np.allclose(hidden_first, hidden_second))

        hidden_before = case.state_b.control_state.hidden.numpy().copy()
        case.state_b.reset(wp.array([False, True, False], dtype=wp.bool, device=self.device))
        hidden_after = case.state_b.control_state.hidden.numpy()
        np.testing.assert_array_equal(hidden_after[:, 1, :], 0.0)
        np.testing.assert_array_equal(hidden_after[:, 0, :], hidden_before[:, 0, :])
        np.testing.assert_array_equal(hidden_after[:, 2, :], hidden_before[:, 2, :])
        case.state_b.reset()
        np.testing.assert_array_equal(case.state_b.control_state.hidden.numpy(), 0.0)

    def test_sim_state_swap_uses_current_supplied_arrays(self):
        """Read the bias written for the current step, not the previous one."""
        metadata = self._metadata(("position", "bias_force"))
        path = self._save_gru("state_swap.onnx", metadata)
        case = self._make_case(path, 3)
        _, hidden_first = self._step(case)

        case.state_a, case.state_b = case.state_b, case.state_a
        case.position = np.array([0.2, -0.8, 1.7, 2.1, -1.4, 0.6], dtype=np.float32)
        bias = case.control.bias_force
        case.state = types.SimpleNamespace(
            joint_q=wp.array(case.position, dtype=wp.float32, device=self.device),
            joint_qd=wp.array(case.velocity, dtype=wp.float32, device=self.device),
        )
        case.bias_force = np.array([-0.7, 1.6, 2.2, -3.5, 0.4, 4.1], dtype=np.float32)
        bias.assign(case.bias_force)
        expected_effort, expected_hidden = self._expected(metadata, case, hidden=hidden_first)

        effort, hidden = self._step(case)

        np.testing.assert_allclose(effort, expected_effort, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(hidden, expected_hidden, rtol=1e-5, atol=1e-6)

    def test_delay_applies_to_targets_but_not_supplied_arrays(self):
        """Delay target-derived features while sampling the bias from the current step."""
        metadata = self._metadata(("position_error", "target_velocity", "bias_force"))
        path = self._save_gru("delayed_targets.onnx", metadata)
        case = self._make_case(path, 3)
        case.actuator = Actuator(
            indices=case.actuator.indices,
            pos_indices=case.actuator.pos_indices,
            target_pos_indices=case.actuator.target_pos_indices,
            control=ActuatorControlNeuralGRU(path),
            command_interface=CommandInterfaceDelay(
                delay_steps=wp.full(3, 1, dtype=wp.int32, device=self.device),
                max_delay=1,
            ),
        )
        case.state_a = case.actuator.state()
        case.state_b = case.actuator.state()

        delayed_target = case.target.copy()
        delayed_target_velocity = case.target_velocity.copy()
        _, hidden_first = self._step(case)
        case.state_a, case.state_b = case.state_b, case.state_a

        case.target = np.array([-3.0, 2.5, 1.4, -0.6, 3.2, -2.1], dtype=np.float32)
        case.target_velocity = np.array([2.1, 0.4, -1.6, 3.3, -2.2, 0.8], dtype=np.float32)
        case.bias_force = np.array([-4.0, 5.5, 1.2, -2.7, 3.1, 6.4], dtype=np.float32)
        case.control.joint_target_q.assign(case.target)
        case.control.joint_target_qd.assign(case.target_velocity)
        case.control.bias_force.assign(case.bias_force)

        expected_case = types.SimpleNamespace(**vars(case))
        expected_case.target = delayed_target
        expected_case.target_velocity = delayed_target_velocity
        expected_effort, expected_hidden = self._expected(metadata, expected_case, hidden=hidden_first)

        effort, hidden = self._step(case)

        np.testing.assert_allclose(effort, expected_effort, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(hidden, expected_hidden, rtol=1e-5, atol=1e-6)

    def test_supplied_array_features_are_optional(self):
        """Evaluate a checkpoint that does not select the bias feature."""
        metadata = self._metadata(self.FEATURES[:-1])
        path = self._save_gru("no_bias.onnx", metadata, input_size=3)
        case = self._make_case(path, 2)
        self.assertEqual(case.actuator.control.custom_inputs, ())

        effort, _ = self._step(case)

        np.testing.assert_allclose(effort, self._expected(metadata, case)[0], rtol=1e-5, atol=1e-6)

    def test_reset_rejects_a_short_mask(self):
        """Reject a reset mask shorter than the actuator count instead of reading past it."""
        case = self._make_case(self._save_gru("short_mask.onnx"), 3)
        with self.assertRaisesRegex(ValueError, "mask has length 1"):
            case.state_a.control_state.reset(wp.array([True], dtype=wp.bool, device=self.device))

    def test_drive_rejects_a_second_actuator(self):
        """Refuse to finalize one drive instance for a second, differently sized actuator."""
        drive = ActuatorControlNeuralGRU(self._save_gru("shared_drive.onnx"))
        Actuator(indices=wp.array([3, 1, 5], dtype=wp.uint32, device=self.device), control=drive)
        with self.assertRaisesRegex(RuntimeError, "already finalized"):
            Actuator(indices=wp.array([0, 2], dtype=wp.uint32, device=self.device), control=drive)

    def test_runtime_dt_and_state_contract(self):
        """Reject a runtime dt that disagrees with sample_dt_s, and a missing drive state."""
        path = self._save_gru("contract.onnx")
        for dt in (None, self.SAMPLE_DT * 2.0):
            with self.subTest(dt=dt):
                case = self._make_case(path, 1)
                with self.assertRaisesRegex(ValueError, "sample_dt_s"):
                    case.actuator.step(case.state, case.control, case.state_a, case.state_b, dt=dt)

        case = self._make_case(path, 1)
        bare = types.SimpleNamespace(**vars(case.control))
        del bare.bias_force
        with self.assertRaisesRegex(RuntimeError, "no array was supplied"):
            case.actuator.step(case.state, bare, case.state_a, case.state_b, dt=self.SAMPLE_DT)
        wrong = types.SimpleNamespace(**vars(case.control))
        wrong.bias_force = [0.0] * 6
        with self.assertRaisesRegex(ValueError, "must be a Warp array"):
            case.actuator.step(case.state, wrong, case.state_a, case.state_b, dt=self.SAMPLE_DT)
        short = types.SimpleNamespace(**vars(case.control))
        short.bias_force = wp.zeros(2, dtype=wp.float32, device=self.device)
        with self.assertRaisesRegex(ValueError, "has length 2; expected 6"):
            case.actuator.step(case.state, short, case.state_a, case.state_b, dt=self.SAMPLE_DT)
        with self.assertRaisesRegex(RuntimeError, "no array was supplied"):
            self._compute_direct(case, case.state_a.control_state)
        with self.assertRaisesRegex(RuntimeError, "compute must run"):
            case.actuator.control.update_state(case.state_a.control_state, case.state_b.control_state)

        metadata = self._metadata(self.FEATURES[:-1])
        no_bias_case = self._make_case(self._save_gru("no_state.onnx", metadata, input_size=3), 1)
        with self.assertRaisesRegex(ValueError, "current control state"):
            self._compute_direct(no_bias_case, None)

    def test_metadata_validation(self):
        """Reject malformed input_columns and normalization metadata."""
        for index, input_columns in enumerate(
            ([], ["position", "position"], ["position", "unknown_feature"], "position", None)
        ):
            metadata = self._metadata()
            metadata["input_columns"] = input_columns
            path = self._save_gru(f"bad_columns_{index}.onnx", metadata)
            with self.assertRaisesRegex(ValueError, "input_columns"):
                ActuatorControlNeuralGRU(path)

        metadata = self._metadata(self.FEATURES[:-1])
        path = self._save_gru("bad_input_size.onnx", metadata, input_size=4)
        with self.assertRaisesRegex(ValueError, "input size.*input_columns"):
            ActuatorControlNeuralGRU(path)

        for group, statistic, name, value in (
            ("inputs", "mean", "position", math.nan),
            ("inputs", "std", "velocity", 0.0),
            ("targets", "mean", "torque", math.nan),
            ("targets", "std", "torque", math.inf),
        ):
            metadata = self._metadata()
            metadata["normalization"][group][statistic][name] = value
            path = self._save_gru(f"bad_{group}_{statistic}_{name}.onnx", metadata)
            with self.assertRaisesRegex(ValueError, "normalization"):
                ActuatorControlNeuralGRU(path)

    def test_checkpoint_and_network_validation(self):
        """Reject missing files, non-ONNX paths, and shape-inconsistent weights."""
        with self.assertRaisesRegex(ValueError, "model_path"):
            ActuatorControlNeuralGRU.resolve_arguments({})
        with self.assertRaisesRegex(ValueError, "non-empty"):
            ActuatorControlNeuralGRU.resolve_arguments({"model_path": ""})
        with self.assertRaisesRegex(ValueError, "does not exist"):
            ActuatorControlNeuralGRU(os.path.join(self._tmp_dir, "missing.onnx"))

        wrong_suffix = os.path.join(self._tmp_dir, "network.pt")
        with open(wrong_suffix, "w", encoding="utf-8"):
            pass
        with self.assertRaisesRegex(ValueError, "ONNX"):
            ActuatorControlNeuralGRU(wrong_suffix)

        path = os.path.join(self._tmp_dir, "no_gru.onnx")
        _build_mlp_onnx(path, np.zeros((1, 4), np.float32), np.zeros(1, np.float32), self._metadata())
        with self.assertRaisesRegex(ValueError, "no GRU"):
            ActuatorControlNeuralGRU(path)
        with self.assertRaisesRegex(ValueError, "linear_before_reset"):
            ActuatorControlNeuralGRU(self._save_gru("bad_reset.onnx", linear_before_reset=0))
        with self.assertRaisesRegex(ValueError, "one scalar|output head"):
            ActuatorControlNeuralGRU(self._save_gru("vector_output.onnx", output_size=2))

    def test_rejects_unsupported_onnx_graphs(self):
        """Reject GRU graphs whose structure the drive cannot reconstruct faithfully."""
        _, TensorProto, helper, numpy_helper = _onnx_modules()
        source = self._save_gru("valid_for_mutation.onnx")

        def node(model, op_type, index=0):
            return [item for item in model.graph.node if item.op_type == op_type][index]

        def set_attribute(model, op_type, name, value, index=0):
            target = node(model, op_type, index)
            for attribute in target.attribute:
                if attribute.name == name:
                    attribute.CopyFrom(helper.make_attribute(name, value))
                    return
            target.attribute.append(helper.make_attribute(name, value))

        def replace_initializer(model, name, value):
            target = next(item for item in model.graph.initializer if item.name == name)
            target.CopyFrom(numpy_helper.from_array(np.asarray(value), name=name))

        edits = []

        def reverse(model):
            set_attribute(model, "GRU", "direction", "reverse")

        edits.append(("reverse.onnx", reverse, "forward"))

        def batch_major(model):
            set_attribute(model, "GRU", "layout", 1)

        edits.append(("batch_major.onnx", batch_major, "layout"))

        def missing_initial_hidden(model):
            node(model, "GRU").input[5] = ""

        edits.append(("missing_initial_hidden.onnx", missing_initial_hidden, "initial_h|initial hidden"))

        def sequence_lengths(model):
            model.graph.input.append(helper.make_tensor_value_info("sequence_lens", TensorProto.INT32, [None]))
            node(model, "GRU").input[4] = "sequence_lens"

        edits.append(("sequence_lengths.onnx", sequence_lengths, "sequence_lens"))

        def clipped_gru(model):
            set_attribute(model, "GRU", "clip", 0.25)

        edits.append(("clipped_gru.onnx", clipped_gru, "clip"))

        def custom_activations(model):
            set_attribute(model, "GRU", "activations", ["HardSigmoid", "Tanh"])

        edits.append(("custom_activations.onnx", custom_activations, "activations"))

        for attribute in ("activation_alpha", "activation_beta"):

            def custom_activation_parameter(model, attribute=attribute):
                set_attribute(model, "GRU", attribute, [0.25, 0.5])

            edits.append((f"{attribute}.onnx", custom_activation_parameter, attribute))

        def missing_weights(model):
            node(model, "GRU").input[1] = "missing_weight"

        edits.append(("missing_weights.onnx", missing_weights, "embed GRU weights"))

        def flat_input_weights(model):
            replace_initializer(model, "gru_0_W", np.zeros((12, 4), dtype=np.float32))

        edits.append(("flat_input_weights.onnx", flat_input_weights, "input weights"))

        def mismatched_input_weights(model):
            set_attribute(model, "GRU", "hidden_size", 5)

        edits.append(("mismatched_input_weights.onnx", mismatched_input_weights, "input weights"))

        def mismatched_hidden_weights(model):
            replace_initializer(model, "gru_0_R", np.zeros((1, 12, 3), dtype=np.float32))

        edits.append(("mismatched_hidden_weights.onnx", mismatched_hidden_weights, "hidden weights"))

        def missing_bias(model):
            node(model, "GRU").input[3] = "missing_bias"

        edits.append(("missing_bias.onnx", missing_bias, "embed GRU biases"))

        def mismatched_bias(model):
            replace_initializer(model, "gru_0_B", np.zeros((1, 23), dtype=np.float32))

        edits.append(("mismatched_bias.onnx", mismatched_bias, "biases"))

        def missing_head(model):
            node(model, "Gemm").op_type = "MatMul"

        edits.append(("missing_head.onnx", missing_head, "one scalar Gemm"))

        def unsupported_head(model):
            set_attribute(model, "Gemm", "alpha", 2.0)

        edits.append(("unsupported_head.onnx", unsupported_head, "unsupported Gemm"))

        def missing_head_weight(model):
            node(model, "Gemm").input[1] = "missing_head_weight"

        edits.append(("missing_head_weight.onnx", missing_head_weight, "output-head weights"))

        def branched_head(model):
            model.graph.node.append(helper.make_node("Identity", ["head"], ["unused_head"]))

        edits.append(("branched_head.onnx", branched_head, "one linear path"))

        def vector_scale(model):
            replace_initializer(model, "output_scale", np.array([1.0, 2.0], dtype=np.float32))

        edits.append(("vector_scale.onnx", vector_scale, "scale must be scalar"))

        def nonfinite_scale(model):
            replace_initializer(model, "output_scale", np.array(math.nan, dtype=np.float32))

        edits.append(("nonfinite_scale.onnx", nonfinite_scale, "scale must be finite"))

        def unsupported_output(model):
            node(model, "Tanh").op_type = "Relu"

        edits.append(("unsupported_output.onnx", unsupported_output, "unsupported output operation"))

        def reversed_output_operations(model):
            tanh = node(model, "Tanh")
            scale = node(model, "Mul")
            tanh.op_type = "Mul"
            tanh.input.append("output_scale")
            scale.op_type = "Tanh"
            del scale.input[1:]

        edits.append(("reversed_output_operations.onnx", reversed_output_operations, "order|unsupported output"))

        def disconnected_head(model):
            model.graph.input.append(helper.make_tensor_value_info("unrelated_features", TensorProto.FLOAT, [None, 4]))
            node(model, "Gemm").input[0] = "unrelated_features"

        edits.append(("disconnected_head.onnx", disconnected_head, "GRU|output head"))

        def disconnected_output(model):
            model.graph.output[0].name = "not_the_head_output"

        edits.append(("disconnected_output.onnx", disconnected_output, "does not reach"))

        def mix_lanes(model):
            effort = model.graph.output[0]
            model.graph.node.append(helper.make_node("Softmax", [effort.name], ["mixed_effort"], axis=0))
            effort.name = "mixed_effort"

        edits.append(("lane_mixing.onnx", mix_lanes, "unsupported output operation.*Softmax"))

        for filename, edit, message in edits:
            with self.subTest(filename=filename):
                path = self._mutate_gru(source, filename, edit)
                with self.assertRaisesRegex(ValueError, message):
                    ActuatorControlNeuralGRU(path)

    def test_accepts_identity_output_and_rejects_invalid_runtime_state(self):
        """Accept an Identity output tail and reject an unfinalized or mismatched state."""
        source = self._save_gru("linear_output.onnx", apply_tanh=False, output_scale=1.0)

        def append_identity(model):
            _, _, helper, _ = _onnx_modules()
            model.graph.node.append(helper.make_node("Identity", ["head"], ["identity_output"]))
            model.graph.output[0].name = "identity_output"

        path = self._mutate_gru(source, "identity_output.onnx", append_identity)
        case = self._make_case(path, 1)
        self._step(case)

        with self.assertRaisesRegex(ValueError, "device"):
            case.actuator.control.state(1, object())

        self._compute_direct(case, case.state_a.control_state, feedforward=case.control.bias_force)
        with self.assertRaisesRegex(ValueError, "next control state"):
            case.actuator.control.update_state(case.state_a.control_state, ActuatorControlNeuralGRU.State())

    def test_state_creation_rejects_unfinalized_and_empty_state(self):
        """Refuse to create state before finalize, and to reset a state with no hidden array."""
        drive = ActuatorControlNeuralGRU(self._save_gru("state_contract.onnx"))
        with self.assertRaisesRegex(RuntimeError, "finalized"):
            drive.state(1, self.device)
        with self.assertRaisesRegex(ValueError, "no hidden"):
            ActuatorControlNeuralGRU.State().reset()

    def test_implicit_path_forwards_declared_custom_inputs(self):
        """Hand a drive's declared inputs to prepare_implicit, as the explicit path does."""

        class _RecordingDrive(ActuatorControlPD):
            custom_inputs = ("bias_force",)
            seen = None
            finalize_kwargs = None

            def finalize(self, device, num_actuators, **kwargs):
                type(self).finalize_kwargs = kwargs
                super().finalize(device, num_actuators, **kwargs)

            def prepare_implicit(self, *args, custom_inputs=None, **kwargs):
                type(self).seen = custom_inputs
                return super().prepare_implicit(*args, **kwargs)

        device = self.device
        model = _build_pendulum(device)
        state, control = model.state(), model.control()
        oracle = JointSpaceResponse(model)
        actuator = Actuator(
            indices=wp.array([0], dtype=wp.uint32, device=device),
            control=_RecordingDrive(
                kp=wp.array([100.0], dtype=wp.float32, device=device),
                kd=wp.array([10.0], dtype=wp.float32, device=device),
            ),
        )
        actuator.set_effort_mode_implicit(response=oracle)

        bias = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=device)
        control.bias_force = bias
        oracle.refresh(state)
        control.joint_f.zero_()
        actuator.step(state, control, dt=0.01)

        self.assertEqual(_RecordingDrive.finalize_kwargs, {"requires_grad": False})
        self.assertIsNotNone(_RecordingDrive.seen)
        self.assertIs(_RecordingDrive.seen["bias_force"], bias)

        # The actuator leaves missing-input behavior to the drive.
        del control.bias_force
        actuator.step(state, control, dt=0.01)
        self.assertIsNone(_RecordingDrive.seen["bias_force"])

    def test_implicit_drive_without_custom_inputs_keyword_remains_compatible(self):
        """Keep drives using the previous prepare_implicit signature working."""

        class _LegacyDrive(ActuatorControlPD):
            prepared = False
            finalized = False

            def finalize(self, device, num_actuators):
                type(self).finalized = True
                super().finalize(device, num_actuators)

            def prepare_implicit(self, *args, inv_mass=None, device=None):
                type(self).prepared = True
                return super().prepare_implicit(*args, inv_mass=inv_mass, device=device)

        device = self.device
        model = _build_pendulum(device)
        state, control = model.state(), model.control()
        response = JointSpaceResponse(model)
        actuator = Actuator(
            indices=wp.array([0], dtype=wp.uint32, device=device),
            control=_LegacyDrive(
                kp=wp.array([100.0], dtype=wp.float32, device=device),
                kd=wp.array([10.0], dtype=wp.float32, device=device),
            ),
        )
        actuator.set_effort_mode_implicit(response=response)

        response.refresh(state)
        actuator.step(state, control, dt=0.01)

        self.assertTrue(_LegacyDrive.finalized)
        self.assertTrue(_LegacyDrive.prepared)

    def test_custom_input_name_comes_from_metadata(self):
        """Take the caller-supplied column's name from custom_inputs metadata."""
        metadata = self._metadata(("position", "qfrc_bias"))
        metadata["custom_inputs"] = ["qfrc_bias"]
        metadata["normalization"]["inputs"]["mean"]["qfrc_bias"] = -2.0
        metadata["normalization"]["inputs"]["std"]["qfrc_bias"] = 5.0
        case = self._make_case(self._save_gru("named_custom.onnx", metadata, input_size=2), 2)
        self.assertEqual(case.actuator.control.custom_inputs, ("qfrc_bias",))

        # The array is read under the name the checkpoint chose, not "bias_force".
        case.control.qfrc_bias = case.control.bias_force
        del case.control.bias_force

        effort, _ = self._step(case)

        np.testing.assert_allclose(effort, self._expected(metadata, case)[0], rtol=1e-5, atol=1e-6)

    def test_rejects_unknown_and_clashing_custom_inputs(self):
        """Reject a column that is neither built in nor declared, and a clashing declaration."""
        undeclared = self._metadata(("position", "mystery"))
        path = self._save_gru("undeclared.onnx", undeclared, input_size=2)
        with self.assertRaisesRegex(ValueError, "unsupported input_columns: mystery"):
            ActuatorControlNeuralGRU(path)

        unselected = self._metadata(("position",))
        unselected["custom_inputs"] = ["bias_force"]
        path = self._save_gru("unselected_custom.onnx", unselected, input_size=1)
        with self.assertRaisesRegex(ValueError, "custom_inputs must name columns in input_columns: bias_force"):
            ActuatorControlNeuralGRU(path)

        clashing = self._metadata(("position", "velocity"))
        clashing["custom_inputs"] = ["velocity"]
        path = self._save_gru("clashing.onnx", clashing, input_size=2)
        with self.assertRaisesRegex(ValueError, "may not reuse built-in feature names"):
            ActuatorControlNeuralGRU(path)

        too_many = self._metadata(("position",))
        too_many["custom_inputs"] = ["a", "b"]
        path = self._save_gru("too_many.onnx", too_many, input_size=1)
        with self.assertRaisesRegex(ValueError, "at most one custom input"):
            ActuatorControlNeuralGRU(path)

        for index, declared in enumerate(("bias_force", [1], [""], ["bias force"], ["class"])):
            malformed = self._metadata(("position",))
            malformed["custom_inputs"] = declared
            path = self._save_gru(f"malformed_{index}.onnx", malformed, input_size=1)
            with self.subTest(custom_inputs=declared), self.assertRaisesRegex(ValueError, "must be a list of valid"):
                ActuatorControlNeuralGRU(path)

    def test_step_replays_under_cuda_graph_capture(self):
        """Capture a GRU step into a CUDA graph and reproduce the eager effort on replay."""
        if not self.device.is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")

        case = self._make_case(self._save_gru("captured.onnx"), 2)
        eager, _ = self._step(case)

        # Deliberately no warm-up beyond the eager step above: finalize() is
        # responsible for populating Warp-NN's shape caches before capture.
        case.control.joint_f.zero_()
        with wp.ScopedCapture(self.device) as capture:
            case.actuator.step(case.state, case.control, case.state_a, case.state_b, dt=self.SAMPLE_DT)

        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(case.control.joint_f.numpy()[case.indices], eager, rtol=1e-5, atol=1e-6)

        # A second replay accumulates one more identical contribution, since
        # the states are not swapped and joint_f is scatter-added into.
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(case.control.joint_f.numpy()[case.indices], 2.0 * eager, rtol=1e-5, atol=1e-6)

    def test_input_containers_expose_required_fields(self):
        """Hand back empty containers with exactly the fields the actuator reads."""
        case = self._make_case(self._save_gru("container.onnx"), 2)

        sim_state = case.actuator.sim_state()
        sim_control = case.actuator.sim_control()
        self.assertEqual(sorted(type(sim_state).__slots__), ["joint_q", "joint_qd"])
        self.assertEqual(
            sorted(type(sim_control).__slots__),
            ["bias_force", "joint_act", "joint_f", "joint_target_q", "joint_target_qd"],
        )

        # A checkpoint that selects no custom column contributes no field.
        metadata = self._metadata(("position", "target_velocity"))
        without = self._make_case(self._save_gru("container_none.onnx", metadata, input_size=2), 2)
        self.assertFalse(hasattr(without.actuator.sim_control(), "bias_force"))
        self.assertIsNone(sim_state.joint_q)
        self.assertIsNone(sim_control.bias_force)

        with self.assertRaises(AttributeError):
            sim_state.joint_qq = case.state.joint_q

        # An unassigned field raises instead of reaching a kernel with None.
        sim_state.joint_qd = case.state.joint_qd
        with self.assertRaisesRegex(ValueError, "'joint_q' is None"):
            case.actuator.step(sim_state, case.control, case.state_a, case.state_b, dt=self.SAMPLE_DT)

        sim_state.joint_q = case.state.joint_q
        sim_state.joint_qd = case.state.joint_qd
        sim_control.joint_target_q = case.control.joint_target_q
        sim_control.joint_target_qd = case.control.joint_target_qd
        sim_control.joint_act = case.control.joint_act
        sim_control.joint_f = case.control.joint_f
        sim_control.bias_force = case.control.bias_force

        case.control.joint_f.zero_()
        case.actuator.step(sim_state, sim_control, case.state_a, case.state_b, dt=self.SAMPLE_DT)
        np.testing.assert_allclose(
            case.control.joint_f.numpy()[case.indices],
            self._expected(self._metadata(), case)[0],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_sim_control_may_be_an_object_or_a_mapping(self):
        """Read control and the drive's extra arrays from a namespace or from a dict."""
        case = self._make_case(self._save_gru("sources.onnx"), 2)
        expected = self._expected(self._metadata(), case)[0]

        as_dict = vars(case.control)
        for label, sim_control in (("namespace", case.control), ("dict", as_dict)):
            with self.subTest(sim_control=label):
                case.control.joint_f.zero_()
                case.state_a.reset()
                case.actuator.step(case.state, sim_control, case.state_a, case.state_b, dt=self.SAMPLE_DT)
                np.testing.assert_allclose(case.control.joint_f.numpy()[case.indices], expected, rtol=1e-5, atol=1e-6)

    def test_step_follows_the_array_the_sim_control_points_at(self):
        """Use the array the sim_control references now, not one seen on an earlier step."""
        case = self._make_case(self._save_gru("per_step.onnx"), 2)
        _, hidden_first = self._step(case)
        case.state_a, case.state_b = case.state_b, case.state_a

        # A different array object, substituted after a step has already run.
        case.bias_force = case.bias_force * -3.0
        case.control.bias_force = wp.array(case.bias_force, dtype=wp.float32, device=self.device)

        observed, _ = self._step(case)

        expected = self._expected(self._metadata(), case, hidden=hidden_first)[0]
        np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-6)

    def test_builder_registers_declared_arrays_on_control(self):
        """Register the declared array on Control and leave its values to the caller."""

        def build_model(model_path):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            link = builder.add_link()
            joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
            builder.add_articulation([joint])
            builder.add_actuator(
                ActuatorControlNeuralGRU,
                index=builder.joint_qd_start[joint],
                model_path=model_path,
            )
            return builder.finalize(device=self.device)

        model = build_model(self._save_gru("declared_only.onnx"))
        actuator = model.actuators[0]
        self.assertEqual(actuator.control.custom_inputs, ("bias_force",))
        self.assertEqual(actuator.control_feedforward_attr, "joint_act")

        control = model.control()
        self.assertTrue(hasattr(control, "bias_force"))
        self.assertEqual(control.bias_force.dtype, wp.float32)
        self.assertEqual(len(control.bias_force), model.joint_dof_count)
        self.assertFalse(hasattr(model.state(), "bias_force"))

        state = model.state()
        control.clear(model)
        control.bias_force.fill_(2.5)
        control.joint_f.zero_()
        a, b = actuator.state(), actuator.state()
        actuator.step(state, control, a, b, dt=self.SAMPLE_DT)
        self.assertTrue(np.isfinite(control.joint_f.numpy()).all())

        metadata = self._metadata(("position", "target_velocity"))
        without_bias = build_model(self._save_gru("declared_none.onnx", metadata))
        self.assertEqual(without_bias.actuators[0].control.custom_inputs, ())

    @requires("pxr.Usd")
    def test_model_builder_constructs_relative_onnx_usd_actuator(self):
        """Construct a finalized GRU actuator from a relative USD asset path."""
        model_path = self._save_gru("builder_gru.onnx")
        stage_path = self._write_single_joint_gru_usd(model_path, "builder_gru.usda")

        builder = newton.ModelBuilder()
        result = builder.add_usd(stage_path, floating=False, load_visual_shapes=False)
        self.assertEqual(result["actuator_count"], 1)
        # This test covers actuator parsing, not the OpenUSD package-dependent
        # articulation discovery performed by LoadUsdPhysicsFromRange.
        joint_index = builder.joint_label.index("/World/Robot/Joint")
        builder.add_articulation([joint_index], label="/World/Robot")
        model = builder.finalize(device=self.device)
        self.assertIsInstance(model.actuators[0].control, ActuatorControlNeuralGRU)
        self.assertEqual(model.actuators[0].control_feedforward_attr, "joint_act")
        self.assertEqual(model.actuators[0].control.custom_inputs, ("bias_force",))
        self.assertTrue(hasattr(model.control(), "bias_force"))
        self.assertFalse(hasattr(model.state(), "bias_force"))

    def test_builder_groups_equal_model_paths(self):
        """Accumulate actuators sharing one checkpoint into a single vectorized group."""
        shared_path = self._save_gru("shared.onnx")
        distinct_path = self._save_gru("distinct.onnx", rng_seed=2026)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        links = [builder.add_link() for _ in range(3)]
        joints = [
            builder.add_joint_revolute(parent=-1 if i == 0 else links[i - 1], child=link, axis=newton.Axis.Z)
            for i, link in enumerate(links)
        ]
        builder.add_articulation(joints)
        dofs = [builder.joint_qd_start[joint] for joint in joints]
        builder.add_actuator(ActuatorControlNeuralGRU, index=dofs[0], model_path=shared_path)
        builder.add_actuator(ActuatorControlNeuralGRU, index=dofs[1], model_path=shared_path)
        builder.add_actuator(ActuatorControlNeuralGRU, index=dofs[2], model_path=distinct_path)

        model = builder.finalize(device=self.device)

        self.assertEqual(len(model.actuators), 2)
        by_path = {actuator.control.model_path: actuator for actuator in model.actuators}
        self.assertEqual(by_path[shared_path].num_actuators, 2)
        self.assertEqual(by_path[distinct_path].num_actuators, 1)

    @requires("pxr.Usd")
    def test_usd_dispatches_onnx_asset_to_gru(self):
        """Dispatch a USD actuator prim with gru model_type to ActuatorControlNeuralGRU."""
        from pxr import Sdf

        model_path = self._save_gru("usd_gru.onnx")
        stage_path = os.path.join(self._tmp_dir, "gru.usda")
        stage = Usd.Stage.CreateNew(stage_path)
        stage.DefinePrim("/World/Joint", "PhysicsRevoluteJoint")
        stage.DefinePrim("/World/PhysicsScene", "PhysicsScene")
        prim = stage.DefinePrim("/World/Actuator", "NewtonActuator")
        schemas = Sdf.TokenListOp()
        schemas.prependedItems = ["NewtonNeuralControlAPI"]
        prim.SetMetadata("apiSchemas", schemas)
        prim.CreateRelationship("newton:targets").SetTargets([Sdf.Path("/World/Joint")])
        prim.CreateAttribute("newton:modelPath", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(os.path.basename(model_path))
        )
        stage.GetRootLayer().Save()

        parsed = parse_actuator_prim(prim)

        self.assertEqual(parsed.control_class, ActuatorControlNeuralGRU)
        self.assertEqual(os.path.realpath(parsed.control_kwargs["model_path"]), os.path.realpath(model_path))

    def test_gru_implicit_linearized(self):
        """Linearize a stacked GRU for the implicit solve across recurrent steps."""
        device = self.device
        h = self.SAMPLE_DT
        q0, qd0, target, target_vel = 0.2, 0.3, 1.0, -0.4
        metadata = self._metadata(self.ALL_FEATURES)

        model = _build_pendulum(device)
        state = model.state()
        state.joint_q.assign(np.array([q0], dtype=np.float32))
        state.joint_qd.assign(np.array([qd0], dtype=np.float32))
        control = model.control()
        control.joint_target_q.assign(np.array([target], dtype=np.float32))
        control.joint_target_qd.assign(np.array([target_vel], dtype=np.float32))
        control.bias_force = wp.full(1, 0.7, dtype=wp.float32, device=device)

        path = self._save_gru("implicit_gru.onnx", metadata=metadata, layer_count=2)
        drive = ActuatorControlNeuralGRU(path)
        response = JointSpaceResponse(model)
        actuator = Actuator(indices=wp.array([0], dtype=wp.uint32, device=device), control=drive)

        self.assertIsNone(drive._lin_params)
        self.assertFalse(drive._net_input.requires_grad)
        actuator.set_effort_mode_implicit(response=response)
        # Reusing the same configuration must preserve the first solver's binding.
        Actuator(indices=actuator.indices, control=drive)
        response.refresh(state)
        sa, sb = actuator.state(), actuator.state()
        reference = types.SimpleNamespace(
            position=state.joint_q.numpy(),
            velocity=state.joint_qd.numpy(),
            target=control.joint_target_q.numpy(),
            target_velocity=control.joint_target_qd.numpy(),
            bias_force=control.bias_force.numpy(),
            indices=np.array([0]),
            pos_indices=np.array([0]),
            target_indices=np.array([0]),
            target_vel_indices=np.array([0]),
            network=self._networks[path],
        )
        alpha = _response_at_state(model, state)[0, 0]
        for step in range(2):
            incoming_hidden = sa.control_state.hidden.numpy()
            expected_tau0, expected_hidden = self._expected(metadata, reference, hidden=incoming_hidden)
            control.joint_f.zero_()
            actuator.step(state, control, sa, sb, dt=h)

            with self.subTest(step=step):
                tau0, a, b, pq0, pqd0 = (float(v) for v in drive._lin_params.numpy()[0])
                self.assertAlmostEqual(pq0, q0, delta=1e-6)
                self.assertAlmostEqual(pqd0, qd0, delta=1e-6)
                self.assertGreater(abs(a) + abs(b), 0.0)
                self.assertAlmostEqual(tau0, float(expected_tau0[0]), delta=1e-5)
                expected = (tau0 + a * h * pqd0) / (1.0 - alpha * h * (a * h + b))
                self.assertAlmostEqual(float(control.joint_f.numpy()[0]), expected, delta=abs(expected) * 1e-3 + 1e-6)
                np.testing.assert_allclose(sb.control_state.hidden.numpy(), expected_hidden, rtol=1e-5, atol=1e-6)

                eps = 1e-3
                for field, raw_slope, packed_slope in (
                    ("position", drive._dtau_dq, a),
                    ("velocity", drive._dtau_dqd, b),
                ):
                    values = getattr(reference, field)
                    original = float(values[0])
                    values[0] = original + eps
                    plus = self._expected(metadata, reference, hidden=incoming_hidden)[0][0]
                    values[0] = original - eps
                    minus = self._expected(metadata, reference, hidden=incoming_hidden)[0][0]
                    values[0] = original
                    finite_difference = float(plus - minus) / (2.0 * eps)
                    slope = float(raw_slope.numpy()[0])
                    self.assertAlmostEqual(slope, finite_difference, delta=abs(finite_difference) * 0.02 + 1e-3)
                    self.assertAlmostEqual(packed_slope, slope, delta=1e-6)

            sa, sb = sb, sa


@requires("onnx", "warp_nn")
class TestActuatorControlNeuralMLP(unittest.TestCase):
    """ActuatorControlNeuralMLP - load via model_path, call compute() directly."""

    def setUp(self):
        self.device = wp.get_device()
        self._tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _save_mlp(
        self,
        weights: np.ndarray,
        bias: np.ndarray,
        filename: str = "mlp.onnx",
        metadata: dict | None = None,
        batch_dim: int | None = None,
    ) -> str:
        path = os.path.join(self._tmp_dir, filename)
        _build_mlp_onnx(path, weights, bias, metadata, batch_dim=batch_dim)
        return path

    def test_compute(self):
        """Constant-bias network produces known output; history rolls after update_state."""
        weights = np.zeros((1, 2), dtype=np.float32)
        bias = np.array([42.0], dtype=np.float32)
        path = self._save_mlp(weights, bias)
        n = 1
        ctrl = ActuatorControlNeuralMLP(model_path=path)
        ctrl.finalize(self.device, n)
        state_a = ctrl.state(n, self.device)
        state_b = ctrl.state(n, self.device)

        indices = wp.array([0], dtype=wp.uint32, device=self.device)
        positions = wp.zeros(n, dtype=wp.float32, device=self.device)
        velocities = wp.zeros(n, dtype=wp.float32, device=self.device)
        target_pos = wp.array([1.0], dtype=wp.float32, device=self.device)
        target_vel = wp.zeros(n, dtype=wp.float32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)

        ctrl.compute(
            positions,
            velocities,
            target_pos,
            target_vel,
            None,
            indices,
            indices,
            indices,
            indices,
            forces,
            state_a,
            0.01,
            self.device,
        )
        self.assertAlmostEqual(forces.numpy()[0], 42.0, places=3)

        ctrl.update_state(state_a, state_b)
        self.assertAlmostEqual(
            float(state_b.pos_error_history.numpy()[0, 0]),
            1.0,
            places=4,
            msg="history should contain pos error from current step",
        )

    def test_velocity_input_is_raw_joint_velocity(self):
        """Network receives raw joint velocity, not velocity error (target_vel must not affect it)."""
        weights = np.array([[0.0, 1.0]], dtype=np.float32)  # output = velocity feature
        bias = np.zeros((1,), dtype=np.float32)
        path = self._save_mlp(weights, bias)
        n = 1
        ctrl = ActuatorControlNeuralMLP(model_path=path)
        ctrl.finalize(self.device, n)
        state_a = ctrl.state(n, self.device)
        state_b = ctrl.state(n, self.device)

        q, qd = 0.5, 2.0
        target_q, target_qd = q, 5.0  # zero pos error; target_qd must not enter the network input
        expected = weights[0, 0] * (target_q - q) + weights[0, 1] * qd + bias[0]

        indices = wp.array([0], dtype=wp.uint32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)
        ctrl.compute(
            wp.array([q], dtype=wp.float32, device=self.device),
            wp.array([qd], dtype=wp.float32, device=self.device),
            wp.array([target_q], dtype=wp.float32, device=self.device),
            wp.array([target_qd], dtype=wp.float32, device=self.device),
            None,
            indices,
            indices,
            indices,
            indices,
            forces,
            state_a,
            0.01,
            self.device,
        )
        self.assertAlmostEqual(forces.numpy()[0], expected, places=3, msg="input must be joint velocity, not vel error")

        ctrl.update_state(state_a, state_b)
        self.assertAlmostEqual(
            float(state_b.vel_history.numpy()[0, 0]),
            qd,
            places=4,
            msg="history should contain raw joint velocity from current step",
        )

    def test_metadata_scales(self):
        """Metadata effort_scale is applied to the network output."""
        weights = np.zeros((1, 2), dtype=np.float32)
        bias = np.array([10.0], dtype=np.float32)
        path = self._save_mlp(weights, bias, metadata={"effort_scale": 3.0})

        n = 1
        ctrl = ActuatorControlNeuralMLP(model_path=path)
        self.assertAlmostEqual(ctrl.effort_scale, 3.0)
        ctrl.finalize(self.device, n)
        state_a = ctrl.state(n, self.device)

        indices = wp.array([0], dtype=wp.uint32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)
        ctrl.compute(
            wp.zeros(n, dtype=wp.float32, device=self.device),
            wp.zeros(n, dtype=wp.float32, device=self.device),
            wp.array([1.0], dtype=wp.float32, device=self.device),
            wp.zeros(n, dtype=wp.float32, device=self.device),
            None,
            indices,
            indices,
            indices,
            indices,
            forces,
            state_a,
            0.01,
            self.device,
        )
        self.assertAlmostEqual(forces.numpy()[0], 30.0, places=3, msg="bias=10 * effort_scale=3 -> 30")

    def test_corrupt_single_metadata_property_raises(self):
        """A corrupt JSON metadata blob must not silently fall back to defaults."""
        weights = np.zeros((1, 2), dtype=np.float32)
        bias = np.zeros((1,), dtype=np.float32)
        path = self._save_mlp(weights, bias, metadata={"effort_scale": 1.0})

        onnx_mod, _, _, _ = _onnx_modules()
        model = onnx_mod.load(path)
        model.metadata_props[0].value = "{"
        onnx_mod.save(model, path)

        with self.assertRaisesRegex(ValueError, "Invalid JSON.*metadata.*mlp.onnx"):
            ActuatorControlNeuralMLP(model_path=path)

    def test_non_mapping_single_metadata_property_raises(self):
        weights = np.zeros((1, 2), dtype=np.float32)
        bias = np.zeros((1,), dtype=np.float32)
        path = self._save_mlp(weights, bias, metadata={"effort_scale": 1.0})

        onnx_mod, _, _, _ = _onnx_modules()
        model = onnx_mod.load(path)
        model.metadata_props[0].value = json.dumps(["not", "a", "mapping"])
        onnx_mod.save(model, path)

        with self.assertRaisesRegex(ValueError, "mlp.onnx.*expected a JSON object"):
            ActuatorControlNeuralMLP(model_path=path)

    def test_invalid_scale_metadata_names_key_and_path(self):
        weights = np.zeros((1, 2), dtype=np.float32)
        bias = np.zeros((1,), dtype=np.float32)
        path = self._save_mlp(weights, bias, metadata={"effort_scale": None})

        with self.assertRaisesRegex(ValueError, "effort_scale.*mlp.onnx"):
            ActuatorControlNeuralMLP(model_path=path)

        path = self._save_mlp(weights, bias, filename="zero_scale.onnx", metadata={"effort_scale": 0.0})
        with self.assertRaisesRegex(ValueError, "effort_scale.*zero_scale.onnx"):
            ActuatorControlNeuralMLP(model_path=path)

    def test_finalize_fixed_batch_onnx_with_multiple_actuators(self):
        """Preserve inference when fixed export and actuator batch sizes differ."""
        weights = np.array([[2.0, 0.0]], dtype=np.float32)
        bias = np.array([1.0], dtype=np.float32)
        for batch_dim in (1, 3):
            for n in (1, 3):
                with self.subTest(batch_dim=batch_dim, num_actuators=n):
                    path = self._save_mlp(weights, bias, filename="fixed_batch_mlp.onnx", batch_dim=batch_dim)

                    ctrl = ActuatorControlNeuralMLP(model_path=path)
                    ctrl.finalize(self.device, n)
                    self.assertEqual(ctrl._net_input.shape, (n, 2))
                    self.assertEqual(
                        ctrl._network({ctrl._net_input_name: ctrl._net_input})[ctrl._net_output_name].shape, (n, 1)
                    )

                    indices = wp.array(np.arange(n, dtype=np.uint32), dtype=wp.uint32, device=self.device)
                    forces = wp.zeros(n, dtype=wp.float32, device=self.device)
                    ctrl.compute(
                        wp.zeros(n, dtype=wp.float32, device=self.device),
                        wp.zeros(n, dtype=wp.float32, device=self.device),
                        wp.array(np.arange(1, n + 1, dtype=np.float32), dtype=wp.float32, device=self.device),
                        wp.zeros(n, dtype=wp.float32, device=self.device),
                        None,
                        indices,
                        indices,
                        indices,
                        indices,
                        forces,
                        ctrl.state(n, self.device),
                        0.01,
                        self.device,
                    )
                    np.testing.assert_allclose(
                        forces.numpy(), 2.0 * np.arange(1, n + 1, dtype=np.float32) + 1.0, rtol=1e-5
                    )

    def test_fixed_batch_external_weights_preserve_checkpoint(self):
        """Rebatch external ONNX weights without editing files or breaking capture."""
        onnx, _, _, _ = _onnx_modules()
        weights = np.array([[2.0, 3.0]], dtype=np.float32)
        bias = np.array([1.0], dtype=np.float32)
        path = self._save_mlp(weights, bias, batch_dim=1)
        model = onnx.load(path)
        onnx.save_model(
            model,
            path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.bin",
            size_threshold=0,
        )
        files = (Path(path), Path(self._tmp_dir) / "weights.bin")
        original = [file.read_bytes() for file in files]

        drive = ActuatorControlNeuralMLP(model_path=path)
        drive.finalize(self.device, 3)
        inputs = np.array([[1.0, 2.0], [-1.0, 0.5], [0.0, 4.0]], dtype=np.float32)
        drive._net_input.assign(inputs)
        arguments = {drive._net_input_name: drive._net_input}
        if self.device.is_cuda:
            with wp.ScopedCapture(device=self.device) as capture:
                outputs = drive._network(arguments)
            wp.capture_launch(capture.graph)
        else:
            outputs = drive._network(arguments)
        np.testing.assert_allclose(outputs[drive._net_output_name].numpy(), inputs @ weights.T + bias)
        self.assertEqual([file.read_bytes() for file in files], original)
        self.assertEqual(onnx.load(path).graph.input[0].type.tensor_type.shape.dim[0].dim_value, 1)

    def test_neural_mlp_implicit_linear_net(self):
        """A 1-layer (linear) neural drive solves implicitly, exact.

        For a linear net (tau = w0*pos_err + w1*vel_err + b) the linearization is
        the net itself, so the solve matches the analytic Stable-PD solution with
        kp = w0, kd = w1, const = b.
        """
        device = wp.get_device()
        h = 0.01
        w0, w1, b = 400.0, 8.0, 2.5
        q0, target = 0.2, 1.0

        model = _build_pendulum(device)
        state = model.state()
        state.joint_q.assign(np.array([q0], dtype=np.float32))
        control = model.control()
        control.joint_target_q.assign(np.array([target], dtype=np.float32))

        path = self._save_mlp(
            np.array([[w0, w1]], dtype=np.float32), np.array([b], dtype=np.float32), filename="implicit_linear.onnx"
        )
        drive = ActuatorControlNeuralMLP(model_path=path)
        response = JointSpaceResponse(model)
        actuator = Actuator(
            indices=wp.array([0], dtype=wp.uint32, device=device),
            control=drive,
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )
        actuator.set_effort_mode_implicit(response=response)
        self.assertTrue(actuator.is_graphable())

        response.refresh(state)
        state_a, state_b = actuator.state(), actuator.state()
        control.joint_f.zero_()
        actuator.step(state, control, state_a, state_b, dt=h)

        alpha = _response_at_state(model, state)[0, 0]
        e_q = target - q0
        expected_tau = (w0 * e_q + b) / (1.0 - alpha * h * w1 + alpha * h * h * w0)
        self.assertAlmostEqual(control.joint_f.numpy()[0], expected_tau, delta=abs(expected_tau) * 1e-4)

        # Same step under graph capture, with no warm-up: the per-step wp.Tape
        # backward and the network's gradient buffers must both be capture-safe.
        if device.is_cuda:
            fresh = ActuatorControlNeuralMLP(model_path=path)
            captured = Actuator(
                indices=wp.array([0], dtype=wp.uint32, device=device),
                control=fresh,
                control_target_pos_attr="joint_target_q",
                control_target_vel_attr="joint_target_qd",
            )
            captured.set_effort_mode_implicit(response=response)
            cap_a, cap_b = captured.state(), captured.state()
            control.joint_f.zero_()
            with wp.ScopedCapture() as capture:
                captured.step(state, control, cap_a, cap_b, dt=h)
            wp.capture_launch(capture.graph)
            self.assertAlmostEqual(control.joint_f.numpy()[0], expected_tau, delta=abs(expected_tau) * 1e-4)

    def test_neural_mlp_implicit_multi_dof_uses_per_dof_response(self):
        """Each DOF must be capped with its own inverse mass, not DOF 0's.

        The Jacobian guard scales a network's slopes using that DOF's response
        ``alpha_i``. Every other implicit neural test is single-DOF, so the
        per-slot gather always reads index 0 and a wrong local index is
        invisible. Here a velocity-only net is made stiff enough that the guard
        binds on a coupled two-link chain, where the two DOFs have different
        ``alpha``: the capped slope is ``0.9 / (dt * alpha_i)``, so using the
        wrong one changes the answer.
        """
        device = wp.get_device()
        h = 0.01
        w0, w1, bias = 0.0, 400.0, 1.5
        margin = ActuatorControlNeuralMLP.IMPLICIT_JACOBIAN_MARGIN
        q0 = np.array([0.0, 0.0], dtype=np.float32)
        qd0 = np.array([3.0, -2.0], dtype=np.float32)

        model = _build_two_link(device)
        state = model.state()
        state.joint_q.assign(q0)
        state.joint_qd.assign(qd0)
        control = model.control()
        control.joint_target_q.assign(np.zeros(2, dtype=np.float32))

        path = self._save_mlp(
            np.array([[w0, w1]], dtype=np.float32),
            np.array([bias], dtype=np.float32),
            filename="implicit_multidof.onnx",
        )
        response = JointSpaceResponse(model)
        actuator = Actuator(
            indices=wp.array([0, 1], dtype=wp.uint32, device=device),
            control=ActuatorControlNeuralMLP(model_path=path),
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )
        actuator.set_effort_mode_implicit(response=response)

        response.refresh(state)
        state_a, state_b = actuator.state(), actuator.state()
        control.joint_f.zero_()
        actuator.step(state, control, state_a, state_b, dt=h)

        response_matrix = _response_at_state(model, state)
        alpha = np.diag(response_matrix)
        # Guard: slope = a*dt + b is capped to (1 - margin) / (dt * alpha_i).
        slope = -w0 * h + w1
        limit = (1.0 - margin) / (h * alpha)
        self.assertTrue(np.all(slope > limit), "the guard must bind for this test to mean anything")
        self.assertGreater(abs(limit[0] - limit[1]), 1e-3 * abs(limit[0]), "the two DOFs must differ")
        b_capped = w1 * (limit / slope)

        # Affine law: (I - h*diag(b_capped) @ A) p = h*tau0, and effort = p/h.
        tau0 = w1 * qd0 + bias
        p = np.linalg.solve(np.eye(2) - h * (b_capped[:, None] * response_matrix), h * tau0)
        np.testing.assert_allclose(control.joint_f.numpy(), p / h, rtol=2e-3, atol=1e-4)

    def test_neural_mlp_implicit_nonlinear_linearized(self):
        """A nonlinear neural drive enters the solve as a linearization.

        Builds a 2-layer ELU net. Implicit actuation linearizes it once about the
        current state, ``tau ~= tau0 + a*(q-q0) + b*(qd-qd0)`` with
        ``a = d(tau)/dq``, ``b = d(tau)/dqd``, then solves the resulting linear
        Stable-PD system exactly. The solved effort must match the closed-form
        solution of that linear system.
        """
        device = wp.get_device()
        h = 0.01
        q0, qd0, target = 0.2, 0.0, 1.0

        rng = np.random.default_rng(0)
        w1 = (rng.standard_normal((4, 2)) * 3.0).astype(np.float32)
        b1 = (rng.standard_normal(4) * 0.5).astype(np.float32)
        w2 = (rng.standard_normal((1, 4)) * 4.0).astype(np.float32)
        b2 = np.array([3.0], dtype=np.float32)

        def net_np(e_q: float, e_qd: float) -> float:
            x = np.array([e_q, e_qd], dtype=np.float32)
            hl = w1 @ x + b1
            a = np.where(hl >= 0.0, hl, np.exp(hl) - 1.0)  # ELU, alpha=1
            return float((w2 @ a + b2)[0])

        def dnet_np(e_q: float, e_qd: float) -> tuple[float, float]:
            # d(net)/d(e_q), d(net)/d(e_qd); ELU'(x) = 1 (x>=0) else exp(x)
            hl = w1 @ np.array([e_q, e_qd], dtype=np.float32) + b1
            elu_p = np.where(hl >= 0.0, 1.0, np.exp(hl))
            g = w2[0] * elu_p  # (4,)
            return float(g @ w1[:, 0]), float(g @ w1[:, 1])

        model = _build_pendulum(device)
        state = model.state()
        state.joint_q.assign(np.array([q0], dtype=np.float32))
        state.joint_qd.assign(np.array([qd0], dtype=np.float32))
        control = model.control()
        control.joint_target_q.assign(np.array([target], dtype=np.float32))
        alpha = _response_at_state(model, state)[0, 0]

        # Linearize tau(q, qd) = net(target - q, qd) about (q0, qd0). The first
        # feature is a position error, so the chain rule negates its slope; the
        # second is the raw velocity, so its slope carries through unchanged:
        #   a = d(tau)/dq = -d(net)/d(feat_pos),  b = d(tau)/dqd = +d(net)/d(feat_vel).
        tau0 = net_np(target - q0, qd0)
        dneq, dneqd = dnet_np(target - q0, qd0)
        a, b = -dneq, dneqd
        # Solve p/h from p = h*(tau0 + a*(q(p)-q0) + b*(qd(p)-qd0)),
        #   qd(p) = qd0 + alpha*p, q(p) = q0 + h*qd(p).
        expected_tau = (tau0 + a * h * qd0) / (1.0 - alpha * h * (a * h + b))

        path = os.path.join(self._tmp_dir, "implicit_nonlinear.onnx")
        _build_elu_mlp_onnx(path, w1, b1, w2, b2)
        drive = ActuatorControlNeuralMLP(model_path=path)
        response = JointSpaceResponse(model)
        actuator = Actuator(
            indices=wp.array([0], dtype=wp.uint32, device=device),
            control=drive,
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )
        actuator.set_effort_mode_implicit(response=response)
        response.refresh(state)
        sa, sb = actuator.state(), actuator.state()
        control.joint_f.zero_()
        actuator.step(state, control, sa, sb, dt=h)
        self.assertAlmostEqual(float(control.joint_f.numpy()[0]), expected_tau, delta=abs(expected_tau) * 3e-3)


@requires("onnx", "warp_nn")
class TestActuatorControlNeuralLSTM(unittest.TestCase):
    """ActuatorControlNeuralLSTM - load via model_path, call compute() directly."""

    def setUp(self):
        self.device = wp.get_device()
        self._tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _save_lstm(self, filename: str = "lstm.onnx", hidden: int = 8, metadata: dict | None = None) -> str:
        path = os.path.join(self._tmp_dir, filename)
        _build_lstm_onnx(path, hidden_size=hidden, num_layers=1, metadata=metadata)
        return path

    def test_finalize_fixed_batch_onnx(self):
        """Preserve LSTM inference with individually fixed input batch axes."""
        onnx_mod, _, _, _ = _onnx_modules()
        dynamic_path = self._save_lstm(filename="dynamic_lstm.onnx")
        for input_names in (("input",), ("h_in",), ("c_in",), ("input", "h_in", "c_in")):
            path = self._save_lstm()
            model = onnx_mod.load(path)
            for value in model.graph.input:
                if value.name in input_names:
                    value.type.tensor_type.shape.dim[1].dim_value = 1
            onnx_mod.save(model, path)
            for n in (1, 3):
                with self.subTest(input_names=input_names, num_actuators=n):
                    ctrl = ActuatorControlNeuralLSTM(model_path=path)
                    ctrl.finalize(self.device, n)
                    reference = ActuatorControlNeuralLSTM(model_path=dynamic_path)
                    reference.finalize(self.device, n)
                    inputs = {
                        "input": wp.ones((1, n, 2), dtype=wp.float32, device=self.device),
                        "h_in": wp.zeros((1, n, 8), dtype=wp.float32, device=self.device),
                        "c_in": wp.zeros((1, n, 8), dtype=wp.float32, device=self.device),
                    }
                    outputs = ctrl._network(inputs)
                    expected = reference._network(inputs)
                    self.assertEqual(outputs["output"].shape, (n, 1))
                    self.assertEqual(outputs["h_out"].shape, (1, n, 8))
                    self.assertEqual(outputs["c_out"].shape, (1, n, 8))
                    for name in outputs:
                        np.testing.assert_allclose(outputs[name].numpy(), expected[name].numpy(), rtol=1e-5, atol=1e-6)

    def test_finalize_preserves_symbolic_sequence_length(self):
        """Keep a symbolic LSTM sequence axis independent of the actuator batch."""
        onnx_mod, _, _, _ = _onnx_modules()
        path = self._save_lstm()
        model = onnx_mod.load(path)
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "sequence"
        # Exercise adaptation of a fixed state batch alongside a symbolic sequence.
        model.graph.input[1].type.tensor_type.shape.dim[1].dim_value = 1
        onnx_mod.save(model, path)
        original = Path(path).read_bytes()

        ctrl = ActuatorControlNeuralLSTM(model_path=path)
        ctrl.finalize(self.device, 3)
        inputs = {
            "input": wp.ones((1, 3, 2), dtype=wp.float32, device=self.device),
            "h_in": wp.zeros((1, 3, 8), dtype=wp.float32, device=self.device),
            "c_in": wp.zeros((1, 3, 8), dtype=wp.float32, device=self.device),
        }
        if self.device.is_cuda:
            with wp.ScopedCapture(device=self.device) as capture:
                outputs = ctrl._network(inputs)
            wp.capture_launch(capture.graph)
        else:
            outputs = ctrl._network(inputs)
        self.assertEqual(outputs["output"].shape, (3, 1))
        self.assertTrue(np.all(np.isfinite(outputs["output"].numpy())))
        self.assertEqual(Path(path).read_bytes(), original)

    def _run_lstm_compute(self, ctrl: ActuatorControlNeuralLSTM) -> None:
        n = 1
        ctrl.finalize(self.device, n)

        state_a = ctrl.state(n, self.device)
        state_b = ctrl.state(n, self.device)
        np.testing.assert_array_equal(state_a.hidden.numpy(), 0.0)

        indices = wp.array([0], dtype=wp.uint32, device=self.device)
        positions = wp.zeros(n, dtype=wp.float32, device=self.device)
        velocities = wp.array([1.0], dtype=wp.float32, device=self.device)
        target_pos = wp.array([1.0], dtype=wp.float32, device=self.device)
        target_vel = wp.zeros(n, dtype=wp.float32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)

        ctrl.compute(
            positions,
            velocities,
            target_pos,
            target_vel,
            None,
            indices,
            indices,
            indices,
            indices,
            forces,
            state_a,
            0.01,
            self.device,
        )
        ctrl.update_state(state_a, state_b)

        self.assertNotAlmostEqual(forces.numpy()[0], 0.0, places=5, msg="LSTM should produce non-zero force")
        self.assertTrue(np.any(state_b.hidden.numpy() != 0.0), "hidden state should evolve")
        return forces.numpy()[0]

    def test_compute(self):
        path = self._save_lstm()
        ctrl = ActuatorControlNeuralLSTM(model_path=path)
        self._run_lstm_compute(ctrl)

    def test_metadata_scales(self):
        metadata = {"pos_scale": 2.0, "vel_scale": 0.5, "effort_scale": 10.0}
        path = self._save_lstm(metadata=metadata)

        ctrl = ActuatorControlNeuralLSTM(model_path=path)
        self.assertAlmostEqual(ctrl.pos_scale, 2.0)
        self.assertAlmostEqual(ctrl.vel_scale, 0.5)
        self.assertAlmostEqual(ctrl.effort_scale, 10.0)

        self._run_lstm_compute(ctrl)

    def test_invalid_scale_metadata_names_key_and_path(self):
        path = self._save_lstm(filename="invalid_lstm.onnx", metadata={"vel_scale": float("inf")})

        with self.assertRaisesRegex(ValueError, "vel_scale.*invalid_lstm.onnx"):
            ActuatorControlNeuralLSTM(model_path=path)

    def test_neural_lstm_implicit_linearized(self):
        """The LSTM enters the implicit solve as a per-step linearization.

        A pack with zero slopes is the failure to watch for: it makes the law
        the constant ``tau0``, which reduces the solve to the explicit impulse
        while still paying for the Newton loop, and no assertion on the solved
        effort alone would notice.
        """
        device = wp.get_device()
        h = 0.01
        q0, qd0, target = 0.2, 0.0, 1.0

        model = _build_pendulum(device)
        state = model.state()
        state.joint_q.assign(np.array([q0], dtype=np.float32))
        state.joint_qd.assign(np.array([qd0], dtype=np.float32))
        control = model.control()
        control.joint_target_q.assign(np.array([target], dtype=np.float32))

        path = self._save_lstm(filename="implicit_lstm.onnx", metadata={"effort_scale": 10.0})
        drive = ActuatorControlNeuralLSTM(model_path=path)
        response = JointSpaceResponse(model)
        actuator = Actuator(
            indices=wp.array([0], dtype=wp.uint32, device=device),
            control=drive,
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )

        actuator.set_effort_mode_implicit(response=response)
        response.refresh(state)
        sa, sb = actuator.state(), actuator.state()
        control.joint_f.zero_()
        actuator.step(state, control, sa, sb, dt=h)

        pack = drive._lin_params.numpy()
        self.assertEqual(pack.shape[1], 5)  # [tau0, a, b, q0, qd0]
        tau0, a, b, pq0, pqd0 = (float(v) for v in pack[0])
        self.assertAlmostEqual(pq0, q0, delta=1e-6)
        self.assertAlmostEqual(pqd0, qd0, delta=1e-6)
        self.assertGreater(abs(a) + abs(b), 0.0)  # not a constant law

        # The solve must match the closed form of the affine law it was handed.
        alpha = _response_at_state(model, state)[0, 0]
        expected = (tau0 + a * h * pqd0) / (1.0 - alpha * h * (a * h + b))
        tau = float(control.joint_f.numpy()[0])
        self.assertTrue(np.isfinite(tau))
        self.assertAlmostEqual(tau, expected, delta=abs(expected) * 1e-3 + 1e-6)
        self.assertTrue(np.any(sb.control_state.hidden.numpy() != 0.0))

        # Finite differences of the drive's own output pin the sign and the
        # scaling of the slopes. They are compared against the raw slopes, not
        # the packed ones, which may be scaled down to bound the Jacobian.
        actuator.set_effort_mode_explicit()

        def explicit_tau(q_val: float, qd_val: float) -> float:
            state.joint_q.assign(np.array([q_val], dtype=np.float32))
            state.joint_qd.assign(np.array([qd_val], dtype=np.float32))
            control.joint_f.zero_()
            actuator.step(state, control, actuator.state(), actuator.state(), dt=h)
            return float(control.joint_f.numpy()[0])

        eps = 1e-3
        fd_dq = (explicit_tau(q0 + eps, qd0) - explicit_tau(q0 - eps, qd0)) / (2.0 * eps)
        fd_dqd = (explicit_tau(q0, qd0 + eps) - explicit_tau(q0, qd0 - eps)) / (2.0 * eps)
        self.assertAlmostEqual(float(drive._dtau_dq.numpy()[0]), fd_dq, delta=abs(fd_dq) * 0.02 + 1e-3)
        self.assertAlmostEqual(float(drive._dtau_dqd.numpy()[0]), fd_dqd, delta=abs(fd_dqd) * 0.02 + 1e-3)


class _TorchCheckpointTestMixin:
    """Shared helpers for saving pt2 torch checkpoints."""

    def setUp(self):
        import torch

        self.device = wp.get_device()
        if self.device.is_cuda and not torch.cuda.is_available():
            self.skipTest("Torch not compiled with CUDA support")
        self.torch = torch
        self._torch_dev = torch.device(f"cuda:{self.device.ordinal}" if self.device.is_cuda else "cpu")
        self._tmp_dir = tempfile.mkdtemp()
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.filterwarnings("ignore", "Torch neural-control checkpoints", NewtonDeprecationWarning)

    def tearDown(self):
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _export_pt2(
        self,
        net: Any,
        example_inputs: tuple[Any, ...],
        dynamic_shapes: tuple[Any, ...] | None,
        filename: str,
        metadata: dict | None = None,
    ) -> str:
        path = os.path.join(self._tmp_dir, filename)
        net.eval()
        exported = self.torch.export.export(net, example_inputs, dynamic_shapes=dynamic_shapes)
        extra = {"metadata.json": json.dumps(metadata)} if metadata else None
        self.torch.export.save(exported, path, extra_files=extra)
        return path


@requires("torch")
class TestActuatorControlNeuralMLPTorchFormats(_TorchCheckpointTestMixin, unittest.TestCase):
    """ActuatorControlNeuralMLP loading from pt2 checkpoints."""

    def _make_mlp(self, bias: float = 0.0) -> Any:
        net = self.torch.nn.Sequential(self.torch.nn.Linear(2, 1, bias=True)).to(self._torch_dev)
        with self.torch.no_grad():
            net[0].weight.fill_(0.0)
            net[0].bias.fill_(bias)
        return net

    def _save_pt2(self, net: Any, filename: str = "mlp.pt2", metadata: dict | None = None) -> str:
        example = (self.torch.randn(2, 2, device=self._torch_dev),)
        batch = self.torch.export.Dim("batch", min=1)
        return self._export_pt2(net, example, ({0: batch},), filename, metadata=metadata)

    def test_pt2_checkpoint(self):
        """Load MLP from a pt2 archive with metadata and run compute."""
        path = self._save_pt2(self._make_mlp(bias=7.0), metadata={"effort_scale": 2.0})
        n = 1
        with self.assertWarnsRegex(NewtonDeprecationWarning, "Torch neural-control checkpoints") as cm:
            ctrl = ActuatorControlNeuralMLP(model_path=path)
        self.assertEqual(cm.filename, __file__)
        self.assertAlmostEqual(ctrl.effort_scale, 2.0)
        ctrl.finalize(self.device, n)
        self.assertFalse(ctrl.is_graphable())
        state_a = ctrl.state(n, self.device)
        self.assertTrue(type(state_a.pos_error_history).__module__.startswith("torch"))

        indices = wp.array([0], dtype=wp.uint32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)
        ctrl.compute(
            wp.zeros(n, dtype=wp.float32, device=self.device),
            wp.zeros(n, dtype=wp.float32, device=self.device),
            wp.array([1.0], dtype=wp.float32, device=self.device),
            wp.zeros(n, dtype=wp.float32, device=self.device),
            None,
            indices,
            indices,
            indices,
            indices,
            forces,
            state_a,
            0.01,
            self.device,
        )
        self.assertAlmostEqual(forces.numpy()[0], 14.0, places=3, msg="bias=7 * effort_scale=2 -> 14")

    def test_load_metadata_reads_pt2_zip_entry(self):
        """Metadata-only reads return the pt2 archive's metadata."""
        path = self._save_pt2(self._make_mlp(), metadata={"effort_scale": 3.0})
        self.assertEqual(load_metadata(path), {"effort_scale": 3.0})

    def test_pt2_checkpoint_uses_target_pos_indices(self):
        """Verify target_pos uses target_pos_indices, not sequential or pos_indices.

        Regression test for a bug where the Torch path fell back to sequential indices
        into target_pos whenever target_pos_indices was not literally the same array
        object as pos_indices. Custom target buffers may use offsets different
        from both the position coordinates and sequential actuator indices.
        Exercise those independent mappings with two actuated joints following
        a floating base.
        """
        self.torch.manual_seed(0)
        net = self.torch.nn.Sequential(self.torch.nn.Linear(2, 1, bias=True)).to(self._torch_dev)
        path = self._save_pt2(net, metadata={"effort_scale": 1.0})
        ctrl = ActuatorControlNeuralMLP(model_path=path)
        n = 2
        ctrl.finalize(self.device, n)
        state_a = ctrl.state(n, self.device)

        # joint_q layout: 7 free-joint DOFs, then the 2 actuated revolute joints at 7, 8.
        positions = wp.array([0.0] * 7 + [0.3, -0.2], dtype=wp.float32, device=self.device)
        pos_indices = wp.array([7, 8], dtype=wp.uint32, device=self.device)
        # Velocity indices follow 6 free-joint DOFs; the custom target buffer uses the same offsets.
        velocities = wp.zeros(8, dtype=wp.float32, device=self.device)
        vel_indices = wp.array([6, 7], dtype=wp.uint32, device=self.device)
        target_pos = wp.array([0.0] * 6 + [1.0, 2.0], dtype=wp.float32, device=self.device)
        target_pos_indices = wp.array([6, 7], dtype=wp.uint32, device=self.device)
        target_vel = wp.zeros(n, dtype=wp.float32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)

        ctrl.compute(
            positions,
            velocities,
            target_pos,
            target_vel,
            None,
            pos_indices,
            vel_indices,
            target_pos_indices,
            target_pos_indices,
            forces,
            state_a,
            0.01,
            self.device,
        )

        pos_error = self.torch.tensor([0.7, 2.2], device=self._torch_dev)  # target_pos[[6, 7]] - positions[[7, 8]]
        vel = self.torch.tensor([0.0, 0.0], device=self._torch_dev)
        net_input = self.torch.stack([pos_error, vel], dim=1)
        with self.torch.inference_mode():
            expected = net(net_input).reshape(n)

        np.testing.assert_allclose(forces.numpy(), expected.cpu().numpy(), rtol=1e-4, atol=1e-6)


@requires("torch")
class TestActuatorControlNeuralLSTMTorchFormats(_TorchCheckpointTestMixin, unittest.TestCase):
    """ActuatorControlNeuralLSTM loading from pt2 checkpoints."""

    def _make_lstm(self, hidden: int = 8, layers: int = 1, bidirectional: bool = False) -> Any:
        return _LSTMNet(hidden=hidden, layers=layers, bidirectional=bidirectional).to(self._torch_dev)

    def _save_pt2(self, net: Any, filename: str = "lstm.pt2", metadata: dict | None = None) -> str:
        layers, hidden = net.lstm.num_layers, net.lstm.hidden_size
        n = 2
        x = self.torch.randn(n, 1, 2, device=self._torch_dev)
        h = self.torch.zeros(layers, n, hidden, device=self._torch_dev)
        c = self.torch.zeros(layers, n, hidden, device=self._torch_dev)
        batch = self.torch.export.Dim("batch", min=1)
        dynamic_shapes = ({0: batch}, ({1: batch}, {1: batch}))
        return self._export_pt2(net, (x, (h, c)), dynamic_shapes, filename, metadata=metadata)

    def _run_lstm_compute(self, ctrl: ActuatorControlNeuralLSTM) -> None:
        n = 1
        ctrl.finalize(self.device, n)

        state_a = ctrl.state(n, self.device)
        state_b = ctrl.state(n, self.device)
        self.assertTrue(self.torch.all(state_a.hidden == 0.0).item())

        indices = wp.array([0], dtype=wp.uint32, device=self.device)
        positions = wp.zeros(n, dtype=wp.float32, device=self.device)
        velocities = wp.array([1.0], dtype=wp.float32, device=self.device)
        target_pos = wp.array([1.0], dtype=wp.float32, device=self.device)
        target_vel = wp.zeros(n, dtype=wp.float32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)

        ctrl.compute(
            positions,
            velocities,
            target_pos,
            target_vel,
            None,
            indices,
            indices,
            indices,
            indices,
            forces,
            state_a,
            0.01,
            self.device,
        )
        ctrl.update_state(state_a, state_b)

        self.assertNotAlmostEqual(forces.numpy()[0], 0.0, places=5, msg="LSTM should produce non-zero force")
        self.assertFalse(self.torch.all(state_b.hidden == 0.0).item(), "hidden state should evolve")
        return forces.numpy()[0]

    def test_pt2_checkpoint(self):
        """Preserve exported LSTM inference and packed CUDA weights across finalization."""
        metadata = {"effort_scale": 5.0, "num_layers": 2, "hidden_size": 8}
        net = self._make_lstm(hidden=8, layers=2)
        net.lstm.weight_ih_l0.requires_grad_(False)
        path = self._save_pt2(net, metadata=metadata)
        with self.assertWarnsRegex(NewtonDeprecationWarning, "Torch neural-control checkpoints") as cm:
            ctrl = ActuatorControlNeuralLSTM(model_path=path)
        self.assertEqual(cm.filename, __file__)
        self.assertAlmostEqual(ctrl.effort_scale, 5.0)
        self.assertEqual(ctrl._num_layers, 2)
        self.assertEqual(ctrl._hidden_size, 8)
        self._run_lstm_compute(ctrl)
        self.assertFalse(ctrl.network.lstm.weight_ih_l0.requires_grad)

        for as_buffers in (False, True):
            # Legacy exports can store recurrent weights as buffers instead of parameters.
            if as_buffers:
                for name, parameter in list(ctrl.network.named_parameters()):
                    parent, _, attribute = name.rpartition(".")
                    owner = ctrl.network.get_submodule(parent)
                    delattr(owner, attribute)
                    owner.register_buffer(attribute, parameter.detach())
            expected_grad_flags = {
                name: weight.requires_grad for name, weight in ctrl.network.state_dict(keep_vars=True).items()
            }
            for device in (self.device, wp.get_device("cpu"), self.device):
                with self.subTest(buffers=as_buffers, device=str(device)):
                    ctrl.finalize(device, 2)
                    self.assertEqual(
                        {
                            name: weight.requires_grad
                            for name, weight in ctrl.network.state_dict(keep_vars=True).items()
                        },
                        expected_grad_flags,
                    )
                    torch_device = ctrl._torch_device
                    net.to(torch_device)
                    x = self.torch.randn(2, 1, 2, device=torch_device)
                    initial = self.torch.zeros(2, 2, 8, device=torch_device)
                    state = expected_state = (initial, initial)
                    with self.torch.inference_mode():
                        for _ in range(3):
                            actual, state = ctrl.network(x, state)
                            expected, expected_state = net(x, expected_state)
                            self.torch.testing.assert_close((actual, state), (expected, expected_state))
                    if device.is_cuda and self.torch.backends.cudnn.is_acceptable(x):
                        weights = list(ctrl.network.lstm.parameters()) + list(ctrl.network.lstm.buffers())
                        self.assertEqual(len(weights), 8)
                        self.assertEqual(
                            len({weight.untyped_storage().data_ptr() for weight in weights}),
                            1,
                            "CUDA LSTM weights must remain in one packed allocation after inference",
                        )

    def test_pt2_without_config_metadata_raises(self):
        """A pt2 checkpoint lacking num_layers/hidden_size fails with clear guidance."""
        path = self._save_pt2(self._make_lstm(hidden=8, layers=2), metadata={"effort_scale": 5.0})
        with self.assertRaisesRegex(ValueError, "num_layers.*hidden_size"):
            ActuatorControlNeuralLSTM(model_path=path)

    def test_pt2_metadata_config_coerced_to_int(self):
        """JSON floats for num_layers/hidden_size are coerced to int."""
        metadata = {"num_layers": 2.0, "hidden_size": 8.0}
        path = self._save_pt2(self._make_lstm(hidden=8, layers=2), metadata=metadata)
        ctrl = ActuatorControlNeuralLSTM(model_path=path)
        self.assertIsInstance(ctrl._num_layers, int)
        self.assertIsInstance(ctrl._hidden_size, int)
        self.assertEqual(ctrl._num_layers, 2)
        self.assertEqual(ctrl._hidden_size, 8)

    def test_implicit_rejected_for_torch_backend(self):
        """Implicit actuation is refused for Torch checkpoints rather than degrading.

        The Torch backend runs outside Warp's tape, so there is no input adjoint
        to linearize the network with; the solve would silently fall back to the
        explicit impulse while still paying for the Newton loop.
        """
        metadata = {"num_layers": 1, "hidden_size": 4}
        path = self._save_pt2(self._make_lstm(hidden=4, layers=1), metadata=metadata)

        model = _build_pendulum(self.device)
        drive = ActuatorControlNeuralLSTM(model_path=path)
        actuator = Actuator(
            indices=wp.array([0], dtype=wp.uint32, device=self.device),
            control=drive,
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )
        self.assertIsNone(drive.bind_params())
        with self.assertRaises(NotImplementedError):
            actuator.set_effort_mode_implicit(response=JointSpaceResponse(model))

    def test_pt2_checkpoint_uses_target_pos_indices(self):
        """Verify target_pos uses target_pos_indices, not sequential or pos_indices.

        Regression test for a bug where the Torch path fell back to sequential indices
        into target_pos whenever target_pos_indices was not literally the same array
        object as pos_indices. Custom target buffers may use offsets different
        from both the position coordinates and sequential actuator indices.
        Exercise those independent mappings with two actuated joints following
        a floating base.
        """
        net = self._make_lstm(hidden=4, layers=1)
        path = self._save_pt2(net, metadata={"effort_scale": 1.0, "num_layers": 1, "hidden_size": 4})
        ctrl = ActuatorControlNeuralLSTM(model_path=path)
        n = 2
        ctrl.finalize(self.device, n)
        state_a = ctrl.state(n, self.device)

        # joint_q layout: 7 free-joint DOFs, then the 2 actuated revolute joints at 7, 8.
        positions = wp.array([0.0] * 7 + [0.3, -0.2], dtype=wp.float32, device=self.device)
        pos_indices = wp.array([7, 8], dtype=wp.uint32, device=self.device)
        # Velocity indices follow 6 free-joint DOFs; the custom target buffer uses the same offsets.
        velocities = wp.zeros(8, dtype=wp.float32, device=self.device)
        vel_indices = wp.array([6, 7], dtype=wp.uint32, device=self.device)
        target_pos = wp.array([0.0] * 6 + [1.0, 2.0], dtype=wp.float32, device=self.device)
        target_pos_indices = wp.array([6, 7], dtype=wp.uint32, device=self.device)
        target_vel = wp.zeros(n, dtype=wp.float32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)

        ctrl.compute(
            positions,
            velocities,
            target_pos,
            target_vel,
            None,
            pos_indices,
            vel_indices,
            target_pos_indices,
            target_pos_indices,
            forces,
            state_a,
            0.01,
            self.device,
        )

        pos_error = self.torch.tensor([0.7, 2.2], device=self._torch_dev)  # target_pos[[6, 7]] - positions[[7, 8]]
        vel = self.torch.tensor([0.0, 0.0], device=self._torch_dev)
        net_input = self.torch.stack([pos_error, vel], dim=1).unsqueeze(1)
        h = self.torch.zeros(1, n, 4, device=self._torch_dev)
        c = self.torch.zeros(1, n, 4, device=self._torch_dev)
        with self.torch.inference_mode():
            expected, _ = net(net_input, (h, c))
        expected = expected.reshape(n)

        np.testing.assert_allclose(forces.numpy(), expected.cpu().numpy(), rtol=1e-4, atol=1e-6)

    def test_masked_reset_after_inference_mode_output(self):
        """Verify masked reset clears selected LSTM state without raising.

        Regression test: masked resets used to write in-place into the hidden/cell tensors
        produced by the network under torch.inference_mode(), which raised
        ``RuntimeError: Inplace update to inference tensor outside InferenceMode is not
        allowed``.
        """
        net = self._make_lstm(hidden=4, layers=1)
        path = self._save_pt2(net, metadata={"effort_scale": 1.0, "num_layers": 1, "hidden_size": 4})
        ctrl = ActuatorControlNeuralLSTM(model_path=path)
        n = 3
        ctrl.finalize(self.device, n)
        state_a = ctrl.state(n, self.device)
        state_b = ctrl.state(n, self.device)

        indices = wp.array(list(range(n)), dtype=wp.uint32, device=self.device)
        positions = wp.zeros(n, dtype=wp.float32, device=self.device)
        velocities = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=self.device)
        target_pos = wp.array([1.0, 1.0, 1.0], dtype=wp.float32, device=self.device)
        target_vel = wp.zeros(n, dtype=wp.float32, device=self.device)
        forces = wp.zeros(n, dtype=wp.float32, device=self.device)

        ctrl.compute(
            positions,
            velocities,
            target_pos,
            target_vel,
            None,
            indices,
            indices,
            indices,
            indices,
            forces,
            state_a,
            0.01,
            self.device,
        )
        ctrl.update_state(state_a, state_b)
        self.assertTrue(state_b.hidden.is_inference(), "precondition: hidden must be a network output")

        hidden_before = state_b.hidden.clone()
        cell_before = state_b.cell.clone()

        masked = [True, False, True]
        mask = wp.array(masked, dtype=wp.bool, device=self.device)
        state_b.reset(mask)  # must not raise RuntimeError

        for b, is_masked in enumerate(masked):
            if is_masked:
                self.assertTrue(self.torch.all(state_b.hidden[:, b, :] == 0.0).item(), f"actuator {b} not zeroed")
                self.assertTrue(self.torch.all(state_b.cell[:, b, :] == 0.0).item(), f"actuator {b} not zeroed")
            else:
                self.assertTrue(
                    self.torch.equal(state_b.hidden[:, b, :], hidden_before[:, b, :]), f"actuator {b} not preserved"
                )
                self.assertTrue(
                    self.torch.equal(state_b.cell[:, b, :], cell_before[:, b, :]), f"actuator {b} not preserved"
                )


class TestMotorDC(unittest.TestCase):
    """DC motor, alone and with power supplies."""

    def test_duty_path_contract(self):
        """Bound duty at the actuator and preserve torque, current and gradients."""
        for device in get_test_devices():
            for with_clamp in (False, True):
                with self.subTest(device=device, clamp=with_clamp), wp.ScopedDevice(device):
                    builder = newton.ModelBuilder()
                    link = builder.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA)
                    joint = builder.add_joint_revolute(-1, link)
                    clamps = [(ClampingCurrentDuty, {"max_duty": 0.5})] if with_clamp else []
                    slot = builder.add_actuator(
                        ActuatorControlPD,
                        index=builder.joint_qd_start[joint],
                        kp=1.0,
                        output_space=OutputSpace.DUTY,
                        clamping=clamps,
                        motor=(MotorDC, {"kt": 0.5, "resistance": 2.0, "use_power_supply": True}),
                    )
                    builder.add_power_supply(PowerSupplyDCSource, [slot], nominal_voltage=12.0, resistance=0.0)
                    model = builder.finalize(device=device, requires_grad=True)
                    state, control = model.state(), model.control()
                    actuator = model.actuators[0]
                    actuator.control_computed_output_attr = "raw_effort"
                    control.raw_effort = wp.zeros_like(control.joint_f)
                    for requested, expected_duty in (
                        (2.0, 0.5 if with_clamp else 1.0),
                        (-2.0, -0.5 if with_clamp else -1.0),
                        (0.25, 0.25),
                    ):
                        control.joint_f.zero_()
                        control.raw_effort.zero_()
                        control.joint_target_q.fill_(requested)
                        with wp.Tape() as tape:
                            actuator.step(state, control, dt=0.01)
                        np.testing.assert_allclose(control.joint_f.numpy(), [3.0 * expected_duty])
                        np.testing.assert_allclose(control.raw_effort.numpy(), [3.0 * expected_duty])
                        np.testing.assert_allclose(control.actuator_supply_current.numpy(), [6.0 * expected_duty**2])
                        tape.backward(grads={control.joint_f: wp.ones_like(control.joint_f)})
                        np.testing.assert_allclose(
                            actuator.control.kp.grad.numpy(), [0.75 if requested == 0.25 else 0.0]
                        )
                        tape.zero()

    def test_dc_source_feedback_gradient_over_three_steps(self):
        """Differentiate three actuator steps on one tape through the DC source voltage.

        The motor has ``kt = 1`` and 1 Ω and the joint does not move, so with
        duty ``d = 0.5 * kp`` and supply ``V`` the effort is ``d V``, the
        supply current ``d^2 V`` and its conductance ``d^2``. A 10 V source
        with resistance ``R = 1`` publishes ``(10 - R d^2 V + R d^2 V) / (1 + R d^2)``,
        so the voltage is 10, then ``10 / (1 + R d^2)``. The third effort
        ``10 d / (1 + R d^2)`` is 4.0; its derivative at ``kp = 1`` is
        ``0.5 * 10 (1 - R d^2) / (1 + R d^2)^2 = 2.4``, and with respect to
        ``R`` it is ``-10 d^3 / (1 + R d^2)^2 = -0.8``. As in
        ``example_diffsim_drone``, each step gets its own ``Control``, and the
        source writes the next voltage into the next one.
        """
        for device in get_test_devices():
            with self.subTest(device=device), wp.ScopedDevice(device):
                builder = newton.ModelBuilder()
                joint = builder.add_joint_revolute(-1, builder.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA))
                builder.add_articulation([joint])
                slot = builder.add_actuator(
                    ActuatorControlPD,
                    index=0,
                    kp=1.0,
                    output_space=OutputSpace.DUTY,
                    motor=(MotorDC, {"kt": 1.0, "resistance": 1.0, "use_power_supply": True}),
                )
                builder.add_power_supply(PowerSupplyDCSource, [slot], nominal_voltage=10.0, resistance=1.0)
                model = builder.finalize(device=device, requires_grad=True)
                actuator, state, supply = model.actuators[0], model.state(), model.power_supplies[0]
                controls = tuple(model.control() for _ in range(4))
                self.assertIsNone(supply.state())
                for control in controls:
                    control.joint_target_q.fill_(0.5)
                with wp.Tape() as tape:
                    for k in range(3):
                        actuator.step(state, controls[k], dt=0.01)
                        supply.step(controls[k], next_control=controls[k + 1])
                tape.backward(grads={controls[2].joint_f: wp.ones_like(controls[2].joint_f)})
                np.testing.assert_allclose(controls[2].joint_f.numpy(), [4.0], rtol=1e-6)
                np.testing.assert_allclose(actuator.control.kp.grad.numpy(), [2.4], rtol=1e-6)
                np.testing.assert_allclose(model.power_supplies[0].resistance.grad.numpy(), [-0.8], rtol=1e-6)

    def test_dc_source_resistance_gradient_with_fixed_nominal_voltage(self):
        """A differentiable resistance alone keeps each step's current for the backward pass.

        A 10 V source with ``R = 1`` sees 2 A, then 4 A, so the voltages are
        ``10 - 2 R`` and ``10 - 4 R``, and their sum has derivative -6 with respect to ``R``.
        """
        device = wp.get_device()
        supply = PowerSupplyDCSource(
            nominal_voltage=wp.full(1, 10.0, dtype=float, device=device),
            resistance=wp.full(1, 1.0, dtype=float, device=device, requires_grad=True),
            load_start=wp.array([0, 1], dtype=wp.int32, device=device),
            loads=wp.array([0], dtype=wp.int32, device=device),
        )
        controls = [
            {
                "actuator_supply_current": wp.full(1, current, dtype=float, device=device),
                "actuator_supply_voltage": wp.zeros(1, dtype=float, device=device, requires_grad=True),
            }
            for current in (2.0, 4.0, 0.0)
        ]
        with wp.Tape() as tape:
            for k in range(2):
                supply.step(controls[k], next_control=controls[k + 1])
        voltages = [c["actuator_supply_voltage"] for c in controls[1:]]
        tape.backward(grads={v: wp.ones(1, dtype=float, device=device) for v in voltages})
        np.testing.assert_allclose([v.numpy()[0] for v in voltages], [8.0, 6.0])
        np.testing.assert_allclose(supply.resistance.grad.numpy(), [-6.0], rtol=1e-6)

    def test_dc_source_load_current_gradient_with_fixed_parameters(self):
        """``V = E - R I`` has derivative ``-R`` over the load current; a source with a lag needs states with gradients."""
        device = wp.get_device()
        source = {"nominal_voltage": 10.0, "resistance": 1.0}
        supply = _supplies(PowerSupplyDCSource, source)
        current = wp.full(1, 2.0, dtype=float, device=device, requires_grad=True)
        voltage = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        control = {"actuator_supply_current": current, "actuator_supply_voltage": voltage}
        with wp.Tape() as tape:
            supply.step(control)
        tape.backward(grads={voltage: wp.ones(1, dtype=float, device=device)})
        np.testing.assert_allclose(voltage.numpy(), [8.0])
        np.testing.assert_allclose(current.grad.numpy(), [-1.0])

        # A differentiable conductance or read voltage alone: (10 - 2 + G V0) / (1 + G) at G = 1, V0 = 10.
        conductance = wp.full(1, 1.0, dtype=float, device=device, requires_grad=True)
        read = wp.full(1, 10.0, dtype=float, device=device, requires_grad=True)
        loads = {
            "actuator_supply_current": wp.full(1, 2.0, dtype=float, device=device),
            "actuator_supply_conductance": conductance,
            "actuator_supply_voltage": read,
        }
        solved = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with wp.Tape() as tape:
            supply.step(loads, next_control={"actuator_supply_voltage": solved})
        tape.backward(grads={solved: wp.ones(1, dtype=float, device=device)})
        np.testing.assert_allclose(solved.numpy(), [9.0])
        np.testing.assert_allclose([conductance.grad.numpy()[0], read.grad.numpy()[0]], [0.5, 0.5])

        # A lag set after construction on a source built without one has no effect, on the
        # voltage or on the gradients.
        late = _supplies(PowerSupplyDCSource, source, requires_grad=True)
        late.bus_time_constant.fill_(0.5)
        with wp.Tape() as tape:
            late.step(loads, next_control={"actuator_supply_voltage": solved})
        tape.backward(grads={solved: wp.ones(1, dtype=float, device=device)})
        np.testing.assert_allclose(solved.numpy(), [9.0])
        np.testing.assert_array_equal(late.bus_time_constant.grad.numpy(), [0.0])
        np.testing.assert_allclose(late.nominal_voltage.grad.numpy(), [0.5])

        lagged = _supplies(PowerSupplyDCSource, {**source, "capacitance": 0.5})
        with self.assertRaisesRegex(ValueError, "requires current_state and next_state"):
            lagged.step(control, dt=0.01)
        with self.assertRaisesRegex(ValueError, "states without gradients"):
            lagged.step(control, lagged.state(), lagged.state(), dt=0.01)

    def test_compute(self):
        """Construct the motor directly and call compute() from a voltage command.

        Slots 0 to 2 are supplied with ``supply_voltage``, and slot 3 reads its supply
        from the power-supply voltage and writes the current it draws. Slot 2
        regenerates: its back-EMF exceeds the command.
        """
        kt, resistance, fixed_voltage = 0.5, 2.0, 10.0
        commanded = [5.0, -3.0, 0.5, 2.0]
        use_power_supply = [0.0, 0.0, 0.0, 1.0]
        qd = [0.5, -1.0, 4.0, 0.3]
        n = len(commanded)

        def _f(vals: Sequence[float]) -> wp.array[float]:
            return wp.array(vals, dtype=wp.float32)

        indices = wp.array(list(range(n)), dtype=wp.uint32)
        actuator_indices = wp.array([3, 2, 1, 0], dtype=wp.uint32)
        motor = MotorDC(
            kt=_f([kt] * n),
            resistance=_f([resistance] * n),
            supply_voltage=_f([fixed_voltage] * n),
            use_power_supply=_f(use_power_supply),
        )
        self.assertTrue(motor.uses_power_supply)
        supply_voltage = wp.zeros(n, dtype=wp.float32)
        supply_current = wp.zeros(n, dtype=wp.float32)
        forces = wp.zeros(n, dtype=wp.float32)

        motor.compute_supply_voltage(_f([8.0, 0.0, 0.0, 0.0]), actuator_indices, supply_voltage)
        motor.compute(_f(commanded), forces, _f(qd), indices, supply_voltage, actuator_indices, supply_current)

        supply = np.where(use_power_supply, 8.0, fixed_voltage)
        np.testing.assert_allclose(supply_voltage.numpy(), supply)
        current = (np.array(commanded) - kt * np.array(qd)) / resistance
        np.testing.assert_allclose(forces.numpy(), kt * current, rtol=1e-5)
        self.assertLess(forces.numpy()[2], 0.0)
        np.testing.assert_allclose(supply_current.numpy(), (np.array(commanded) / supply * current)[::-1], rtol=1e-5)

    def test_dc_source_supply(self):
        """Each servo reads the voltage its DC source solved for after the previous step.

        Per world, the knee servo, which has a sensor, and an
        ankle servo share source 0, and a second ankle servo draws from
        source 1. The knee is its own actuator group and the ankle servos
        share one, so a source spans groups and two servos of one group act
        on one DOF. Each servo computes the duty cycle ``kp * error`` of a
        BAM servo, and draws ``duty * current`` from its source, with the
        conductance ``duty^2 / resistance``. In world 0 the ankle
        regenerates: it offsets the knee's current on source 0. The sources
        have no capacitance, so a source whose loads read ``V`` and draw
        ``I`` with conductance ``G`` publishes ``(E - R I + R G V) / (1 + R G)``.
        ``replicate`` gives each world its own sources, and a masked reset
        restores the nominal voltage of world 0 only.
        """
        kp, kt, resistance, fixed_voltage, max_duty, target, dt = 0.5, 0.6, 2.0, 6.0, 0.9, 1.0, 0.01
        nominal_voltage, source_resistance = np.array([6.0, 4.0]), 1.0
        template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        links = [template.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA) for _ in range(3)]
        joints = [
            template.add_joint_revolute(parent=-1, child=links[0], axis=newton.Axis.Z),
            template.add_joint_revolute(
                parent=links[0],
                child=links[1],
                axis=newton.Axis.Z,
                limit_lower=-0.02,
                limit_upper=0.02,
                label="backlash",
            ),
            template.add_joint_revolute(parent=links[1], child=links[2], axis=newton.Axis.Z),
        ]
        template.add_articulation(joints)
        knee, ankle = template.joint_qd_start[joints[0]], template.joint_qd_start[joints[2]]
        servo = {
            "kp": kp,
            "output_space": OutputSpace.DUTY,
            "clamping": [(ClampingCurrentDuty, {"max_duty": max_duty})],
            "motor": (
                MotorDC,
                {"kt": kt, "resistance": resistance, "supply_voltage": fixed_voltage, "use_power_supply": True},
            ),
        }
        knee_servo = template.add_actuator(
            ActuatorControlPD,
            index=knee,
            sensor=(ActuatorSensorEncoder, {"output_joint": "backlash"}),
            **servo,
        )
        ankle_servos = [template.add_actuator(ActuatorControlPD, index=ankle, **servo) for _ in range(2)]
        for servos, nominal in zip(([knee_servo, ankle_servos[0]], [ankle_servos[1]]), nominal_voltage, strict=True):
            template.add_power_supply(
                PowerSupplyDCSource, servos, nominal_voltage=nominal, resistance=source_resistance
            )
        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize()
        self.assertEqual(len(model.actuators), 2)
        source = np.array([0, 0, 1, 2, 2, 3])
        (sources,) = model.power_supplies
        np.testing.assert_array_equal(sources.load_start.numpy(), [0, 2, 3, 5, 6])
        np.testing.assert_array_equal(sources.loads.numpy(), np.arange(6))

        q = np.array([0.3, 0.015, -0.1, -0.2, -0.017, 0.4], dtype=np.float32)
        qd = np.array([0.0, 0.0, 6.0, 0.0, 0.0, 0.0], dtype=np.float32)
        state = model.state()
        control = model.control()
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        control.joint_target_q.fill_(target)
        dof = _actuator_dofs(model)
        knees = dof % template.joint_dof_count == knee
        measured = q[dof]
        measured[knees] += q[dof[knees] + 1]
        duty = np.clip(kp * (target - measured), -max_duty, max_duty)
        nominal = np.tile(nominal_voltage, 2)

        supply_voltage = nominal
        for step in range(2):
            control.joint_f.zero_()
            for actuator in model.actuators:
                actuator.step(state, control, dt=dt)

            voltage = supply_voltage[source]
            np.testing.assert_allclose(control.actuator_supply_voltage.numpy(), voltage, rtol=1e-5)
            current = (voltage * duty - kt * qd[dof]) / resistance
            np.testing.assert_allclose(control.actuator_supply_current.numpy(), duty * current, rtol=1e-4)
            np.testing.assert_allclose(control.actuator_supply_conductance.numpy(), duty**2 / resistance, rtol=1e-5)
            applied = np.zeros(model.joint_dof_count)
            np.add.at(applied, dof, kt * current)
            np.testing.assert_allclose(control.joint_f.numpy(), applied, rtol=1e-4)
            sources.step(control)
            drawn = np.bincount(source, duty * current, minlength=4)
            rg = source_resistance * np.bincount(source, duty**2 / resistance, minlength=4)
            supply_voltage = (nominal - source_resistance * drawn + rg * supply_voltage) / (1.0 + rg)
            if step == 0:
                self.assertTrue(0.0 < drawn[0] < duty[0] * current[0] and drawn[1] < 0.0)

        sources.reset(control, world_mask=wp.array([True, False, False], dtype=wp.bool))
        expected = np.where(np.arange(4) < 2, nominal, supply_voltage)
        np.testing.assert_allclose(control.actuator_supply_voltage.numpy(), expected[source], rtol=1e-5)


def _supplies(supply_class: type, *args: dict[str, Any], world_count: int = 0, requires_grad: bool = False):
    """Construct one supply of *supply_class* per dictionary of *args*, each powering one load in world ``b``."""
    count = len(args)
    return supply_class(
        **supply_class.stack([supply_class.resolve_arguments(a) for a in args], requires_grad=requires_grad),
        load_start=wp.array(np.arange(count + 1), dtype=wp.int32),
        loads=wp.array(np.arange(count), dtype=wp.int32),
        world=wp.array(np.arange(count), dtype=wp.int32) if world_count else None,
        world_count=world_count,
    )


_CELL_OCV = (3.0, 3.6, 3.75, 3.93, 4.2)
"""Open-circuit voltage of one cell [V] at the states of charge 0, 0.25, ..., 1."""


def _cell_ocv(state_of_charge: float | np.ndarray) -> np.ndarray:
    return np.interp(state_of_charge, np.linspace(0.0, 1.0, len(_CELL_OCV)), _CELL_OCV)


class TestPowerSupply(unittest.TestCase):
    """DC sources and batteries driven directly by the current of their loads."""

    def test_dc_source_bus_lag(self):
        """A 10 V source with ``R = 1`` and ``C = 0.5`` under 2 A gives ``V_k = 8 + 2 exp(-k dt / 0.5)``.

        Under 20 A it then decays toward its settled voltage of -10 V. After a
        reset, a 1 S resistive load in parallel with the capacitor shortens the
        time constant to ``R C / (1 + R G) = 0.25 s``, toward 5 V.

        Last, a 12 V source with ``R = 0.2`` feeds loads that read 12 V and
        draw ``I = 6 V - 5``, so ``R G = 1.2``. It publishes the equilibrium
        ``(12 + 0.2 * 5) / (1 + 0.2 * 6)``, where an explicit step would
        publish ``12 - 0.2 * 67 < 0``.
        """
        for device in get_test_devices():
            with self.subTest(device=device), wp.ScopedDevice(device):
                source = {"nominal_voltage": 10.0, "resistance": 1.0, "capacitance": 0.5}
                supply = _supplies(PowerSupplyDCSource, source)
                states = [supply.state(), supply.state()]
                voltage = wp.zeros(1, dtype=float)
                control = {"actuator_supply_current": wp.full(1, 2.0, dtype=float), "actuator_supply_voltage": voltage}
                supply.reset(control, states[0])
                np.testing.assert_allclose(voltage.numpy(), [10.0])
                for k in range(1, 4):
                    supply.step(control, *states, dt=0.1)
                    states.reverse()
                    np.testing.assert_allclose(voltage.numpy(), [8.0 + 2.0 * math.exp(-k * 0.1 / 0.5)], rtol=1e-6)
                control["actuator_supply_current"].fill_(20.0)
                supply.step(control, *states, dt=0.1)
                overloaded = -10.0 + (18.0 + 2.0 * math.exp(-0.6)) * math.exp(-0.2)
                np.testing.assert_allclose(voltage.numpy(), [overloaded], rtol=1e-6)

                supply.reset(control, states[0])
                control["actuator_supply_conductance"] = wp.ones(1, dtype=float)
                for k in range(1, 4):
                    control["actuator_supply_current"].assign(voltage.numpy())
                    supply.step(control, *states, dt=0.1)
                    states.reverse()
                    np.testing.assert_allclose(voltage.numpy(), [5.0 + 5.0 * math.exp(-k * 0.1 / 0.25)], rtol=1e-6)

                source = _supplies(PowerSupplyDCSource, {"nominal_voltage": 12.0, "resistance": 0.2})
                voltage = wp.full(1, 12.0, dtype=float)
                control = {
                    "actuator_supply_current": wp.full(1, 67.0, dtype=float),
                    "actuator_supply_conductance": wp.full(1, 6.0, dtype=float),
                    "actuator_supply_voltage": voltage,
                }
                source.step(control)
                np.testing.assert_allclose(voltage.numpy(), [13.0 / 2.2], rtol=1e-6)

    def test_battery_discharge_charge_and_cutoffs(self):
        """Six-cell packs of 1 A·h are stepped once for 1 s, then held without load and reset.

        Pack 0 discharges at 3.6 A through ``R = 6 * 0.01`` and one pair,
        ``R_1 = 6 * 0.004`` with 20 s. Pack 1 sees 10 A of regeneration and
        accepts its ``max_charge_current`` of 4 A at an efficiency of 0.9.
        Pack 2 sags below 18 V, pack 3 rises above 25.2 V and pack 4, with a
        two-point table, runs empty: each cutoff latches 0 V until its world is reset.

        Last, a 10 A·h pack at 1 A loses ``1e-3 / 36000`` of its charge in
        1 ms, which float32 would round away, and its voltage has the slope
        of its table, 1.2 V, over its initial charge.
        """
        for device in get_test_devices():
            with self.subTest(device=device), wp.ScopedDevice(device):
                cells = {"ocv_voltage": _CELL_OCV, "series_cells": 6, "capacity_ah": 1.0}
                pair = {"polarization_resistance": (0.004,), "polarization_time_constant": (20.0,)}
                charging = {"resistance": 0.025, "coulombic_efficiency": 0.9, "max_charge_current": 4.0}
                sagging = {"resistance": 0.5 / 6.0, "min_voltage": 3.0}
                packs = _supplies(
                    PowerSupplyBattery,
                    {**cells, **pair, "resistance": 0.01, "initial_state_of_charge": 0.8},
                    {**cells, **charging, "initial_state_of_charge": 0.5},
                    {**cells, **sagging, "initial_state_of_charge": 0.05},
                    {**cells, "resistance": 0.1, "max_voltage": 4.2, "initial_state_of_charge": 0.5},
                    {
                        "ocv_voltage": (3.0, 4.2),
                        "series_cells": 6,
                        "capacity": 1e-3,
                        "initial_state_of_charge": 0.001,
                    },
                    world_count=5,
                )
                states = [packs.state(), packs.state()]
                current = wp.array([3.6, -10.0, 10.0, -10.0, 10.0], dtype=float)
                voltage = wp.zeros(5, dtype=float)
                control = {"actuator_supply_current": current, "actuator_supply_voltage": voltage}
                packs.step(control, *states, dt=1.0)
                cutoffs = [0, 0, packs.Cutoff.UNDERVOLTAGE, packs.Cutoff.OVERVOLTAGE, packs.Cutoff.EMPTY]
                np.testing.assert_array_equal(states[1].cutoff.numpy(), cutoffs)
                charge = np.array([0.8 - 3.6 / 3600.0, 0.5 + 0.9 * 4.0 / 3600.0])
                polarization = 0.024 * 3.6 * (1.0 - math.exp(-1.0 / 20.0))
                np.testing.assert_allclose(states[1].state_of_charge.numpy()[[0, 1, 4]], [*charge, 0.0], rtol=1e-6)
                np.testing.assert_allclose(states[1].polarization_voltage.numpy()[0], [polarization], rtol=1e-5)
                expected = 6.0 * _cell_ocv(charge) + [-0.06 * 3.6 - polarization, 0.15 * 4.0]
                np.testing.assert_allclose(voltage.numpy(), [*expected, 0.0, 0.0, 0.0], rtol=1e-6)

                current.zero_()
                packs.step(control, states[1], states[0], dt=1.0)
                np.testing.assert_array_equal(states[0].cutoff.numpy(), cutoffs)
                mask = wp.array([False, False, False, True, False, False], dtype=wp.bool)
                packs.reset(control, states[0], world_mask=mask)
                np.testing.assert_array_equal(states[0].cutoff.numpy(), [0, 0, 1, 0, 3])
                np.testing.assert_allclose(voltage.numpy()[2:], [0.0, 6.0 * _cell_ocv(0.5), 0.0], rtol=1e-6)
                states[1].assign(states[0])
                np.testing.assert_array_equal(states[1].cutoff.numpy(), [0, 0, 1, 0, 3])

                large = {"ocv_voltage": (3.0, 3.9, 4.2), "capacity_ah": 10.0, "initial_state_of_charge": 0.25}
                large = _supplies(PowerSupplyBattery, large)
                large.ocv_voltage.requires_grad = True
                states = [large.state(requires_grad=True), large.state(requires_grad=True)]
                voltage = wp.zeros(1, dtype=float, requires_grad=True)
                control = {"actuator_supply_current": wp.ones(1, dtype=float), "actuator_supply_voltage": voltage}
                with wp.Tape() as tape:
                    large.step(control, *states, dt=1e-3)
                tape.backward(grads={voltage: wp.ones(1, dtype=float)})
                np.testing.assert_allclose(0.25 - states[1].state_of_charge.numpy(), [1e-3 / 36000.0], rtol=1e-6)
                np.testing.assert_allclose(states[0].state_of_charge.grad.numpy(), [1.8], rtol=1e-6)
                np.testing.assert_allclose(large.ocv_voltage.grad.numpy(), [[0.5, 0.5, 0.0]], rtol=1e-6)

                # Loads that read 12 V and draw I = 6 V - 5 from a 12 V pack with R = 0.2: an explicit
                # step would settle below 0 V and trip the cutoff; the solve gives the equilibrium.
                stiff = {
                    "ocv_voltage": (12.0, 12.0),
                    "capacity_ah": 10.0,
                    "resistance": 0.2,
                    "min_voltage": 3.0,
                }
                stiff = _supplies(PowerSupplyBattery, stiff)
                states = [stiff.state(), stiff.state()]
                voltage = wp.full(1, 12.0, dtype=float)
                control = {
                    "actuator_supply_current": wp.full(1, 67.0, dtype=float),
                    "actuator_supply_conductance": wp.full(1, 6.0, dtype=float),
                    "actuator_supply_voltage": voltage,
                }
                stiff.step(control, *states, dt=1e-3)
                np.testing.assert_allclose(voltage.numpy(), [13.0 / 2.2], rtol=1e-6)
                np.testing.assert_array_equal(states[1].cutoff.numpy(), [0])

    def test_battery_in_model_powers_servo(self):
        """Two packs with different tables and pair counts, added with ``add_power_supply``, each power one servo."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        motor = (MotorDC, {"kt": 0.5, "resistance": 0.5, "use_power_supply": True})
        servos = []
        for _ in range(2):
            joint = builder.add_joint_revolute(-1, builder.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA))
            builder.add_articulation([joint])
            index = builder.joint_qd_start[joint]
            servos.append(
                builder.add_actuator(ActuatorControlPD, index=index, kp=1.0, output_space=OutputSpace.DUTY, motor=motor)
            )
        pairs = {"polarization_resistance": (0.01, 0.005), "polarization_capacitance": (1000.0, 20000.0)}
        cells = {"ocv_voltage": _CELL_OCV, "series_cells": 6, "capacity_ah": 0.01, "resistance": 0.02}
        builder.add_power_supply(PowerSupplyBattery, servos[:1], **cells, **pairs, initial_state_of_charge=0.9)
        builder.add_power_supply(PowerSupplyBattery, servos[1:], ocv_voltage=(20.0, 25.0), capacity=36.0)
        model = builder.finalize()
        (battery,) = model.power_supplies
        np.testing.assert_allclose(battery.ocv_voltage.numpy()[1], [20.0] + [25.0] * 4)
        np.testing.assert_allclose(battery.polarization_resistance.numpy(), [[0.06, 0.03], [0.0, 0.0]], rtol=1e-6)
        np.testing.assert_allclose(battery.polarization_time_constant.numpy()[0], [10.0, 100.0], rtol=1e-6)
        state, control = model.state(), model.control()
        full = [6.0 * _cell_ocv(0.9), 25.0]
        np.testing.assert_allclose(control.actuator_supply_voltage.numpy(), full, rtol=1e-6)
        control.joint_target_q.fill_(0.5)
        supply_states = [battery.state(), battery.state()]
        for _ in range(3):
            control.joint_f.zero_()
            for actuator in model.actuators:
                actuator.step(state, control, dt=0.01)
            battery.step(control, *supply_states, dt=0.01)
            supply_states.reverse()
        self.assertTrue(np.all(supply_states[0].state_of_charge.numpy() < [0.9, 1.0]))
        self.assertTrue(np.all(control.actuator_supply_voltage.numpy() < full))


# ---------------------------------------------------------------------------
# 2. Delay
# ---------------------------------------------------------------------------


class TestDelay(unittest.TestCase):
    """Delay unit tests — construct Delay directly, call get_delayed_targets/update_state."""

    def test_buffer_shape(self):
        """State buffers have correct shape (buf_depth, N)."""
        n, max_delay = 2, 5
        device = wp.get_device()
        delays = wp.array([max_delay] * n, dtype=wp.int32, device=device)
        delay = CommandInterfaceDelay(delay_steps=delays, max_delay=max_delay)
        delay.finalize(device, n)

        ds = delay.state(n, device)
        self.assertEqual(ds.buffer_pos.shape, (max_delay, n))
        self.assertEqual(ds.buffer_vel.shape, (max_delay, n))
        self.assertEqual(ds.buffer_act.shape, (max_delay, n))
        self.assertEqual(ds.write_idx.numpy()[0], max_delay - 1)
        np.testing.assert_array_equal(ds.num_pushes.numpy(), [0, 0])

    def test_latency_behavior(self):
        """Delay=N gives exactly N steps of delay; empty buffer falls back to current targets."""
        n, delay_val = 1, 2
        device = wp.get_device()
        delays = wp.array([delay_val], dtype=wp.int32, device=device)
        delay = CommandInterfaceDelay(delay_steps=delays, max_delay=delay_val)
        delay.finalize(device, n)

        indices = wp.array([0], dtype=wp.uint32, device=device)
        state_0 = delay.state(n, device)
        state_1 = delay.state(n, device)

        read_history = []
        for step_i in range(delay_val + 3):
            target_val = float(step_i + 1) * 10.0
            tgt_pos = wp.array([target_val], dtype=wp.float32, device=device)
            tgt_vel = wp.zeros(1, dtype=wp.float32, device=device)

            out_pos, _out_vel, _out_act = delay.get_delayed_targets(tgt_pos, tgt_vel, None, indices, indices, state_0)
            read_history.append(out_pos.numpy()[0])
            delay.update_state(tgt_pos, tgt_vel, None, indices, indices, state_0, state_1)
            state_0, state_1 = state_1, state_0

        self.assertAlmostEqual(read_history[0], 10.0, places=4, msg="step 0: empty buffer -> current target")
        self.assertAlmostEqual(read_history[1], 10.0, places=4, msg="step 1: 1 entry, lag clamped -> oldest (10)")
        self.assertAlmostEqual(read_history[2], 10.0, places=4, msg="step 2: full delay=2 -> reads step 0 (10)")
        self.assertAlmostEqual(read_history[3], 20.0, places=4, msg="step 3: full delay=2 -> reads step 1 (20)")
        self.assertAlmostEqual(read_history[4], 30.0, places=4, msg="step 4: full delay=2 -> reads step 2 (30)")

    def test_mixed_delay_zero_and_nonzero(self):
        """delay=0 DOFs pass through current targets; delay=1 DOFs lag by one step."""
        n = 2
        device = wp.get_device()
        delays = wp.array([0, 1], dtype=wp.int32, device=device)
        delay = CommandInterfaceDelay(delay_steps=delays, max_delay=1)
        delay.finalize(device, n)

        indices = wp.array([0, 1], dtype=wp.uint32, device=device)
        state_0 = delay.state(n, device)
        state_1 = delay.state(n, device)

        history_dof0 = []
        history_dof1 = []
        for step_i in range(4):
            target_val = float(step_i + 1) * 10.0
            tgt_pos = wp.array([target_val, target_val], dtype=wp.float32, device=device)
            tgt_vel = wp.zeros(n, dtype=wp.float32, device=device)

            out_pos, _, _ = delay.get_delayed_targets(tgt_pos, tgt_vel, None, indices, indices, state_0)
            result = out_pos.numpy()
            history_dof0.append(result[0])
            history_dof1.append(result[1])
            delay.update_state(tgt_pos, tgt_vel, None, indices, indices, state_0, state_1)
            state_0, state_1 = state_1, state_0

        # DOF 0 (delay=0): always sees current target
        self.assertAlmostEqual(history_dof0[0], 10.0, places=4, msg="dof0 step 0")
        self.assertAlmostEqual(history_dof0[1], 20.0, places=4, msg="dof0 step 1")
        self.assertAlmostEqual(history_dof0[2], 30.0, places=4, msg="dof0 step 2")
        self.assertAlmostEqual(history_dof0[3], 40.0, places=4, msg="dof0 step 3")

        # DOF 1 (delay=1): empty buffer fallback then one-step lag
        self.assertAlmostEqual(history_dof1[0], 10.0, places=4, msg="dof1 step 0: empty -> current")
        self.assertAlmostEqual(history_dof1[1], 10.0, places=4, msg="dof1 step 1: reads step 0 (10)")
        self.assertAlmostEqual(history_dof1[2], 20.0, places=4, msg="dof1 step 2: reads step 1 (20)")
        self.assertAlmostEqual(history_dof1[3], 30.0, places=4, msg="dof1 step 3: reads step 2 (30)")


class TestAddActuatorChecks(unittest.TestCase):
    """Input checks of ModelBuilder.add_actuator."""

    def test_add_actuator_rejects_invalid_targets(self):
        """Reject actuator DOFs and joints of another world, mismatched joint types and untransmitted joints.

        The actuated DOF and a backlash joint must belong to the current world
        or be global, the backlash joint must have the type of the actuated
        joint, and several driven joints need a transmission.
        """
        template = newton.ModelBuilder()
        link = template.add_link()
        template.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        builder = newton.ModelBuilder()
        builder.add_world(template)
        builder.begin_world()
        builder.add_builder(template)
        builder.add_actuator(ActuatorControlPD, index=1, kp=1.0, sensor=(ActuatorSensorEncoder, {"output_joint": 1}))

        with self.assertRaisesRegex(ValueError, "DOF index 0 belongs to world 0"):
            builder.add_actuator(ActuatorControlPD, index=0, kp=1.0)
        with self.assertRaisesRegex(ValueError, "joint index 0 belongs to world 0"):
            builder.add_actuator(
                ActuatorControlPD, index=1, kp=1.0, sensor=(ActuatorSensorEncoder, {"output_joint": 0})
            )
        slider = builder.add_joint_prismatic(parent=-1, child=builder.add_link(), axis=newton.Axis.Z)
        with self.assertRaisesRegex(ValueError, "must have the type of the actuated joint"):
            builder.add_actuator(
                ActuatorControlPD, index=1, kp=1.0, sensor=(ActuatorSensorEncoder, {"output_joint": slider})
            )
        with self.assertRaisesRegex(ValueError, "add a transmission"):
            builder.add_actuator(ActuatorControlPD, index=[1, builder.joint_qd_start[slider]], kp=1.0)
        with self.assertRaisesRegex(ValueError, "position index 0 belongs to world 0"):
            builder.add_actuator(ActuatorControlPD, index=1, pos_index=0, kp=1.0)
        with self.assertRaisesRegex(ValueError, "TransmissionFixed got unknown parameter"):
            builder.add_actuator(ActuatorControlPD, index=1, kp=1.0, transmission=(TransmissionFixed, {"ratio": 2.0}))
        with self.assertRaisesRegex(ValueError, "ActuatorSensorEncoder got unknown parameter"):
            builder.add_actuator(
                ActuatorControlPD, index=1, kp=1.0, sensor=(ActuatorSensorEncoder, {"output_joint": 1, "offset": 0.1})
            )

        out_of_range = newton.ModelBuilder()
        out_of_range.add_joint_revolute(parent=-1, child=out_of_range.add_link(), axis=newton.Axis.Z)
        out_of_range.add_actuator(ActuatorControlPD, index=5, kp=1.0)
        with self.assertRaisesRegex(ValueError, "index 5 is out of range"):
            out_of_range.finalize()


class TestSensors(unittest.TestCase):
    """Sensors measuring the joint positions and velocities before the transmission."""

    def test_backlash_drive_reads_link_side_joint(self):
        """The drive sees actuated + backlash joint position and velocity, in every replicated world.

        A free base makes the ``joint_q`` and ``joint_qd`` offsets of each
        world differ. Implicit mode accepts the sensor with a warning.
        """
        kp, kd, target = 10.0, 2.0, 1.0
        template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        base, motor, output = (template.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA) for _ in range(3))
        j_base = template.add_joint_free(base)
        j_motor = template.add_joint_revolute(parent=base, child=motor, axis=newton.Axis.Z)
        j_backlash = template.add_joint_revolute(
            parent=motor, child=output, axis=newton.Axis.Z, limit_lower=-0.05, limit_upper=0.05, label="backlash"
        )
        template.add_articulation([j_base, j_motor, j_backlash])
        template.add_actuator(
            ActuatorControlPD,
            index=template.joint_qd_start[j_motor],
            pos_index=template.joint_q_start[j_motor],
            kp=kp,
            kd=kd,
            sensor=(ActuatorSensorEncoder, {"output_joint": "backlash"}),
        )

        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize()
        state = model.state()
        control = model.control()
        worlds = np.arange(2)
        motor_q = worlds * template.joint_coord_count + template.joint_q_start[j_motor]
        backlash_q = worlds * template.joint_coord_count + template.joint_q_start[j_backlash]
        motor_qd = worlds * template.joint_dof_count + template.joint_qd_start[j_motor]
        backlash_qd = worlds * template.joint_dof_count + template.joint_qd_start[j_backlash]
        q = state.joint_q.numpy()
        q[motor_q], q[backlash_q] = [0.3, -0.2], [0.04, -0.05]
        qd = np.zeros(model.joint_dof_count, dtype=np.float32)
        qd[motor_qd], qd[backlash_qd] = [0.5, -1.0], [0.1, 0.2]
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        control.joint_target_q.fill_(target)

        actuator = model.actuators[0]
        actuator.step(state, control, dt=0.01)

        expected = np.zeros(model.joint_dof_count)
        expected[motor_qd] = kp * (target - (q[motor_q] + q[backlash_q])) - kd * (qd[motor_qd] + qd[backlash_qd])
        np.testing.assert_allclose(control.joint_f.numpy(), expected, rtol=1e-5, atol=1e-6)
        with self.assertWarnsRegex(NewtonWarning, "ActuatorSensorEncoder"):
            actuator.set_effort_mode_implicit(JointSpaceResponse(model))

    def test_gear_reads_measured_position_in_actuator_units(self):
        """With gears, the drive reads the measured joint positions in actuator units, in every replicated world.

        The actuator drives the motor joint with gear 3 and a second joint
        with gear -2, and the sensor adds the backlash joint to the motor
        joint: ``s = 3 (q_motor + q_backlash) - 2 q_other`` and
        ``ṡ = 3 (q̇_motor + q̇_backlash) - 2 q̇_other``. In world 0, the motor
        joint at 0.1 rad and 0.5 rad/s and the backlash joint at 0.02 rad and
        0.1 rad/s give ``s = 0.36`` and ``ṡ = 1.8``; the PD effort
        10 · (1 - 0.36) - 2 · 1.8 = 2.8 reaches the motor joint as 8.4 N·m
        and the second joint as -5.6 N·m.
        """
        kp, kd = 10.0, 2.0
        gear = np.array([3.0, -2.0])
        template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        motor, output, other = (template.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA) for _ in range(3))
        j_motor = template.add_joint_revolute(parent=-1, child=motor, axis=newton.Axis.Z)
        j_backlash = template.add_joint_revolute(
            parent=motor, child=output, axis=newton.Axis.Z, limit_lower=-0.05, limit_upper=0.05, label="backlash"
        )
        j_other = template.add_joint_revolute(parent=motor, child=other, axis=newton.Axis.Z)
        template.add_articulation([j_motor, j_backlash, j_other])
        template.add_actuator(
            ActuatorControlPD,
            index=[template.joint_qd_start[j_motor], template.joint_qd_start[j_other]],
            kp=kp,
            kd=kd,
            sensor=(ActuatorSensorEncoder, {"output_joint": "backlash"}),
            transmission=(TransmissionFixed, {"gear": gear.tolist()}),
        )

        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize()
        state, control = model.state(), model.control()
        q = np.array([[0.1, 0.02, 0.0], [-0.2, -0.03, 0.1]], dtype=np.float32)
        qd = np.array([[0.5, 0.1, 0.0], [-1.0, 0.3, 0.4]], dtype=np.float32)
        target = np.array([1.0, 0.5], dtype=np.float32)
        state.joint_q.assign(q.ravel())
        state.joint_qd.assign(qd.ravel())
        control.actuator_target_pos.assign(target)

        model.actuators[0].step(state, control, dt=0.01)

        s = gear[0] * (q[:, 0] + q[:, 1]) + gear[1] * q[:, 2]
        s_dot = gear[0] * (qd[:, 0] + qd[:, 1]) + gear[1] * qd[:, 2]
        tau = kp * (target - s) - kd * s_dot
        expected = np.stack([gear[0] * tau, np.zeros(2), gear[1] * tau], axis=1)
        np.testing.assert_allclose(tau[0], 2.8, rtol=1e-5)
        np.testing.assert_allclose(control.joint_f.numpy(), expected.ravel(), rtol=1e-5, atol=1e-6)

        # A ClampingEffortSpeed reads the simulated velocity, not the measured one: with gear 2, the motor joint
        # at 1 rad/s and the backlash joint at 3 rad/s, the clamp sees 2 rad/s, not 8, and allows
        # 10 · (1 - 2 / 10) = 8 N·m, i.e. 16 N·m at the motor joint (4 N·m with the measured velocity).
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        motor, output = (builder.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA) for _ in range(2))
        j_motor = builder.add_joint_revolute(parent=-1, child=motor, axis=newton.Axis.Z)
        j_backlash = builder.add_joint_revolute(
            parent=motor, child=output, axis=newton.Axis.Z, limit_lower=-0.05, limit_upper=0.05, label="backlash"
        )
        builder.add_articulation([j_motor, j_backlash])
        builder.add_actuator(
            ActuatorControlPD,
            index=builder.joint_qd_start[j_motor],
            kp=100.0,
            clamping=[
                (ClampingEffortSpeed, {"saturation_effort": 10.0, "velocity_limit": 10.0, "max_motor_effort": 10.0})
            ],
            sensor=(ActuatorSensorEncoder, {"output_joint": "backlash"}),
            transmission=(TransmissionFixed, {"gear": 2.0}),
        )
        model = builder.finalize()
        state, control = model.state(), model.control()
        state.joint_qd.assign(np.array([1.0, 3.0], dtype=np.float32))
        control.actuator_target_pos.fill_(10.0)
        model.actuators[0].step(state, control, dt=0.01)
        np.testing.assert_allclose(control.joint_f.numpy(), [16.0, 0.0], rtol=1e-5, atol=1e-6)


class TestTransmission(unittest.TestCase):
    """Transmissions mapping actuator effort onto several DOFs."""

    def test_transmission_without_state_reads_zeros(self):
        """Read zeros for a state attribute of ``None``: the PD sees zeros and the joint targets.

        Without any state, actuator 0 drives DOF 1 with
        ``2 · 1.0 + 3 · 2.0 + 0.2 = 8.2`` and actuator 1 drives DOF 0 with
        ``2 · 0.5 + 3 · 1.0 + 0.1 = 4.1``. With only the velocities
        ``[0.5, 1.0]``, they drive ``2 · 1.0 + 3 · 1.0 + 0.2 = 5.2`` and
        ``2 · 0.5 + 3 · 0.5 + 0.1 = 2.6``.
        """
        kwargs = {
            "indices": wp.array([1, 0], dtype=wp.uint32),
            "control": ActuatorControlPD(kp=wp.full(2, 2.0, dtype=float), kd=wp.full(2, 3.0, dtype=float)),
        }
        actuator = Actuator(**kwargs, state_pos_attr=None, state_vel_attr=None)
        self.assertEqual(actuator.sim_state().__slots__, ())
        control = {
            "joint_target_q": wp.array([0.5, 1.0], dtype=float),
            "joint_target_qd": wp.array([1.0, 2.0], dtype=float),
            "joint_act": wp.array([0.1, 0.2], dtype=float),
            "joint_f": wp.zeros(2, dtype=float),
        }
        actuator.step({}, control, dt=0.01)
        np.testing.assert_allclose(control["joint_f"].numpy(), [4.1, 8.2], rtol=1e-6)

        actuator = Actuator(**kwargs, state_pos_attr=None)
        control["joint_f"].zero_()
        actuator.step({"joint_qd": wp.array([0.5, 1.0], dtype=float)}, control, dt=0.01)
        np.testing.assert_allclose(control["joint_f"].numpy(), [2.6, 5.2], rtol=1e-6)

    def test_fixed_transmission_fans_effort_out(self):
        """Fan applied and raw effort out to every driven DOF by its gear and efficiency, and refuse implicit mode.

        The joints at 0.1 and 0.2 give ``s = 3 · 0.1 - 0.5 · 0.2 = 0.2``, unscaled
        by the efficiency, so the raw effort is 2 · (1 - 0.2) = 1.6 and the
        applied effort is clamped to 1.
        """
        actuator = Actuator(
            indices=wp.array([[0], [2]], dtype=wp.uint32),
            control=ActuatorControlPD(kp=wp.full(1, 2.0, dtype=float), kd=wp.zeros(1, dtype=float)),
            clamping=[ClampingMaxEffort(max_effort=wp.full(1, 1.0, dtype=float))],
            transmission=TransmissionFixed(
                gear=wp.array([[3.0], [-0.5]], dtype=float), efficiency=wp.array([[0.5], [0.8]], dtype=float)
            ),
            actuator_indices=wp.array([0], dtype=wp.uint32),
            control_computed_output_attr="raw_effort",
        )
        state = types.SimpleNamespace(joint_q=wp.array([0.1, 0.0, 0.2], dtype=float), joint_qd=wp.zeros(3, dtype=float))
        control = types.SimpleNamespace(
            actuator_target_pos=wp.full(1, 1.0, dtype=float),
            actuator_target_vel=wp.zeros(1, dtype=float),
            actuator_feedforward=None,
            joint_f=wp.zeros(3, dtype=float),
            raw_effort=wp.zeros(3, dtype=float),
        )
        actuator.step(state, control, dt=0.01)

        np.testing.assert_allclose(control.joint_f.numpy(), [1.5, 0.0, -0.4], rtol=1e-6)
        np.testing.assert_allclose(control.raw_effort.numpy(), [2.4, 0.0, -0.64], rtol=1e-5)
        with self.assertRaisesRegex(NotImplementedError, "TransmissionFixed"):
            actuator.set_effort_mode_implicit(None)

    def test_differential_actuators_share_joints(self):
        """Drive two joints as a differential with two actuators.

        Actuator "sum" reads and drives ``0.5 (q_L + q_R)`` and actuator
        "difference" ``0.5 (q_R - q_L)``, each with its own target in
        ``actuator_target_pos``. With ``kp = 4``, ``q = 0`` and targets 2 and
        1, the efforts 8 and 4 add up to 0.5 * 8 - 0.5 * 4 = 2 on the left
        joint and 0.5 * 8 + 0.5 * 4 = 6 on the right one.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        base = builder.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA)
        joints = [builder.add_joint_free(base)]
        for _ in range(2):
            wheel = builder.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA)
            joints.append(builder.add_joint_revolute(parent=base, child=wheel, axis=newton.Axis.Z))
        builder.add_articulation(joints)
        dofs = [builder.joint_qd_start[j] for j in joints[1:]]
        coords = [builder.joint_q_start[j] for j in joints[1:]]
        for row in ([0.5, 0.5], [-0.5, 0.5]):
            builder.add_actuator(
                ActuatorControlPD,
                index=dofs,
                pos_index=coords,
                kp=4.0,
                transmission=(TransmissionFixed, {"gear": row}),
            )
        model = builder.finalize()
        (actuator,) = model.actuators

        state, control = model.state(), model.control()
        control.actuator_target_pos.assign([2.0, 1.0])
        actuator.step(state, control, dt=0.01)
        np.testing.assert_allclose(control.joint_f.numpy()[dofs], [2.0, 6.0], rtol=1e-6)

    def test_add_actuator_builds_transmission_in_every_world(self):
        """Offset transmission DOFs per world, group by transmission, and apply one efficiency to all joints."""
        template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        joints = []
        for _ in range(3):
            link = template.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA)
            joints.append(template.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z))
        template.add_articulation(joints)
        template.add_actuator(
            ActuatorControlPD,
            index=[1, 2],
            kp=2.0,
            transmission=(TransmissionFixed, {"gear": [0.5, -1.0], "efficiency": 0.5}),
        )
        template.add_actuator(ActuatorControlPD, index=0, kp=1.0)
        with self.assertRaisesRegex(ValueError, "efficiency must be in"):
            template.add_actuator(ActuatorControlPD, index=0, transmission=(TransmissionFixed, {"efficiency": 1.5}))

        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize()
        state = model.state()
        control = model.control()
        control.joint_target_q.fill_(1.0)
        control.actuator_target_pos.fill_(1.0)
        for actuator in model.actuators:
            actuator.step(state, control, dt=0.01)

        self.assertEqual(len(model.actuators), 2)
        np.testing.assert_allclose(control.joint_f.numpy(), [1.0, 0.5, -1.0] * 2, rtol=1e-6)

        control.clear()
        np.testing.assert_array_equal(control.actuator_target_pos.numpy(), np.zeros(model.actuator_count))


_ROTOR_ARM = 0.2
_ROTOR_DRAG = 0.02
_ROTOR_SPIN = np.array([1.0, -1.0, 1.0, -1.0])
_ROTOR_POSITIONS = np.array([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0]]) * _ROTOR_ARM


def _quadrotor_actuator(
    body: int,
    body_com: wp.array,
    kd: float = 0.0,
    actuator_indices: Sequence[int] = range(4),
    site_quat: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    **kwargs: Any,
) -> Actuator:
    """Build four rotor sites on *body* at ``(±arm, ±arm, 0)``, pushing along site z with alternating drag torque."""
    gears = np.zeros((4, 6))
    gears[:, 2] = 1.0
    gears[:, 5] = _ROTOR_DRAG * _ROTOR_SPIN
    poses = np.hstack([_ROTOR_POSITIONS, np.tile(site_quat, (4, 1))])
    return Actuator(
        indices=wp.full(4, body, dtype=wp.uint32),
        control=ActuatorControlPD(kp=wp.zeros(4, dtype=float), kd=wp.full(4, kd, dtype=float)),
        transmission=TransmissionSite(
            pose=wp.array(poses, dtype=wp.transform),
            gear=wp.array(gears, dtype=wp.spatial_vector),
            body_com=body_com,
        ),
        actuator_indices=wp.array(np.asarray(actuator_indices), dtype=wp.uint32),
        control_output_attr="body_f",
        **{"state_pos_attr": "body_q", "state_vel_attr": "body_qd", **kwargs},
    )


def _quadrotor_wrench(
    rot: np.ndarray, com: np.ndarray, thrust: np.ndarray, site_rot: np.ndarray | None = None
) -> np.ndarray:
    """Return the world wrench about the center of mass of four rotors with *thrust* on a body rotated by *rot*."""
    axis = (rot if site_rot is None else rot @ site_rot)[:, 2]
    force = axis * thrust.sum()
    levers = (_ROTOR_POSITIONS - com) @ rot.T
    torque = np.cross(levers, np.outer(thrust, axis)).sum(axis=0) + axis * _ROTOR_DRAG * (_ROTOR_SPIN @ thrust)
    return np.concatenate([force, torque])


@wp.kernel
def _scale_twist_kernel(twists: wp.array[wp.spatial_vector], scale: float, out: wp.array[wp.spatial_vector]):
    i = wp.tid()
    out[i] = scale * twists[i]


@wp.kernel
def _scale_kernel(values: wp.array[float], scale: float, out: wp.array[float]):
    i = wp.tid()
    out[i] = scale * values[i]


class _DoubledSpeedSensor(ActuatorSensorBase):
    """Sensor in either feedback space that measures twice the velocity."""

    FEEDBACK_SPACES = frozenset(FeedbackSpace)

    def compute(self, positions, velocities, pos_indices, dof_indices, device=None):
        measured = wp.empty_like(velocities)
        wp.launch(_scale_kernel, dim=velocities.shape[0], inputs=[velocities, 2.0], outputs=[measured], device=device)
        return positions, pos_indices, measured, dof_indices


class _DoubledBodyVelocitySensor(ActuatorSensorBase):
    """Sensor on bodies that measures twice the body velocity."""

    def compute(self, positions, velocities, pos_indices, dof_indices, device=None):
        measured = wp.empty_like(velocities)
        wp.launch(
            _scale_twist_kernel, dim=velocities.shape[0], inputs=[velocities, 2.0], outputs=[measured], device=device
        )
        return positions, pos_indices, measured, dof_indices


class TestTransmissionSite(unittest.TestCase):
    """Site transmission: four rotors of a quadrotor, each pushing one body at its site."""

    def test_rotors_write_wrench_about_center_of_mass(self):
        """Rotate each rotor's gear with the body and refer its moment to the center of mass.

        Body 1 is rolled by 30°, moves, spins and has its center of mass off
        the body origin, and the sites are pitched by 20° in the body frame,
        so the rotor axis is the body rotation times the site rotation. Each
        rotor reads the velocity of its site along its gear, so the PD effort
        is ``u - kd ṡ``. Body 1 receives the sum of the
        rotor wrenches about its center of mass on top of the wrench already
        in ``body_f``; body 0 stays untouched.
        """
        kd = 0.5
        com = np.array([0.05, -0.02, 0.01])
        body_com = wp.array([np.zeros(3), com], dtype=wp.vec3)
        pitch = math.radians(20.0)
        site_rot = np.array(
            [[math.cos(pitch), 0.0, math.sin(pitch)], [0.0, 1.0, 0.0], [-math.sin(pitch), 0.0, math.cos(pitch)]]
        )
        site_quat = (0.0, math.sin(0.5 * pitch), 0.0, math.cos(0.5 * pitch))
        actuator = _quadrotor_actuator(body=1, body_com=body_com, kd=kd, site_quat=site_quat)

        angle = math.radians(30.0)
        rot = np.array(
            [[1.0, 0.0, 0.0], [0.0, math.cos(angle), -math.sin(angle)], [0.0, math.sin(angle), math.cos(angle)]]
        )
        quat = [math.sin(0.5 * angle), 0.0, 0.0, math.cos(0.5 * angle)]
        twist = np.array([0.1, 0.2, 0.3, 0.4, -0.5, 0.6])
        prior = np.array([1.0, -2.0, 3.0, 0.1, 0.2, -0.3])
        thrust = np.array([1.0, 2.0, 3.0, 4.0])
        state = types.SimpleNamespace(
            body_q=wp.array([[0.0] * 6 + [1.0], [0.5, 0.0, 1.0, *quat]], dtype=wp.transform),
            body_qd=wp.array([np.zeros(6), twist], dtype=wp.spatial_vector),
        )
        control = types.SimpleNamespace(
            actuator_target_pos=wp.zeros(4, dtype=float),
            actuator_target_vel=wp.zeros(4, dtype=float),
            actuator_feedforward=wp.array(thrust, dtype=float),
            body_f=wp.array([np.zeros(6), prior], dtype=wp.spatial_vector),
        )
        actuator.step(state, control, dt=0.01)

        site_velocity = twist[:3] + np.cross(twist[3:], (_ROTOR_POSITIONS - com) @ rot.T)
        axis = (rot @ site_rot)[:, 2]
        s_dot = site_velocity @ axis + _ROTOR_DRAG * _ROTOR_SPIN * (axis @ twist[3:])
        expected = prior + _quadrotor_wrench(rot, com, thrust - kd * s_dot, site_rot)
        np.testing.assert_allclose(control.body_f.numpy(), [np.zeros(6), expected], rtol=1e-5, atol=1e-5)

        sensed = _quadrotor_actuator(
            body=1, body_com=body_com, kd=kd, site_quat=site_quat, sensor=_DoubledBodyVelocitySensor()
        )
        control.body_f.assign([np.zeros(6), prior])
        sensed.step(state, control, dt=0.01)
        expected = prior + _quadrotor_wrench(rot, com, thrust - kd * 2.0 * s_dot, site_rot)
        np.testing.assert_allclose(control.body_f.numpy(), [np.zeros(6), expected], rtol=1e-5, atol=1e-5)

        with self.assertRaisesRegex(NotImplementedError, "TransmissionSite"):
            actuator.set_effort_mode_implicit(None)

    def test_builder_sites_match_direct_actuator(self):
        """Add the rotors with add_actuator at sites of two copied worlds, like an actuator built by hand.

        The builder takes each rotor's body and pose from its site, offsets
        the bodies per world and reads ``body_q``, ``body_qd`` and writes
        ``body_f``. Both worlds receive the wrenches of hand-built actuators
        on their bodies.
        """
        kd, com = 0.5, (0.05, -0.02, 0.01)
        quadrotor = newton.ModelBuilder()
        body = quadrotor.add_body(mass=1.0, com=wp.vec3(*com), inertia=wp.mat33(np.eye(3) * 0.01))
        for i, position in enumerate(_ROTOR_POSITIONS):
            quadrotor.add_site(body, xform=wp.transform(wp.vec3(*position), wp.quat_identity()), label=f"rotor{i}")
            gear = [0.0, 0.0, 1.0, 0.0, 0.0, _ROTOR_DRAG * _ROTOR_SPIN[i]]
            quadrotor.add_actuator(
                ActuatorControlPD, kp=0.0, kd=kd, transmission=(TransmissionSite, {"site": f"rotor{i}", "gear": gear})
            )
        with self.assertRaisesRegex(ValueError, "omit index"):
            quadrotor.add_actuator(ActuatorControlPD, index=0, transmission=(TransmissionSite, {"site": "rotor0"}))
        builder = newton.ModelBuilder()
        builder.replicate(quadrotor, 2)
        model = builder.finalize()
        (actuator,) = model.actuators
        np.testing.assert_array_equal(actuator.indices.numpy(), [0, 0, 0, 0, 1, 1, 1, 1])

        state, control = model.state(), model.control()
        quat = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.4)
        state.body_q.assign([wp.transform_identity(), wp.transform(wp.vec3(0.5, 0.0, 1.0), quat)])
        state.body_qd.assign([[0.1, 0.2, 0.3, 0.4, -0.5, 0.6], [-0.2, 0.1, 0.0, 0.3, 0.2, -0.1]])
        thrust = np.arange(1.0, 9.0)
        control.actuator_feedforward.assign(thrust)
        actuator.step(state, control, dt=0.01)

        expected = wp.zeros(2, dtype=wp.spatial_vector)
        for world in range(2):
            _quadrotor_actuator(body=world, body_com=model.body_com, kd=kd).step(
                state,
                {
                    "actuator_target_pos": wp.zeros(4, dtype=float),
                    "actuator_target_vel": wp.zeros(4, dtype=float),
                    "actuator_feedforward": wp.array(thrust[4 * world : 4 * world + 4], dtype=float),
                    "body_f": expected,
                },
                dt=0.01,
            )
        np.testing.assert_allclose(control.body_f.numpy(), expected.numpy(), rtol=1e-5, atol=1e-5)

    def test_builder_feedback_space_actuator_registers_rotor_speed(self):
        """Group rotors by feedback space and read the rotor speed from ``Control.actuator_vel``.

        The rotor with ``feedback_space="actuator"`` gets its own actuator,
        reads its speed from the registered ``Control.actuator_vel`` at its
        actuator index 1, so its PD effort is ``u - kd · ω``.
        """
        kd, thrust, speed = 0.5, 2.0, 3.0
        builder = newton.ModelBuilder()
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        builder.add_site(body, label="rotor")
        gear = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        for feedback_space in ("transmission", "actuator"):
            builder.add_actuator(
                ActuatorControlPD,
                kp=0.0,
                kd=kd,
                transmission=(TransmissionSite, {"site": "rotor", "gear": gear}),
                feedback_space=feedback_space,
            )
        model = builder.finalize()
        _, rotor = model.actuators
        self.assertIs(rotor.feedback_space, newton.actuators.FeedbackSpace.ACTUATOR)

        state, control = model.state(), model.control()
        control.actuator_feedforward.fill_(thrust)
        control.actuator_vel.assign([0.0, speed])
        rotor.step(state, control, dt=0.01)
        np.testing.assert_allclose(control.body_f.numpy()[body], [0.0, 0.0, thrust - kd * speed, 0.0, 0.0, 0.0])

    def test_builder_site_follows_collapsed_fixed_joint(self):
        """Move a rotated site actuator to the body a rotated fixed joint welds its body to.

        The wrench of the site, with its pose composed through the joint, acts
        on that body about its new center of mass.
        """
        builder = newton.ModelBuilder()
        inertia = wp.mat33(np.eye(3) * 0.01)
        base = builder.add_body(mass=1.0, inertia=inertia)
        prop = builder.add_link(mass=1.0, inertia=inertia)
        parent_xform = wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.7))
        child_xform = wp.transform(wp.vec3(0.0, 0.2, 0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.4))
        site_xform = wp.transform(wp.vec3(0.1, 0.0, 0.3), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.9))
        builder.add_joint_fixed(base, prop, parent_xform=parent_xform, child_xform=child_xform)
        builder.add_site(prop, xform=site_xform, label="rotor")
        gear = [1.0, 0.0, 2.0, 0.0, 0.5, 0.0]
        builder.add_actuator(
            ActuatorControlPD, kp=0.0, kd=0.0, transmission=(TransmissionSite, {"site": "rotor", "gear": gear})
        )
        builder.add_body(mass=1.0, inertia=inertia)
        builder.collapse_fixed_joints()
        model = builder.finalize()
        (actuator,) = model.actuators
        np.testing.assert_array_equal(actuator.indices.numpy(), [base])

        state, control = model.state(), model.control()
        control.actuator_feedforward.fill_(2.0)
        actuator.step(state, control, dt=0.01)

        site = parent_xform * wp.transform_inverse(child_xform) * site_xform
        rot = np.array(wp.quat_to_matrix(wp.transform_get_rotation(site))).reshape(3, 3)
        force = 2.0 * rot @ gear[:3]
        lever = np.array(wp.transform_get_translation(site)) - model.body_com.numpy()[base]
        expected = np.concatenate([force, 2.0 * rot @ gear[3:] + np.cross(lever, force)])
        np.testing.assert_allclose(control.body_f.numpy()[base], expected, atol=1e-5)

    def test_feedback_space_actuator_reads_rotor_speed(self):
        """Read the rotor speeds per actuator from the control instead of mapping the body velocity.

        With ``FeedbackSpace.ACTUATOR``, the actuators read ``actuator_vel``
        and their targets through ``actuator_indices`` ``[3, 1, 4, 0]`` and
        never ``body_qd``, so the PD effort is ``u - kd · ω``. The
        transmission still reads ``body_q``; without it, stepping is an error.
        """
        kd = 0.1
        body_com = wp.zeros(1, dtype=wp.vec3)
        indices = [3, 1, 4, 0]
        actuator = _quadrotor_actuator(
            body=0,
            body_com=body_com,
            kd=kd,
            actuator_indices=indices,
            feedback_space="actuator",
            state_pos_attr="joint_q",
            state_vel_attr="joint_qd",
        )
        self.assertEqual((actuator.state_pos_attr, actuator.state_vel_attr), ("actuator_pos", "actuator_vel"))
        self.assertEqual(set(actuator.sim_state().__slots__), {"body_q"})
        self.assertTrue({"actuator_pos", "actuator_vel"} <= set(actuator.sim_control().__slots__))
        with self.assertRaisesRegex(NotImplementedError, "FeedbackSpace.ACTUATOR"):
            actuator.set_effort_mode_implicit(None)
        with self.assertRaisesRegex(NotImplementedError, "_DoubledBodyVelocitySensor does not support"):
            _quadrotor_actuator(
                body=0, body_com=body_com, sensor=_DoubledBodyVelocitySensor(), feedback_space="actuator"
            )

        speed = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        thrust = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
        state = {"body_q": wp.array([wp.transform_identity()], dtype=wp.transform)}
        control = {
            "actuator_pos": wp.zeros(5, dtype=float),
            "actuator_vel": wp.array(speed, dtype=float),
            "actuator_target_pos": wp.zeros(5, dtype=float),
            "actuator_target_vel": wp.zeros(5, dtype=float),
            "actuator_feedforward": wp.array(thrust, dtype=float),
            "body_f": wp.zeros(1, dtype=wp.spatial_vector),
        }
        actuator.step(state, control, dt=0.01)

        expected = _quadrotor_wrench(np.eye(3), np.zeros(3), thrust[indices] - kd * speed[indices])
        np.testing.assert_allclose(control["body_f"].numpy()[0], expected, rtol=1e-5, atol=1e-5)
        with self.assertRaisesRegex(ValueError, "TransmissionSite reads the body poses"):
            actuator.step({}, control, dt=0.01)

        sensed = _quadrotor_actuator(
            body=0,
            body_com=body_com,
            kd=kd,
            actuator_indices=indices,
            feedback_space="actuator",
            state_pos_attr="joint_q",
            state_vel_attr="joint_qd",
            sensor=_DoubledSpeedSensor(),
        )
        control["body_f"].zero_()
        sensed.step(state, control, dt=0.01)
        expected = _quadrotor_wrench(np.eye(3), np.zeros(3), thrust[indices] - kd * 2.0 * speed[indices])
        np.testing.assert_allclose(control["body_f"].numpy()[0], expected, rtol=1e-5, atol=1e-5)

    def test_tilted_quadrotor_climbs_and_yaws(self):
        """Fly a tilted quadrotor whose mixer asks for hover thrust and a yaw torque.

        The rotors read only the body poses, like a feedforward thrust command. The body
        starts rolled by 0.3 rad. The mixer inverts the 4x4 allocation matrix
        for thrust ``m g`` and yaw torque 0.01 N·m, so no torque acts about
        the body's x and y axes and the body spins about its z axis, a
        principal axis. The thrust stays along body z, so after ``t`` the
        velocity is ``(R z g - g z) t`` and the angular velocity
        ``R z τ / I_zz t``. That holds only if the transmission rotates the
        wrench with the body in every step.
        """
        mass, inertia_z, yaw_torque, roll, gravity = 1.0, 0.02, 0.01, 0.3, 9.81
        builder = newton.ModelBuilder()
        body = builder.add_body(
            mass=mass,
            inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, inertia_z),
            xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), roll)),
        )
        model = builder.finalize()
        actuator = _quadrotor_actuator(
            body=body,
            body_com=model.body_com,
            state_pos_attr=None,
            state_vel_attr=None,
        )
        allocation = np.vstack([np.ones(4), _ROTOR_POSITIONS[:, 1], -_ROTOR_POSITIONS[:, 0], _ROTOR_DRAG * _ROTOR_SPIN])
        thrust = np.linalg.solve(allocation, [mass * gravity, 0.0, 0.0, yaw_torque])

        solver = newton.solvers.SolverXPBD(model)
        state_0, state_1, control = model.state(), model.state(), model.control()
        sim_control = {
            "actuator_target_pos": wp.zeros(4, dtype=float),
            "actuator_target_vel": wp.zeros(4, dtype=float),
            "actuator_feedforward": wp.array(thrust, dtype=float),
            "body_f": control.body_f,
        }
        dt, steps = 0.002, 250
        for _ in range(steps):
            control.body_f.zero_()
            actuator.step(state_0, sim_control, dt=dt)
            solver.step(state_0, state_1, control, None, dt)
            state_0, state_1 = state_1, state_0

        t = dt * steps
        axis = np.array([0.0, -math.sin(roll), math.cos(roll)])
        expected_twist = np.concatenate([(axis - [0.0, 0.0, 1.0]) * gravity * t, axis * yaw_torque / inertia_z * t])
        np.testing.assert_allclose(state_0.body_qd.numpy()[body], expected_twist, atol=2e-3)


# ---------------------------------------------------------------------------
# 3. Clamping
# ---------------------------------------------------------------------------


class TestClampingCurrentDuty(unittest.TestCase):
    """ClampingCurrentDuty: current limit, then duty limit, with firmware estimates of the motor."""

    def test_modify_forces(self):
        """Construct the clamp directly and call modify_forces() with each limit.

        Slot 0 is within both limits, slot 1 is narrowed by the current limit,
        slot 2 is clamped to -1, and slot 3 overspeeds: its current
        window lies above the duty limit, so the duty limit wins.
        """
        kt, resistance, max_current, voltage = 0.5, 2.0, 1.0, 10.0
        commanded = [0.1, 0.6, -2.0, 0.0]
        qd = [0.5, -1.0, 2.0, 30.0]
        n = len(commanded)

        def _f(vals: Sequence[float]) -> wp.array[float]:
            return wp.array(vals, dtype=wp.float32)

        indices = wp.array(list(range(n)), dtype=wp.uint32)
        clamp = ClampingCurrentDuty(
            max_current=_f([max_current, max_current, 0.0, max_current]),
            kt_estimate=_f([kt] * n),
            resistance_estimate=_f([resistance] * n),
        )
        dst = wp.zeros(n, dtype=wp.float32)

        clamp.modify_forces(
            _f(commanded),
            dst,
            wp.zeros(n, dtype=wp.float32),
            _f(qd),
            indices,
            indices,
            supply_voltage=_f([voltage] * n),
        )

        np.testing.assert_allclose(dst.numpy(), [0.1, 0.15, -1.0, 1.0], rtol=1e-5)

    def test_voltage_estimate(self):
        """Select input or nominal sensing while the actuator uses actual voltage.

        Run the full PD-to-duty-to-torque pipeline on CPU and CUDA. Include
        zero supply, overspeed, gradients, and graph replay with changed supply.
        """
        source = ClampingCurrentDuty.VoltageSource
        for device in get_test_devices():
            for mode in source:
                with self.subTest(device=device, mode=mode), wp.ScopedDevice(device):

                    def array(values):
                        return wp.array(values, dtype=float, requires_grad=True)

                    supply = array([10.0, 10.0, 10.0, 0.0, 10.0])
                    indices = wp.array(list(range(5)), dtype=wp.uint32)
                    motor = MotorDC(
                        kt=array([0.5] * 5),
                        resistance=array([2.0] * 5),
                        supply_voltage=supply,
                        use_power_supply=wp.ones(5, dtype=float),
                    )
                    clamp = ClampingCurrentDuty(
                        max_current=array([1.0] * 5),
                        voltage_source=mode,
                        voltage_estimate=array([10.0, 5.0, 20.0, 10.0, 10.0]) if mode is source.NOMINAL else None,
                    )
                    drive = ActuatorControlPD(output_space=OutputSpace.DUTY, kp=array([0.6] * 5), kd=array([0.0] * 5))
                    actuator = Actuator(
                        indices=indices,
                        control=drive,
                        clamping=[clamp],
                        motor=motor,
                        actuator_indices=indices,
                        requires_grad=True,
                    )
                    self.assertIs(clamp.kt_estimate, motor.kt)
                    self.assertIs(clamp.resistance_estimate, motor.resistance)
                    state, control = actuator.sim_state(), actuator.sim_control()
                    state.joint_q = wp.zeros(5, dtype=float)
                    state.joint_qd = array([0.0, 0.0, 0.0, 4.0, 30.0])
                    control.joint_target_q = wp.ones(5, dtype=float)
                    control.joint_target_qd = wp.zeros(5, dtype=float)
                    control.joint_f = wp.zeros(5, dtype=float, requires_grad=True)
                    control.actuator_supply_voltage = supply
                    control.actuator_supply_current = wp.zeros(5, dtype=float, requires_grad=True)
                    control.actuator_supply_conductance = wp.zeros(5, dtype=float, requires_grad=True)
                    nominal = mode is source.NOMINAL
                    with wp.Tape() as tape:
                        actuator.step(state, control, dt=0.01)
                    expected = [0.5, 1.0, 0.25, -0.5, -1.25] if nominal else [0.5, 0.5, 0.5, -0.5, -1.25]
                    np.testing.assert_allclose(control.joint_f.numpy(), expected, atol=1e-6)
                    expected_current = [0.2, 0.8, 0.05, 0.0, -2.5] if nominal else [0.2, 0.2, 0.2, 0.0, -2.5]
                    np.testing.assert_allclose(control.actuator_supply_current.numpy(), expected_current, atol=1e-6)
                    tape.backward(grads={control.joint_f: wp.ones(5, dtype=float)})
                    expected_grad = [0.05, 0.1, 0.025, 0.25] if nominal else [0.0, 0.0, 0.0, 0.25]
                    np.testing.assert_allclose(supply.grad.numpy()[[0, 1, 2, 4]], expected_grad, atol=1e-6)
                    if device.is_cuda:
                        with wp.ScopedCapture() as capture:
                            control.joint_f.zero_()
                            actuator.step(state, control, dt=0.01)
                        supply.assign([5.0, 5.0, 5.0, 0.0, 5.0])
                        wp.capture_launch(capture.graph)
                        expected = [0.25, 0.5, 0.125, -0.5, -2.5] if nominal else [0.5, 0.5, 0.5, -0.5, -2.5]
                        np.testing.assert_allclose(control.joint_f.numpy(), expected, atol=1e-6)

    def test_voltage_source_validation(self):
        """Require the selected voltage source without silently using another source."""
        source = ClampingCurrentDuty.VoltageSource
        for invalid in (None, 0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "voltage_estimate"):
                ClampingCurrentDuty.resolve_arguments({"voltage_source": source.NOMINAL, "voltage_estimate": invalid})
        for invalid in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(min_voltage_estimate=invalid), self.assertRaisesRegex(ValueError, "min_voltage_estimate"):
                ClampingCurrentDuty.resolve_arguments({"min_voltage_estimate": invalid})
        with self.assertRaisesRegex(ValueError, "voltage_estimate"):
            ClampingCurrentDuty.resolve_arguments({"voltage_source": source.INPUT, "voltage_estimate": 12.0})
        with self.assertRaises(ValueError):
            ClampingCurrentDuty.resolve_arguments({"voltage_source": "unknown"})

        def array(values):
            return wp.array(values, dtype=float)

        params = {"max_current": array([1.0]), "kt_estimate": array([0.5]), "resistance_estimate": array([2.0])}
        indices = wp.array([0], dtype=wp.uint32)
        positions = array([0.0])
        command, result = array([0.8]), array([0.0])
        nominal = ClampingCurrentDuty(**params, voltage_source=source.NOMINAL, voltage_estimate=array([10.0]))
        nominal.modify_forces(command, result, positions, positions, indices, indices)
        np.testing.assert_allclose(result.numpy(), [0.2])
        # Even a different supplied voltage must not override NOMINAL mode.
        nominal.modify_forces(command, result, positions, positions, indices, indices, supply_voltage=array([5.0]))
        np.testing.assert_allclose(result.numpy(), [0.2])
        live = ClampingCurrentDuty(**params, voltage_source=source.INPUT)
        with self.assertRaisesRegex(ValueError, "INPUT"):
            live.modify_forces(command, result, positions, positions, indices, indices)
        live.modify_forces(command, result, positions, positions, indices, indices, supply_voltage=array([5.0]))
        np.testing.assert_allclose(result.numpy(), [0.4])
        live.modify_forces(command, result, positions, positions, indices, indices, supply_voltage=array([0.0]))
        np.testing.assert_allclose(result.numpy(), [0.8])
        # Use back EMF to make the current window change duty even at low voltage.
        # At and below the threshold, only the fixed duty bound should apply.
        threshold = ClampingCurrentDuty(**params, min_voltage_estimate=array([0.5]))
        command.assign([-2.0])
        velocity = array([6.0])
        for voltage, expected in ((0.0, -1.0), (0.25, -1.0), (0.5, -1.0), (0.75, 1.0)):
            with self.subTest(voltage=voltage):
                threshold.modify_forces(
                    command, result, positions, velocity, indices, indices, supply_voltage=array([voltage])
                )
                np.testing.assert_allclose(result.numpy(), [expected])
        nominal_threshold = ClampingCurrentDuty(
            **params, voltage_source=source.NOMINAL, voltage_estimate=array([0.25]), min_voltage_estimate=array([0.5])
        )
        nominal_threshold.modify_forces(command, result, positions, velocity, indices, indices)
        np.testing.assert_allclose(result.numpy(), [-1.0])
        with self.assertRaisesRegex(ValueError, "shape"):
            ClampingCurrentDuty(**params, min_voltage_estimate=array([0.5, 0.5]))
        with self.assertRaisesRegex(ValueError, "shape"):
            live.modify_forces(
                command, result, positions, positions, indices, indices, supply_voltage=array([5.0, 5.0])
            )
        with self.assertRaisesRegex(ValueError, "NOMINAL"):
            ClampingCurrentDuty(**params, voltage_source=source.NOMINAL)
        with self.assertRaisesRegex(ValueError, "NOMINAL"):
            ClampingCurrentDuty(**params, voltage_estimate=array([10.0]))

    def test_firmware_estimates(self):
        """Use firmware estimates that differ from the motor when computing limits and physical motor effort."""
        for name in ("kt_estimate", "resistance_estimate"):
            for invalid in (0.0, -1.0, float("nan"), float("inf")):
                params = {"kt_estimate": 1.0, "resistance_estimate": 4.0, name: invalid}
                with self.subTest(parameter=name, value=invalid), self.assertRaisesRegex(ValueError, name):
                    ClampingCurrentDuty.resolve_arguments(params)
        builder = newton.ModelBuilder()
        link = builder.add_link()
        joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        clamping = [
            (
                ClampingCurrentDuty,
                {
                    "max_current": 1.0,
                    "kt_estimate": 1.0,
                    "resistance_estimate": 4.0,
                    "voltage_source": ClampingCurrentDuty.VoltageSource.NOMINAL,
                    "voltage_estimate": 12.0,
                    "min_voltage_estimate": 0.5,
                },
            )
        ]
        with self.assertRaisesRegex(ValueError, "DUTY control requires a motor"):
            builder.add_actuator(
                ActuatorControlPD,
                output_space=OutputSpace.DUTY,
                index=builder.joint_qd_start[joint],
                kp=1.0,
                clamping=clamping,
            )
        builder.add_actuator(
            ActuatorControlPD,
            output_space=OutputSpace.DUTY,
            index=builder.joint_qd_start[joint],
            kp=1.0,
            clamping=clamping,
            motor=(MotorDC, {"kt": 0.5, "resistance": 2.0, "supply_voltage": 12.0}),
        )
        model = builder.finalize()
        (actuator,) = model.actuators
        (clamp,) = actuator.clamping
        np.testing.assert_array_equal(clamp.kt_estimate.numpy(), [1.0])
        np.testing.assert_array_equal(clamp.resistance_estimate.numpy(), [4.0])
        np.testing.assert_array_equal(actuator.motor.kt.numpy(), [0.5])
        np.testing.assert_array_equal(actuator.motor.resistance.numpy(), [2.0])
        np.testing.assert_array_equal(clamp.voltage_estimate.numpy(), [12.0])
        np.testing.assert_array_equal(clamp.min_voltage_estimate.numpy(), [0.5])
        state, control = model.state(), model.control()
        control.joint_target_q.fill_(1.0)
        state.joint_qd.fill_(2.0)
        actuator.step(state, control, dt=0.01)
        # Firmware bounds duty at (1 * 2 + 4 * 1) / 12 = 0.5.
        # Physical torque is 0.5 * (12 * 0.5 - 0.5 * 2) / 2 = 1.25.
        np.testing.assert_allclose(control.joint_f.numpy(), [1.25])
        clamp.resistance_estimate.fill_(2.0)
        control.joint_f.zero_()
        actuator.step(state, control, dt=0.01)
        np.testing.assert_allclose(control.joint_f.numpy(), [0.75])
        np.testing.assert_array_equal(actuator.motor.resistance.numpy(), [2.0])


class TestClampingMaxEffort(unittest.TestCase):
    """ClampingMaxEffort: output is clamped to +/-max_effort."""

    def test_modify_forces(self):
        """Construct clamping directly and call modify_forces()."""
        max_f = 50.0
        n = 3
        clamp = ClampingMaxEffort(max_effort=wp.array([max_f] * n, dtype=wp.float32))

        src_vals = [100.0, -80.0, 30.0]
        src = wp.array(src_vals, dtype=wp.float32)
        dst = wp.zeros(n, dtype=wp.float32)
        indices = wp.array(list(range(n)), dtype=wp.uint32)

        clamp.modify_forces(src, dst, wp.zeros(n, dtype=wp.float32), wp.zeros(n, dtype=wp.float32), indices, indices)

        result = dst.numpy()
        for i, s in enumerate(src_vals):
            expected = max(min(s, max_f), -max_f)
            self.assertAlmostEqual(result[i], expected, places=5, msg=f"DOF {i}")


class TestClampingEffortSpeed(unittest.TestCase):
    """DC motor torque-speed curve: clamp = saturation * (1 - v/v_limit)."""

    def test_modify_forces(self):
        """Construct clamping directly and call modify_forces() at several velocity points."""
        sat, v_lim, max_f = 100.0, 10.0, 200.0
        clamp = ClampingEffortSpeed(
            saturation_effort=wp.array([sat], dtype=wp.float32),
            velocity_limit=wp.array([v_lim], dtype=wp.float32),
            max_motor_effort=wp.array([max_f], dtype=wp.float32),
        )
        indices = wp.array([0], dtype=wp.uint32)
        raw_force = 500.0

        for qd in [0.0, 5.0, 10.0, -5.0]:
            src = wp.array([raw_force], dtype=wp.float32)
            dst = wp.zeros(1, dtype=wp.float32)
            vel = wp.array([qd], dtype=wp.float32)

            clamp.modify_forces(src, dst, wp.zeros(1, dtype=wp.float32), vel, indices, indices)

            tau_max = min(sat * (1.0 - qd / v_lim), max_f)
            tau_min = max(sat * (-1.0 - qd / v_lim), -max_f)
            expected = max(min(raw_force, tau_max), tau_min)
            self.assertAlmostEqual(dst.numpy()[0], expected, places=3, msg=f"qd={qd}")

    def test_dc_motor_retune_takes_effect(self):
        """Retuning the envelope must change the clamp, in both effort modes.

        ``corner_velocity`` used to be computed once at construction. After a
        retune through the live parameter views it described a different motor,
        which could invert the clamp bounds and let through more effort than
        ``max_motor_effort``. It is now derived from the live parameters
        wherever it is needed.
        """
        device = wp.get_device()
        h = 0.01
        qd0 = 10.0
        sat, vel_lim = 10.0, 5.0

        def run(max_e: float, implicit: bool) -> tuple[float, float]:
            model = _build_pendulum(device)
            state = model.state()
            state.joint_q.assign(np.array([0.0], dtype=np.float32))
            state.joint_qd.assign(np.array([qd0], dtype=np.float32))
            control = model.control()
            control.joint_target_q.assign(np.array([1.0], dtype=np.float32))
            clamp = ClampingEffortSpeed(
                saturation_effort=wp.array([sat], dtype=float, device=device),
                velocity_limit=wp.array([vel_lim], dtype=float, device=device),
                max_motor_effort=wp.array([20.0], dtype=float, device=device),
            )
            response = JointSpaceResponse(model)
            actuator = Actuator(
                indices=wp.array([0], dtype=wp.uint32, device=device),
                control=ActuatorControlPD(
                    kp=wp.array([5.0e4], dtype=float, device=device),
                    kd=wp.zeros(1, dtype=float, device=device),
                ),
                clamping=[clamp],
                control_target_pos_attr="joint_target_q",
                control_target_vel_attr="joint_target_qd",
            )
            if implicit:
                actuator.set_effort_mode_implicit(response=response)
            # Retune through the (possibly view-backed) parameter array.
            clamp.max_motor_effort.assign(np.array([max_e], dtype=np.float32))
            control.joint_f.zero_()
            _refresh_and_step(actuator, response, state, control, h)
            return float(control.joint_f.numpy()[0]), float(response.inverse_blocks.numpy()[0, 0, 0])

        # Explicit mode clamps at the measured velocity, so the envelope is exact:
        #   corner = vel_lim * (1 + max_e/sat); vel = clip(qd0, +/-corner)
        #   effort = clip(kp*e, sat*(-1 - vel/vel_lim), sat*(1 - vel/vel_lim)) then +/-max_e
        for max_e, expected in ((20.0, -10.0), (5.0, -5.0)):
            self.assertAlmostEqual(run(max_e, implicit=False)[0], expected, places=3)

        # Implicit mode clamps at the *predicted* velocity, so the effort must be
        # the envelope evaluated at the velocity its own impulse produces.
        for max_e in (20.0, 5.0):
            effort, alpha = run(max_e, implicit=True)
            qd_pred = qd0 + alpha * h * effort
            self.assertAlmostEqual(effort, _dc_envelope(sat, vel_lim, max_e, qd_pred), places=3)

        self.assertLess(abs(run(5.0, implicit=True)[0]), abs(run(20.0, implicit=True)[0]))


def _dc_bounds(sat: float, vel_lim: float, max_e: float, qd: float) -> tuple[float, float]:
    """DC-motor effort interval at velocity *qd*, mirroring ClampingEffortSpeed."""
    corner = vel_lim * (1.0 + max_e / sat) if sat > 0.0 else vel_lim
    vel = float(np.clip(qd, -corner, corner))
    return (
        max(sat * (-1.0 - vel / vel_lim), -max_e),
        min(sat * (1.0 - vel / vel_lim), max_e),
    )


def _dc_envelope(sat: float, vel_lim: float, max_e: float, qd: float) -> float:
    """Upper DC-motor effort bound at *qd*; a hard-driven drive lands here."""
    return _dc_bounds(sat, vel_lim, max_e, qd)[1]


class TestClampingPositionBased(unittest.TestCase):
    """Position-based clamping with angle-dependent lookup table."""

    def test_modify_forces(self):
        """Construct clamping directly and verify interpolated angle-dependent limits."""
        angles = (-1.0, 0.0, 1.0)
        torques = (10.0, 30.0, 50.0)
        device = wp.get_device()
        clamp = ClampingPositionBased(lookup_positions=angles, lookup_efforts=torques)
        clamp.finalize(device, 1)

        raw_force = 999.0
        indices = wp.array([0], dtype=wp.uint32, device=device)

        for pos, expected_limit in [(-1.0, 10.0), (0.0, 30.0), (1.0, 50.0), (-0.5, 20.0), (0.5, 40.0)]:
            src = wp.array([raw_force], dtype=wp.float32, device=device)
            dst = wp.zeros(1, dtype=wp.float32, device=device)
            positions = wp.array([pos], dtype=wp.float32, device=device)

            clamp.modify_forces(
                src, dst, positions, wp.zeros(1, dtype=wp.float32, device=device), indices, indices, device=device
            )

            self.assertAlmostEqual(dst.numpy()[0], expected_limit, places=2, msg=f"pos={pos}")

    def test_limit_gradient(self):
        """The gradient of the limit over the position is the slope of the table."""
        clamp = ClampingPositionBased(lookup_positions=(-1.0, 0.0, 1.0, 2.0), lookup_efforts=(10.0, 30.0, 70.0, 80.0))
        clamp.finalize(wp.get_device(), 1)
        indices = wp.array([0], dtype=wp.uint32)
        src = wp.array([999.0], dtype=wp.float32)
        dst = wp.zeros(1, dtype=wp.float32, requires_grad=True)
        positions = wp.array([0.5], dtype=wp.float32, requires_grad=True)
        with wp.Tape() as tape:
            clamp.modify_forces(src, dst, positions, wp.zeros(1, dtype=wp.float32), indices, indices)
        tape.backward(grads={dst: wp.ones(1, dtype=wp.float32)})
        self.assertAlmostEqual(positions.grad.numpy()[0], 40.0, places=4)


# ---------------------------------------------------------------------------
# 4. Actuator pipeline — full step() integration
# ---------------------------------------------------------------------------

_MAX_EFFORT = 10.0
_DC_SATURATION, _DC_VELOCITY_LIMIT, _DC_MAX_EFFORT = 200.0, 2.0, 1.0e6
_POSITION_LOOKUP_POSITIONS = (0.0, 1.0)
_POSITION_LOOKUP_EFFORTS = (200.0, 0.0)


def _pipeline_clamping(
    clamp: str | None,
    device: wp.Device,
    n: int,
) -> tuple[list[ClampingBase] | None, Callable[[float, float], tuple[float, float]]]:
    """Return the clamping list for *clamp* and its NumPy ``(q, qd) -> (lo, hi)`` law."""
    if clamp is None:
        return None, lambda q, qd: (-np.inf, np.inf)

    def _full(value: float) -> wp.array[float]:
        return wp.array(np.full(n, value, dtype=np.float32), dtype=float, device=device)

    if clamp == "max_effort":
        clamping = [ClampingMaxEffort(max_effort=_full(_MAX_EFFORT))]
        return clamping, lambda q, qd: (-_MAX_EFFORT, _MAX_EFFORT)

    if clamp == "dc_motor":
        clamping = [
            ClampingEffortSpeed(
                saturation_effort=_full(_DC_SATURATION),
                velocity_limit=_full(_DC_VELOCITY_LIMIT),
                max_motor_effort=_full(_DC_MAX_EFFORT),
            )
        ]

        def limit(q: float, qd: float) -> tuple[float, float]:
            envelope = _DC_SATURATION * (1.0 - qd / _DC_VELOCITY_LIMIT)
            reverse = _DC_SATURATION * (-1.0 - qd / _DC_VELOCITY_LIMIT)
            return max(reverse, -_DC_MAX_EFFORT), min(envelope, _DC_MAX_EFFORT)

        return clamping, limit

    if clamp == "position":
        clamping = [
            ClampingPositionBased(
                lookup_positions=_POSITION_LOOKUP_POSITIONS,
                lookup_efforts=_POSITION_LOOKUP_EFFORTS,
            )
        ]

        def limit(q: float, qd: float) -> tuple[float, float]:
            effort = float(np.interp(q, _POSITION_LOOKUP_POSITIONS, _POSITION_LOOKUP_EFFORTS))
            return -effort, effort

        return clamping, limit

    if clamp in ("max_effort_then_open", "open_then_max_effort"):
        # A DC-motor clamp with bounds far outside anything the solve produces is
        # a no-op, so stacking it either side of the max-effort clamp must leave
        # the result unchanged.
        open_clamp = ClampingEffortSpeed(
            saturation_effort=_full(1.0e9),
            velocity_limit=_full(1.0e9),
            max_motor_effort=_full(1.0e9),
        )
        bound = ClampingMaxEffort(max_effort=_full(_MAX_EFFORT))
        order = [bound, open_clamp] if clamp == "max_effort_then_open" else [open_clamp, bound]
        return order, lambda q, qd: (-_MAX_EFFORT, _MAX_EFFORT)

    raise ValueError(f"unknown clamp kind: {clamp}")


def _solve_clamped_effort(
    residual: Callable[[float], float],
    bound: float = 1.0e12,
    iterations: int = 200,
) -> float:
    """Bisect ``residual(tau) = clamped_force(tau) - tau``, which decreases in tau.

    Fixed-point iteration diverges at stiff gains (the map's slope is
    ``-alpha*dt^2*kp``), so the reference bisects instead. Monotonicity holds
    because both the control law and the clamp bounds fall as tau rises. Only
    valid for a single DOF; the unclamped law is linear and solved directly.
    """
    lo, hi = -bound, bound
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class TestActuatorStep(unittest.TestCase):
    """Actuator.step() integration: solver step, response refresh, actuator step."""

    def run_test_actuator_pipeline(self, **config):
        """Run one pipeline configuration.

        Args:
            **config: Keywords accepted by :meth:`_run_actuator_pipeline`, plus
                an optional ``device``, defaulting to the current Warp device.
        """
        device = config.pop("device", None) or wp.get_device()
        self._run_actuator_pipeline(device, **config)

    def _run_actuator_pipeline(
        self,
        device: wp.Device,
        *,
        control_kind: str = "pd",
        clamp: str | None = None,
        implicit: bool = True,
        dofs: int = 1,
        kp: float | Sequence[float] = 500.0,
        kd: float | Sequence[float] = 5.0,
        ki: float | Sequence[float] = 50.0,
        integral_max: float | Sequence[float] = 1.0e9,
        q0: float | Sequence[float] = 0.2,
        qd0: float | Sequence[float] = 0.0,
        target: float | Sequence[float] = 1.0,
        dt: float = 0.01,
        steps: int = 1,
        retune: bool = False,
        expect: str | None = None,
        check_forces: bool = True,
        expect_integral_saturated: bool = False,
        worlds: int = 1,
        actuated: Sequence[int] | None = None,
        bias_force: bool = False,
    ) -> None:
        """Run the actuator pipeline for one control / clamp / effort-mode combination.

        Each step follows the order a simulation uses: zero the forces, refresh
        the response at the step-start pose, step the actuator, then step
        the solver. Every effort is compared against a NumPy reference built from
        the dense response ``A = inv(H)``. Without a clamp the law is linear, so
        the reference solves ``(I + dt*diag(dt*kp + kd)*A) tau = f0`` directly and
        covers the coupled chain; with a clamp it bisects the same scalar residual
        the kernel solves. Implicit mode evaluates the law and the clamp at the
        predicted end-of-step state, explicit mode at the current state.

        On a CUDA device with memory pools the refresh + step pair runs from a
        captured graph rather than eagerly, so every configuration doubles as a
        check that the pipeline is capturable. Correctness is still judged only
        by the reference comparison, which now covers the replayed efforts.

        Args:
            device: Device to build the model and actuator on.
            control_kind: ``"pd"`` or ``"pid"``.
            clamp: ``None``, ``"max_effort"``, ``"dc_motor"`` or ``"position"``.
                Only the single-DOF model supports a clamp.
            implicit: Solve the control law against the predicted end-of-step state.
            dofs: 1 for the single revolute pendulum, 2 for the coupled two-link chain.
            kp: Proportional gain [N·m/rad], scalar or per-DOF.
            kd: Derivative gain [N·m·s/rad], scalar or per-DOF.
            ki: Integral gain [N·m/(rad·s)], PID only, scalar or per-DOF.
            integral_max: Anti-windup bound on the PID integral [rad·s].
            q0: Initial joint position [rad], scalar or per-DOF.
            qd0: Initial joint velocity [rad/s], scalar or per-DOF.
            target: Position target [rad], scalar or per-DOF.
            dt: Step size [s].
            steps: Number of pipeline steps to run.
            retune: Rewrite the gains (and a max-effort limit) mid-run and
                verify the next solve picks them up.
            expect: ``"converge"`` to require the final pose near ``target``,
                ``"diverge"`` to require it to blow up (explicit stiff gains).
            check_forces: Compare each step's effort against the reference.
            expect_integral_saturated: Require the PID integral to end at
                ``integral_max``, proving anti-windup actually bound.
            worlds: Replicate the model into this many identical worlds. The
                reference is computed once and compared against every world.
            actuated: Per-world DOF indices the actuator drives; ``None`` drives
                all of them. Undriven DOFs must end up with exactly zero effort.
            bias_force: Turn on gravity in the hinge plane and pass gravity plus
                Coriolis from :func:`newton.eval_inverse_dynamics_passive` as
                the bias force each step. Implicit mode without a clamp only.
        """
        if bias_force and (not implicit or clamp is not None):
            raise ValueError("the bias-force reference covers implicit mode without a clamp")
        if dofs == 1:
            model = _build_pendulum(device, worlds=worlds, gravity=bias_force)
        else:
            model = _build_two_link(device, worlds=worlds, gravity=bias_force)
        n = dofs
        total = n * worlds
        self.assertEqual(model.joint_dof_count, total)

        # Which DOFs the actuator drives, per world and across the whole model.
        act = np.arange(n) if actuated is None else np.asarray(sorted(actuated), dtype=int)
        driven = len(act)
        act_all = np.concatenate([act + w * n for w in range(worlds)]).astype(np.uint32)
        if clamp is not None and driven != 1:
            raise ValueError("the clamped reference bisects a scalar residual, so it needs a single driven DOF")

        clamping, limit = _pipeline_clamping(clamp, device, driven * worlds)

        def _vec(value: float | Sequence[float]) -> np.ndarray:
            return np.full(n, value, dtype=np.float32) if np.isscalar(value) else np.asarray(value, dtype=np.float32)

        def _tiled(values: np.ndarray) -> np.ndarray:
            return np.tile(np.asarray(values), worlds)

        kp, kd, ki = _vec(kp), _vec(kd), _vec(ki)
        integral_max, q0, qd0, target = _vec(integral_max), _vec(q0), _vec(qd0), _vec(target)

        def _arr(values: np.ndarray) -> wp.array[float]:
            """Per-actuator array: select the driven DOFs, then repeat per world."""
            return wp.array(_tiled(np.asarray(values)[act]), dtype=float, device=device)

        if control_kind == "pd":
            control_law = ActuatorControlPD(kp=_arr(kp), kd=_arr(kd))
        elif control_kind == "pid":
            control_law = ActuatorControlPID(kp=_arr(kp), ki=_arr(ki), kd=_arr(kd), integral_max=_arr(integral_max))
        else:
            raise ValueError(f"unknown control kind: {control_kind}")

        response = JointSpaceResponse(model)
        actuator = Actuator(
            indices=wp.array(act_all, dtype=wp.uint32, device=device),
            control=control_law,
            clamping=clamping,
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )
        if implicit:
            actuator.set_effort_mode_implicit(response=response)
        self.assertTrue(actuator.is_graphable())

        def reference(
            q: np.ndarray,
            qd: np.ndarray,
            integral: np.ndarray,
            kp_now: np.ndarray,
            kd_now: np.ndarray,
            bias: np.ndarray,
        ) -> np.ndarray:
            """The effort the actuator should produce from state (q, qd) and bias force.

            Returns one value per model DOF; undriven DOFs are zero, since the
            actuator never writes them.
            """
            feedforward = np.asarray(ki * integral if control_kind == "pid" else np.zeros(n), dtype=np.float64)
            out = np.zeros(n, dtype=np.float64)

            if not implicit:
                law = (kp_now * (target - q) - kd_now * qd + feedforward)[act]
                out[act] = law if clamp is None else np.clip(law, *limit(float(q[act[0]]), float(qd[act[0]])))
                return out

            # Only the driven DOFs are solved, coupled through their submatrix of
            # inv(H). Inverting first leaves the undriven DOFs free to move.
            full_response = _response_at(model, _tiled(q), _tiled(qd))
            response_matrix = full_response[np.ix_(act, act)]
            if clamp is None:
                gain = dt * kp_now[act] + kd_now[act]
                jacobian = np.eye(driven) + dt * np.diag(gain) @ response_matrix
                rhs = kp_now[act] * (target[act] - q[act] - dt * qd[act]) - kd_now[act] * qd[act] + feedforward[act]
                # The bias force moves the predicted velocity by -dt (A b) on every driven row.
                rhs += dt * gain * (full_response[act, :] @ bias)
                out[act] = np.linalg.solve(jacobian, rhs)
                return out

            alpha = float(response_matrix[0, 0])
            j = act[0]

            def residual(tau: float) -> float:
                qd_pred = qd[j] + alpha * dt * tau
                q_pred = q[j] + dt * qd_pred
                lo, hi = limit(q_pred, qd_pred)
                law = kp_now[j] * (target[j] - q_pred) - kd_now[j] * qd_pred + feedforward[j]
                return float(np.clip(law, lo, hi)) - tau

            out[j] = _solve_clamped_effort(residual)
            return out

        state_in, state_out = model.state(), model.state()
        state_in.joint_q.assign(_tiled(q0))
        state_in.joint_qd.assign(_tiled(qd0))
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        control = model.control()
        control.joint_target_q.assign(_tiled(target))
        solver = newton.solvers.SolverFeatherstone(model)
        act_a, act_b = actuator.state(), actuator.state()
        gravity_force = wp.zeros(total, dtype=float, device=device)
        coriolis_force = wp.zeros(total, dtype=float, device=device)
        bias = wp.zeros(total, dtype=float, device=device)

        integral = np.zeros(n, dtype=np.float64)
        kp_now, kd_now = kp, kd
        stateful = actuator.is_stateful()
        use_graph = device.is_cuda and wp.is_mempool_enabled(device)
        graphs = {}

        def step_actuator():
            """Zero the efforts, refresh the response, build the bias force, and step the actuator."""
            control.joint_f.zero_()
            response.refresh(state_in)
            if bias_force:
                newton.eval_inverse_dynamics_passive(
                    model, state_in, gravity_force=gravity_force, coriolis_force=coriolis_force
                )
                wp.launch(
                    _bias_force_kernel,
                    dim=total,
                    inputs=[gravity_force, coriolis_force],
                    outputs=[bias],
                    device=device,
                )
            actuator.step(state_in, control, act_a, act_b, dt=dt, bias_force=bias if bias_force else None)

        if use_graph:
            # Module loading and lazy allocation have to happen before a capture.
            step_actuator()
            if stateful:
                act_a.control_state.integral.zero_()
                act_b.control_state.integral.zero_()

        def actuate():
            """Step the actuator, from a captured graph when possible.

            The state and actuator buffers alternate with period two, so keying
            the graphs on them builds at most two and replays them thereafter.
            Parameter writes still land because a graph reads the live arrays.
            """
            if not use_graph:
                step_actuator()
                return
            key = (id(state_in), id(act_a))
            if key not in graphs:
                with wp.ScopedCapture(device) as capture:
                    step_actuator()
                graphs[key] = capture.graph
            wp.capture_launch(graphs[key])

        def check_effort(
            step_label: str,
            kp_now: np.ndarray,
            kd_now: np.ndarray,
            integral: np.ndarray,
        ) -> None:
            """Step once from the live state and compare the effort to the reference."""
            q = state_in.joint_q.numpy().astype(np.float64)[:n]
            qd = state_in.joint_qd.numpy().astype(np.float64)[:n]
            if control_kind == "pid":
                integral[:] = np.clip(integral + (target - q) * dt, -integral_max, integral_max)

            actuate()
            effort = control.joint_f.numpy().astype(np.float64)

            if check_forces:
                expected = reference(q, qd, integral, kp_now, kd_now, bias.numpy().astype(np.float64)[:n])
                self.assertTrue(np.all(np.isfinite(effort)), msg=f"{step_label}: effort must stay finite")
                np.testing.assert_allclose(
                    effort[:n],
                    expected,
                    rtol=2.0e-3,
                    atol=1.0e-4,
                    err_msg=f"{step_label}: q={q} qd={qd} integral={integral}",
                )
                _assert_worlds_match(self, model, control.joint_f)
                if control_kind == "pid":
                    # act_b holds the integral this step just advanced to.
                    np.testing.assert_allclose(
                        act_b.control_state.integral.numpy(),
                        _tiled(integral[act]),
                        rtol=1.0e-4,
                        atol=1.0e-9,
                        err_msg=f"{step_label}: advanced integral",
                    )
            return effort

        for step_i in range(steps):
            effort = check_effort(f"step {step_i}", kp_now, kd_now, integral)
            act_a, act_b = act_b, act_a
            solver.step(state_in, state_out, control, None, dt=dt)
            state_in, state_out = state_out, state_in
            if bias_force:
                # With gravity and Coriolis in the prediction, the predicted end-of-step
                # state is the one the solver reached, so the PD law there gives the effort.
                q_end = state_in.joint_q.numpy().astype(np.float64)[:n]
                qd_end = state_in.joint_qd.numpy().astype(np.float64)[:n]
                law = kp_now * (target - q_end) - kd_now * qd_end
                np.testing.assert_allclose(
                    effort[:n][act], law[act], rtol=2.0e-3, atol=1.0e-3, err_msg=f"step {step_i}: law at end state"
                )

        if retune:
            kp_now, kd_now = (4.0 * kp).astype(np.float32), (4.0 * kd).astype(np.float32)
            actuator.control.kp.assign(_tiled(kp_now[act]))
            actuator.control.kd.assign(_tiled(kd_now[act]))
            np.testing.assert_allclose(actuator.control.kp.numpy(), _tiled(kp_now[act]), rtol=1e-6)
            retuned = check_effort("retune", kp_now, kd_now, integral)

            if clamp == "max_effort":
                # Tightening the limit below the solved effort must bind on the next solve.
                tight = 0.25 * np.abs(retuned[act_all.astype(np.int64)])
                actuator.clamping[0].max_effort.assign(tight.astype(np.float32))
                actuate()
                np.testing.assert_allclose(
                    np.abs(control.joint_f.numpy()[act_all.astype(np.int64)]), tight, rtol=1.0e-4, atol=1.0e-5
                )

        if expect_integral_saturated:
            # Per-step checks already tie the device integral to this one.
            np.testing.assert_allclose(integral, integral_max, rtol=1.0e-4)

        q_final = state_in.joint_q.numpy()
        if expect == "converge":
            self.assertTrue(np.all(np.isfinite(q_final)))
            np.testing.assert_allclose(q_final, _tiled(target), atol=0.05)
        elif expect == "diverge":
            self.assertFalse(
                np.all(np.isfinite(q_final)) and np.all(np.abs(q_final) < 10.0 * np.abs(_tiled(target))),
                msg=f"explicit mode should not stay bounded at these gains, got q={q_final}",
            )
        elif expect is not None:
            raise ValueError(f"unknown expectation: {expect}")

    def test_pipeline_pd_implicit(self):
        """Verify the implicit PD solve against the Stable-PD reference."""
        self.run_test_actuator_pipeline(control_kind="pd")

    def test_pipeline_pd_explicit(self):
        """Verify plain PD in explicit mode through the same pipeline."""
        self.run_test_actuator_pipeline(control_kind="pd", implicit=False)

    def test_pipeline_pd_max_effort_implicit(self):
        """Verify a max-effort clamp bounds the implicit effort exactly."""
        self.run_test_actuator_pipeline(control_kind="pd", clamp="max_effort")

    def test_pipeline_pd_stacked_clamps_implicit(self):
        """Stacking an open clamp with a max-effort clamp gives the same bound in either order."""
        for order in ("max_effort_then_open", "open_then_max_effort"):
            with self.subTest(order=order):
                self.run_test_actuator_pipeline(control_kind="pd", clamp=order)

    def test_pipeline_pd_dc_motor_implicit(self):
        """Verify the DC-motor envelope binds at the predicted end-of-step velocity."""
        self.run_test_actuator_pipeline(
            control_kind="pd", clamp="dc_motor", kp=5.0e4, kd=0.0, q0=0.0, qd0=1.0, worlds=2
        )

    def test_pipeline_pd_dc_motor_explicit(self):
        """Verify the DC-motor envelope binds at the current velocity in explicit mode."""
        self.run_test_actuator_pipeline(
            control_kind="pd", clamp="dc_motor", implicit=False, kp=5.0e4, kd=0.0, q0=0.0, qd0=1.0
        )

    def test_pipeline_pd_position_implicit(self):
        """Verify the position-based limit is read at the predicted end-of-step position."""
        self.run_test_actuator_pipeline(control_kind="pd", clamp="position", kp=5.0e4, kd=0.0, q0=0.2, target=2.0)

    def test_pipeline_pd_high_gain_implicit(self):
        """Verify an extreme stiffness stays finite and matches the reference."""
        self.run_test_actuator_pipeline(control_kind="pd", kp=1.0e8, kd=0.0, q0=0.0, target=0.5)

    def test_pipeline_pid_antiwindup_implicit(self):
        """Verify a saturating integral bound feeds the implicit solve each step.

        The error is 0.8 rad and dt is 0.01 s, so the integral grows by 0.008
        per step and anti-windup binds on step 3 of 5.
        """
        self.run_test_actuator_pipeline(
            control_kind="pid",
            kp=400.0,
            ki=50.0,
            kd=6.0,
            integral_max=0.02,
            steps=5,
            expect_integral_saturated=True,
            worlds=2,
        )

    def test_pipeline_pd_coupled_implicit(self):
        """Verify the implicit solve couples both DOFs of a two-link chain through inv(H)."""
        self.run_test_actuator_pipeline(
            control_kind="pd",
            dofs=2,
            kp=[4000.0, 3000.0],
            kd=[40.0, 30.0],
            q0=[0.3, -0.8],
            target=[0.6, 0.4],
            worlds=2,
        )

    def test_splitting_dofs_across_two_actuators(self):
        """One actuator over both DOFs versus one actuator per DOF.

        Explicit efforts match: the control law is evaluated per DOF, so it does
        not matter which actuator evaluates it. Implicit efforts do not: an
        actuator solves all of its own DOFs as one coupled system through the
        submatrix of inv(H), so splitting them leaves each actuator solving its
        DOF alone, without the cross-coupling term.
        """
        device = wp.get_device()
        h = 0.01
        kp = np.array([4000.0, 3000.0], dtype=np.float32)
        kd = np.array([40.0, 30.0], dtype=np.float32)
        q0 = np.array([0.3, -0.8], dtype=np.float32)
        target = np.array([0.6, 0.4], dtype=np.float32)

        def efforts(dof_groups: Sequence[Sequence[int]], implicit: bool) -> np.ndarray:
            model = _build_two_link(device)
            state = model.state()
            state.joint_q.assign(q0)
            control = model.control()
            control.joint_target_q.assign(target)
            actuators, responses = [], []
            for group in dof_groups:
                dofs = np.asarray(group)
                actuator = Actuator(
                    indices=wp.array(dofs.astype(np.uint32), dtype=wp.uint32, device=device),
                    control=ActuatorControlPD(
                        kp=wp.array(kp[dofs], dtype=float, device=device),
                        kd=wp.array(kd[dofs], dtype=float, device=device),
                    ),
                    control_target_pos_attr="joint_target_q",
                    control_target_vel_attr="joint_target_qd",
                )
                response = JointSpaceResponse(model)
                if implicit:
                    actuator.set_effort_mode_implicit(response=response)
                actuators.append(actuator)
                responses.append(response)
            control.joint_f.zero_()
            for response in responses:
                response.refresh(state)
            for actuator in actuators:
                actuator.step(state, control, dt=h)
            return control.joint_f.numpy().copy()

        together, apart = efforts([[0, 1]], False), efforts([[0], [1]], False)
        np.testing.assert_allclose(together, apart, rtol=1e-5, atol=1e-6)

        together, apart = efforts([[0, 1]], True), efforts([[0], [1]], True)
        self.assertFalse(
            np.allclose(together, apart, rtol=1e-3), "the coupled solve must differ from two scalar solves"
        )

    def test_pipeline_pd_bias_force_implicit(self):
        """Verify the implicit solve includes gravity and Coriolis passed as the bias force.

        The partially actuated case puts bias on a DOF the actuator does not
        drive, which still moves the driven one through the coupled response.
        """
        chain = {"dofs": 2, "kp": [4000.0, 3000.0], "kd": [40.0, 30.0]}
        cases = {"pendulum": {}, "chain": chain, "chain_tip_only_two_worlds": {**chain, "actuated": [1], "worlds": 2}}
        for name, config in cases.items():
            with self.subTest(case=name):
                self.run_test_actuator_pipeline(
                    control_kind="pd", q0=0.3, qd0=1.5, target=0.6, steps=3, bias_force=True, **config
                )

        device = wp.get_device()
        model = _build_pendulum(device)
        actuator, response = _make_implicit_actuator(
            model, device, wp.array([500.0], dtype=float, device=device), wp.array([5.0], dtype=float, device=device)
        )
        state, control = model.state(), model.control()
        response.refresh(state)
        for bad in (wp.zeros(2, dtype=float, device=device), wp.zeros(1, dtype=wp.float64, device=device)):
            with self.assertRaises(ValueError):
                actuator.step(state, control, dt=0.01, bias_force=bad)

    def test_pipeline_pd_bias_force_free_base_implicit(self):
        """Verify a free joint's world-frame bias force is rotated into its parent frame.

        The base hangs from a rotated parent frame and falls freely, so gravity
        does not move the driven hinge relative to it. Its bias force must then
        leave the effort unchanged.
        """
        device = wp.get_device()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        inertia = wp.mat33(0.2, 0.01, 0.0, 0.01, 0.3, 0.02, 0.0, 0.02, 0.25)
        base = builder.add_link(com=wp.vec3(0.1, -0.05, 0.08), inertia=inertia, mass=2.0)
        parent_rot = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.3, 0.2)), 0.9)
        root = builder.add_joint_free(
            parent=-1, child=base, parent_xform=wp.transform(wp.vec3(0.3, -0.2, 0.5), parent_rot)
        )
        link = builder.add_link(com=wp.vec3(0.4, 0.0, 0.05), inertia=_POINT_MASS_INERTIA, mass=1.0)
        hinge = builder.add_joint_revolute(
            parent=base,
            child=link,
            axis=newton.Axis.Y,
            parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_articulation([root, hinge])
        builder.joint_q[7] = 0.6
        model = builder.finalize(device=device)
        n = model.joint_dof_count

        response = JointSpaceResponse(model)
        actuator = Actuator(
            indices=wp.array([6], dtype=wp.uint32, device=device),
            pos_indices=wp.array([7], dtype=wp.uint32, device=device),
            control=ActuatorControlPD(
                kp=wp.array([500.0], dtype=float, device=device), kd=wp.array([5.0], dtype=float, device=device)
            ),
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )
        actuator.set_effort_mode_implicit(response=response)

        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        response.refresh(state)
        gravity_force = wp.zeros(n, dtype=float, device=device)
        newton.eval_inverse_dynamics_passive(model, state, gravity_force=gravity_force)

        efforts = []
        for bias in (None, gravity_force):
            control = model.control()
            actuator.step(state, control, dt=0.01, bias_force=bias)
            efforts.append(control.joint_f.numpy()[6])
        self.assertGreater(abs(efforts[0]), 1.0)
        np.testing.assert_allclose(efforts[1], efforts[0], rtol=1e-4)

    def test_pipeline_pd_partially_actuated_implicit(self):
        """Drive only the tip joint of the two-link chain."""
        self.run_test_actuator_pipeline(
            control_kind="pd",
            dofs=2,
            actuated=[1],
            kp=[4000.0, 3000.0],
            kd=[40.0, 30.0],
            q0=[0.3, -0.8],
            target=[0.6, 0.4],
        )

    def test_pipeline_pid_coupled_implicit(self):
        """Verify a stateful drive on the coupled chain over several steps."""
        self.run_test_actuator_pipeline(
            control_kind="pid",
            dofs=2,
            kp=[400.0, 300.0],
            ki=[50.0, 30.0],
            kd=[8.0, 6.0],
            q0=[0.3, -0.8],
            qd0=[0.1, -0.2],
            target=[0.6, 0.4],
            steps=3,
        )

    def test_pipeline_pd_implicit_retune(self):
        """Verify gain and clamp writes reach the installed implicit solve."""
        self.run_test_actuator_pipeline(control_kind="pd", clamp="max_effort", retune=True, worlds=2)

    def test_pipeline_pd_stiff_implicit_converges(self):
        """Verify stiff gains converge to the target over a long implicit run."""
        self.run_test_actuator_pipeline(
            control_kind="pd", kp=5.0e4, kd=300.0, q0=0.0, steps=300, expect="converge", check_forces=False
        )

    def test_pipeline_pd_stiff_explicit_diverges(self):
        """Verify explicit mode blows up where implicit mode stays bounded."""
        self.run_test_actuator_pipeline(
            control_kind="pd",
            kp=5.0e4,
            kd=300.0,
            q0=0.0,
            steps=300,
            implicit=False,
            expect="diverge",
            check_forces=False,
        )

    def test_full_pipeline(self):
        """Two-joint template x 3 envs, per-DOF delays (2 / 3), PD + DC motor.

        At each of 5 steps we verify:
            raw   = kp*(delayed_target - q) + kd*(0 - qd)
            τ_max = clamp(sat*(1 - qd/v_lim),  0,  max_f)
            τ_min = clamp(sat*(-1 - qd/v_lim), -max_f, 0)
            force = clamp(raw, τ_min, τ_max)
        """
        kp, kd = 50.0, 5.0
        sat, v_lim = 80.0, 20.0
        delay_a, delay_b = 2, 3
        num_envs = 3
        dt = 0.01

        template = newton.ModelBuilder()
        link_a = template.add_link()
        joint_a = template.add_joint_revolute(parent=-1, child=link_a, axis=newton.Axis.Z)
        link_b = template.add_link()
        joint_b = template.add_joint_revolute(parent=link_a, child=link_b, axis=newton.Axis.Z)
        template.add_articulation([joint_a, joint_b])
        dof_a = template.joint_qd_start[joint_a]
        dof_b = template.joint_qd_start[joint_b]
        dc_args = {"saturation_effort": sat, "velocity_limit": v_lim, "max_motor_effort": 1e6}
        template.add_actuator(
            ActuatorControlPD,
            index=dof_a,
            kp=kp,
            kd=kd,
            command_interface=(CommandInterfaceDelay, {"delay_steps": delay_a}),
            clamping=[(ClampingEffortSpeed, dc_args)],
        )
        template.add_actuator(
            ActuatorControlPD,
            index=dof_b,
            kp=kp,
            kd=kd,
            command_interface=(CommandInterfaceDelay, {"delay_steps": delay_b}),
            clamping=[(ClampingEffortSpeed, dc_args)],
        )

        builder = newton.ModelBuilder()
        builder.replicate(template, num_envs)
        model = builder.finalize()

        self.assertEqual(len(model.actuators), 1, "all DOFs share drive+clamping type")
        actuator = model.actuators[0]
        n = actuator.num_actuators
        self.assertEqual(n, 2 * num_envs)

        delays_np = _delay_of(actuator).delay_steps.numpy()
        expected_delays = [delay_a, delay_b] * num_envs
        np.testing.assert_array_equal(delays_np, expected_delays)

        state = model.state()
        state_0 = actuator.state()
        state_1 = actuator.state()

        qd_val = 2.0
        dofs = actuator.indices.numpy().tolist()
        _write_dof_values(model, state.joint_qd, dofs, [qd_val] * n)

        target_schedule = [10.0, 20.0, 30.0, 40.0, 50.0]
        written_targets: list[float] = []

        def _dc_clamp(raw: float, vel: float) -> float:
            tau_max = min(sat * (1.0 - vel / v_lim), 1e6)
            tau_min = max(sat * (-1.0 - vel / v_lim), -1e6)
            return max(min(raw, tau_max), tau_min)

        def _delayed_target(step_i: int, dof_delay: int) -> float:
            pushes = step_i
            if pushes == 0:
                return target_schedule[step_i]
            lag = min(dof_delay - 1, pushes - 1)
            return written_targets[step_i - 1 - lag]

        control = model.control()
        for step_i in range(5):
            tgt = target_schedule[step_i]
            _write_dof_values(model, control.joint_target_q, dofs, [tgt] * n)
            written_targets.append(tgt)

            control.joint_f.zero_()
            actuator.step(state, control, state_0, state_1, dt)
            state_0, state_1 = state_1, state_0

            forces = control.joint_f.numpy()
            for local_i in range(n):
                d = dofs[local_i]
                dof_delay = expected_delays[local_i]
                delayed_tgt = _delayed_target(step_i, dof_delay)
                raw = kp * (delayed_tgt - 0.0) + kd * (0.0 - qd_val)
                expected = _dc_clamp(raw, qd_val)
                self.assertAlmostEqual(
                    forces[d],
                    expected,
                    places=3,
                    msg=f"step={step_i} dof={local_i} delay={dof_delay} "
                    f"delayed_tgt={delayed_tgt} raw={raw} expected={expected}",
                )

        ds = _delay_state_of(state_0)
        np.testing.assert_array_equal(
            ds.num_pushes.numpy(),
            [min(5, _delay_of(actuator).buf_depth)] * n,
            err_msg="num_pushes should be clamped to buf_depth",
        )

    def test_effort_mode_switch_roundtrip(self):
        """Effort modes are interchangeable at runtime: implicit -> explicit -> implicit."""
        device = wp.get_device()
        h = 0.01
        kp_val, kd_val = 500.0, 5.0
        q0, target = 0.2, 1.0

        model = _build_pendulum(device)
        state = model.state()
        state.joint_q.assign(np.array([q0], dtype=np.float32))
        control = model.control()
        control.joint_target_q.assign(np.array([target], dtype=np.float32))

        actuator, response = _make_implicit_actuator(
            model,
            device,
            kp=wp.array([kp_val], dtype=float, device=device),
            kd=wp.array([kd_val], dtype=float, device=device),
        )
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)
        implicit_tau = float(control.joint_f.numpy()[0])

        actuator.set_effort_mode_explicit()
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)
        explicit_tau = float(control.joint_f.numpy()[0])
        self.assertAlmostEqual(explicit_tau, kp_val * (target - q0), delta=1e-3)
        self.assertLess(implicit_tau, explicit_tau)

        actuator.set_effort_mode_implicit(response=response)
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)
        self.assertAlmostEqual(float(control.joint_f.numpy()[0]), implicit_tau, delta=abs(implicit_tau) * 1e-5)

    def test_gradients_with_control_and_state_per_step(self):
        """Differentiate five steps with one Control and actuator state per step.

        Targets are ``t_k`` = 10, 20, 30, 40, 50 at ``q = 0`` with ``kp = 2``,
        and the loss is the sum of all five efforts, so a buffer shared across
        steps would mix their gradients.

        * Delay of 3 steps: the five steps wrap its 3-row buffer. The steps read
          ``t_0, t_0, t_0, t_0, t_1``.
        * PID with ``ki = 3``, ``dt = 0.1``: ``effort_k = 2 t_k + 0.3 sum_{j<=k} t_j``,
          so ``d loss / d t_j = 2 + 0.3 (5 - j)`` and ``d loss / d q = -10 - 0.3 * 15``.
        * Max effort 50: the last three steps saturate and pass no gradient.
        * Sensor reading the actuated joint itself: the drive sees ``2 q``,
          so ``d loss / d q = -2 kp * 5``.
        """
        cases = (
            (
                (ActuatorControlPD, {"command_interface": (CommandInterfaceDelay, {"delay_steps": 3})}),
                [20, 20, 20, 20, 40],
                [8, 2, 0, 0, 0],
                -10,
            ),
            ((ActuatorControlPID, {"ki": 3.0}), [23, 49, 78, 110, 145], [3.5, 3.2, 2.9, 2.6, 2.3], -14.5),
            (
                (ActuatorControlPD, {"clamping": [(ClampingMaxEffort, {"max_effort": 50.0})]}),
                [20, 40, 50, 50, 50],
                [2, 2, 0, 0, 0],
                -4,
            ),
            (
                (ActuatorControlPD, {"sensor": (ActuatorSensorEncoder, {"output_joint": 0})}),
                [20, 40, 60, 80, 100],
                [2, 2, 2, 2, 2],
                -20,
            ),
        )
        for device in get_test_devices():
            for (control_class, kwargs), efforts, target_grads, q_grad in cases:
                with self.subTest(device=device, case=efforts), wp.ScopedDevice(device):
                    builder = newton.ModelBuilder()
                    joint = builder.add_joint_revolute(-1, builder.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA))
                    builder.add_articulation([joint])
                    builder.add_actuator(control_class, index=0, kp=2.0, **kwargs)
                    model = builder.finalize(device=device, requires_grad=True)
                    actuator, state = model.actuators[0], model.state()
                    controls = tuple(model.control() for _ in range(5))
                    act_states = tuple(actuator.state() for _ in range(6))
                    targets = tuple(wp.full(1, 10.0 * (k + 1), dtype=float, requires_grad=True) for k in range(5))
                    with wp.Tape() as tape:
                        for k, control in enumerate(controls):
                            wp.copy(control.joint_target_q, targets[k])
                            actuator.step(state, control, act_states[k], act_states[k + 1], dt=0.1)
                    tape.backward(grads={c.joint_f: wp.ones_like(c.joint_f) for c in controls})
                    np.testing.assert_allclose([c.joint_f.numpy()[0] for c in controls], efforts, rtol=1e-5)
                    np.testing.assert_allclose([t.grad.numpy()[0] for t in targets], target_grads, rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(state.joint_q.grad.numpy(), [q_grad], rtol=1e-5)


# ---------------------------------------------------------------------------
# 5. Implicit effort mode — validation and coupled-solve internals
# ---------------------------------------------------------------------------


class TestActuatorImplicit(unittest.TestCase):
    """Implicit effort mode: construction validation and coupled-solve internals.

    Behaviour that also has an explicit-mode analogue is verified through the
    configurable runner in :class:`TestActuatorStep`; what lives here is specific
    to the implicit solve.
    """

    def test_block_solve_matches_per_thread_solve(self):
        """The CUDA block solve gives the per-thread solve's efforts on a clamped 8-DOF chain."""
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("the block solve runs on CUDA only")
        h = 0.004
        model = _build_chain(device)
        n = model.joint_dof_count
        rng = np.random.default_rng(0)
        state = model.state()
        state.joint_q.assign(rng.uniform(-0.4, 0.4, n).astype(np.float32))
        state.joint_qd.assign(rng.uniform(-2.0, 2.0, n).astype(np.float32))
        control = model.control()
        control.joint_target_q.assign(rng.uniform(-0.5, 0.5, n).astype(np.float32))

        def run() -> tuple[np.ndarray, bool]:
            response = JointSpaceResponse(model)
            actuator = Actuator(
                indices=wp.array(_arm_dofs(model), dtype=wp.uint32, device=device),
                control=ActuatorControlPD(
                    kp=wp.full(n, 500.0, dtype=float, device=device),
                    kd=wp.full(n, 10.0, dtype=float, device=device),
                ),
                clamping=[
                    ClampingEffortSpeed(
                        saturation_effort=wp.full(n, 40.0, dtype=float, device=device),
                        velocity_limit=wp.full(n, 3.0, dtype=float, device=device),
                        max_motor_effort=wp.full(n, 30.0, dtype=float, device=device),
                    )
                ],
                control_target_pos_attr="joint_target_q",
                control_target_vel_attr="joint_target_qd",
            )
            actuator.set_effort_mode_implicit(response)
            control.joint_f.zero_()
            _refresh_and_step(actuator, response, state, control, h)
            return control.joint_f.numpy().copy(), actuator._effort_mode._block_kernel is not None

        block, used_block = run()
        with patch.object(effort_mode_implicit, "_BLOCK_SOLVE_MAX_ROWS", 0):
            per_thread, used_block_after_patch = run()
        self.assertTrue(used_block)
        self.assertFalse(used_block_after_patch)
        self.assertGreater(np.max(np.abs(per_thread)), 1.0)
        np.testing.assert_allclose(block, per_thread, rtol=1e-3, atol=1e-3)

    def test_unsupported_drive_raises(self):
        """A drive without evaluate_force is rejected at construction."""
        device = wp.get_device()

        class _NoForceControlBase(ActuatorControlBase):
            def is_stateful(self):
                return False

            def is_graphable(self):
                return True

        model = _build_pendulum(device)
        indices = wp.array(np.arange(model.joint_dof_count, dtype=np.uint32), device=device)
        actuator = Actuator(
            indices=indices,
            control=_NoForceControlBase(),
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )
        with self.assertRaises(NotImplementedError):
            actuator.set_effort_mode_implicit(response=JointSpaceResponse(model))

    def test_validation_errors(self):
        """A non-JointSpaceResponse inverse mass and a missing dt raise clearly."""
        device = wp.get_device()
        model = _build_pendulum(device)
        indices = wp.array(np.arange(model.joint_dof_count, dtype=np.uint32), device=device)
        kp = wp.array([100.0], dtype=float, device=device)
        kd = wp.array([1.0], dtype=float, device=device)

        actuator = Actuator(
            indices=indices,
            control=ActuatorControlPD(kp=kp, kd=kd),
            control_target_pos_attr="joint_target_q",
            control_target_vel_attr="joint_target_qd",
        )
        with self.assertRaisesRegex(ValueError, "JointSpaceResponse"):
            actuator.set_effort_mode_implicit(response=None)

        actuator, _ = _make_implicit_actuator(model, device, kp=kp, kd=kd)
        with self.assertRaisesRegex(ValueError, "requires dt"):
            actuator.step(model.state(), model.control())

    def test_validation_rejects_bad_options(self):
        """dt, warm_start, fd_epsilon and ls_iterations are validated rather than silently misbehaving."""
        device = wp.get_device()
        model = _build_pendulum(device)
        kp = wp.array([100.0], dtype=float, device=device)
        kd = wp.array([1.0], dtype=float, device=device)

        with self.assertRaisesRegex(ValueError, "warm_start"):
            _make_implicit_actuator(
                model, device, kp=kp, kd=kd, options=newton.actuators.Actuator.ImplicitOptions(warm_start="Zero")
            )

        with self.assertRaisesRegex(ValueError, "fd_epsilon"):
            _make_implicit_actuator(
                model, device, kp=kp, kd=kd, options=newton.actuators.Actuator.ImplicitOptions(fd_epsilon=0.0)
            )

        with self.assertRaisesRegex(ValueError, "ls_iterations"):
            _make_implicit_actuator(
                model, device, kp=kp, kd=kd, options=newton.actuators.Actuator.ImplicitOptions(ls_iterations=-1)
            )

        actuator, _ = _make_implicit_actuator(model, device, kp=kp, kd=kd)
        with self.assertRaisesRegex(ValueError, "dt > 0"):
            actuator.step(model.state(), model.control(), dt=0.0)

    def test_prediction_matches_featherstone_step(self):
        """The state the solve predicts is the state the solver actually reaches.

        The whole scheme rests on ``qd(p) = qd + A p`` and ``q(p) = q + h qd(p)``.
        With no gravity and zero initial velocity that is exactly what
        semi-implicit Euler produces, so applying the solved effort through
        Featherstone must land on the predicted velocity and position.
        """
        device = wp.get_device()
        h = 0.01
        kp = np.array([300.0, 200.0], dtype=np.float32)
        kd = np.array([3.0, 2.0], dtype=np.float32)
        q0 = np.array([0.3, -0.8], dtype=np.float32)
        target = np.array([0.6, 0.4], dtype=np.float32)

        model = _build_two_link(device)
        n = model.joint_dof_count
        state_in, state_out = model.state(), model.state()
        state_in.joint_q.assign(q0)
        control = model.control()
        control.joint_target_q.assign(target)

        actuator, response = _make_implicit_actuator(
            model,
            device,
            kp=wp.array(kp, dtype=float, device=device),
            kd=wp.array(kd, dtype=float, device=device),
        )
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state_in, control, h)
        tau = control.joint_f.numpy().copy()

        # What the solve assumed the step would do.
        A = response.inverse_blocks.numpy()[0, :n, :n]
        qd_pred = A @ (h * tau)
        q_pred = q0 + h * qd_pred

        # What the solver actually does with that effort.
        solver = newton.solvers.SolverFeatherstone(model)
        solver.step(state_in, state_out, control, None, dt=h)

        np.testing.assert_allclose(state_out.joint_qd.numpy(), qd_pred, rtol=2e-3, atol=1e-5)
        np.testing.assert_allclose(state_out.joint_q.numpy(), q_pred, rtol=2e-3, atol=1e-6)

    def test_coupled_solve_clamp_in_residual(self):
        """The clamp is composed into the coupled residual, not applied afterwards.

        A tight max-effort clamp on DOF 0 of a two-link block must bind exactly
        at the limit, and — because the clamp lives inside the block Newton —
        DOF 1 must re-solve against the *clamped* DOF-0 impulse through the
        off-diagonal coupling. A post-hoc clamp would leave DOF 1 at its
        unclamped value, so the test asserts DOF 1 both moves away from that
        value and matches the analytic solution of the pinned system.
        """
        device = wp.get_device()
        h = 0.01
        kp = np.array([4000.0, 3000.0], dtype=np.float32)
        kd = np.array([40.0, 30.0], dtype=np.float32)
        q0 = np.array([0.3, -0.8], dtype=np.float32)
        target = np.array([0.6, 0.4], dtype=np.float32)

        model = _build_two_link(device)
        state = model.state()
        state.joint_q.assign(q0)
        control = model.control()
        control.joint_target_q.assign(target)

        A = _response_at(model, q0, np.zeros(2, dtype=np.float32))

        # Unclamped block solve, to size a binding limit on DOF 0.
        actuator, response = _make_implicit_actuator(
            model,
            device,
            kp=wp.array(kp, dtype=float, device=device),
            kd=wp.array(kd, dtype=float, device=device),
        )
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)
        unclamped = control.joint_f.numpy().copy()
        limit = 0.5 * abs(unclamped[0])

        clamped, _ = _make_implicit_actuator(
            model,
            device,
            kp=wp.array(kp, dtype=float, device=device),
            kd=wp.array(kd, dtype=float, device=device),
            max_effort=np.array([limit, 1.0e6], dtype=np.float32),
            response=response,
        )
        control.joint_f.zero_()
        _refresh_and_step(clamped, response, state, control, h)
        joint_f = control.joint_f.numpy()

        # DOF 0 binds exactly at the limit (same sign as the unclamped force).
        self.assertAlmostEqual(abs(joint_f[0]), limit, delta=limit * 1e-3)

        # Analytic DOF-1 solve with DOF 0 pinned at its clamped impulse p0 = h*tau0.
        # qd1(p) = A10*p0 + A11*p1, q1(p) = q0[1] + h*qd1; PD with qd0 = target_vel = 0:
        #   tau1 = [kp1*(t1 - q0[1]) - (h*kp1 + kd1)*A10*p0] / (1 + h*(h*kp1 + kd1)*A11)
        tau0_clamped = np.sign(unclamped[0]) * limit
        p0 = h * tau0_clamped
        g1 = h * kp[1] + kd[1]
        tau1_ref = (kp[1] * (target[1] - q0[1]) - g1 * A[1, 0] * p0) / (1.0 + h * g1 * A[1, 1])
        self.assertAlmostEqual(joint_f[1], tau1_ref, delta=abs(tau1_ref) * 1e-3)

        # And DOF 1 genuinely responded to DOF 0's saturation (a post-hoc clamp would not).
        self.assertGreater(abs(joint_f[1] - unclamped[1]), abs(unclamped[1]) * 1e-3)

    def test_joint_type_support_follows_the_coordinate_layout(self):
        """Joints with one coordinate per DOF are accepted; quaternion ones are not.

        The solve predicts ``q + dt*qd``, which needs a scalar coordinate per
        DOF. Revolute and D6 joints satisfy that, so both must be accepted. A
        ball joint has three DOFs but four coordinates (a quaternion), so it
        must be rejected with an error naming the joint type.
        """
        device = wp.get_device()

        def build(kind: str) -> newton.Model:
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            link = builder.add_link(mass=1.0)
            builder.add_shape_box(link, hx=0.2, hy=0.1, hz=0.1)
            if kind == "revolute":
                joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
            elif kind == "d6":
                joint = builder.add_joint_d6(
                    parent=-1,
                    child=link,
                    linear_axes=[],
                    angular_axes=[newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z)],
                )
            else:
                joint = builder.add_joint_ball(parent=-1, child=link)
            builder.add_articulation([joint])
            return builder.finalize(device=device)

        def install(model: newton.Model) -> None:
            n = model.joint_dof_count
            actuator = Actuator(
                indices=wp.array(np.arange(n, dtype=np.uint32), device=device),
                control=ActuatorControlPD(
                    kp=wp.array(np.full(n, 100.0, dtype=np.float32), dtype=float, device=device),
                    kd=wp.zeros(n, dtype=float, device=device),
                ),
                control_target_pos_attr="joint_target_q",
                control_target_vel_attr="joint_target_qd",
            )
            actuator.set_effort_mode_implicit(response=JointSpaceResponse(model))

        for kind in ("revolute", "d6"):
            install(build(kind))  # must not raise

        with self.assertRaisesRegex(ValueError, "BALL"):
            install(build("ball"))

    def test_newton_loop_needed_when_the_clamp_switches_branch(self):
        """The Newton loop must iterate when the solve crosses a clamp branch.

        Every built-in control law is affine in the impulse, and each branch of
        the DC-motor envelope is affine too, so a single Newton step is normally
        exact and the iteration count never matters. It starts to matter when
        the solution lies on a different branch of the envelope than the initial
        guess. Starting from zero impulse on a coupled two-link chain does that:
        one step lands far away, two steps converge, and the result agrees with
        a damped Picard iteration -- a genuinely different algorithm -- so both
        ``max_iters`` and the convergence tolerances stay covered.
        """
        device = wp.get_device()
        h = 0.01
        # Tuned so the solve crosses a clamp branch; the assertions below fail if it stops doing so.
        kp, sat, vel_lim, max_e = 5.0, 20.0, 1.0, 50.0
        q0 = np.zeros(2)
        qd0 = np.array([1.5, -1.0])
        target = np.array([1.0, 1.0])

        def run(max_iters: int) -> tuple[np.ndarray, np.ndarray]:
            model = _build_two_link(device)
            state = model.state()
            state.joint_q.assign(q0.astype(np.float32))
            state.joint_qd.assign(qd0.astype(np.float32))
            control = model.control()
            control.joint_target_q.assign(target.astype(np.float32))
            response = JointSpaceResponse(model)
            actuator = Actuator(
                indices=wp.array([0, 1], dtype=wp.uint32, device=device),
                control=ActuatorControlPD(
                    kp=wp.array([kp, kp], dtype=float, device=device),
                    kd=wp.zeros(2, dtype=float, device=device),
                ),
                clamping=[
                    ClampingEffortSpeed(
                        saturation_effort=wp.array([sat, sat], dtype=float, device=device),
                        velocity_limit=wp.array([vel_lim, vel_lim], dtype=float, device=device),
                        max_motor_effort=wp.array([max_e, max_e], dtype=float, device=device),
                    )
                ],
                control_target_pos_attr="joint_target_q",
                control_target_vel_attr="joint_target_qd",
            )
            actuator.set_effort_mode_implicit(
                response=response,
                options=newton.actuators.Actuator.ImplicitOptions(max_iters=max_iters, warm_start="zero"),
            )
            control.joint_f.zero_()
            _refresh_and_step(actuator, response, state, control, h)
            return control.joint_f.numpy().copy(), _response_at_state(model, state)

        converged, response_matrix = run(8)

        # Independent reference: damped fixed point on p = h*g(q(p), qd(p)).
        p = np.zeros(2)
        for _ in range(200000):
            qd_p = qd0 + response_matrix @ p
            q_p = q0 + h * qd_p
            bounds = np.array([_dc_bounds(sat, vel_lim, max_e, v) for v in qd_p])
            f = np.clip(kp * (target - q_p), bounds[:, 0], bounds[:, 1])
            p += 0.02 * (h * f - p)
        np.testing.assert_allclose(converged, p / h, rtol=2e-3, atol=1e-3)

        # One step lands on the wrong branch; two are enough and further ones change nothing.
        single, _ = run(1)
        self.assertGreater(np.max(np.abs(single - converged)), 0.5 * np.max(np.abs(converged)))
        np.testing.assert_allclose(run(2)[0], converged, rtol=1e-6, atol=1e-6)

    def test_dc_motor_solve_converges_where_full_newton_steps_oscillate(self):
        """The line search lets the solve converge where full Newton steps jump between the DC-motor limits."""
        device = wp.get_device()
        h = 0.01
        kp, kd, sat, vel_lim, max_e = 12.3365, 0.209173, 3.24316, 0.373749, 4.52314
        q0 = np.array([0.144578, -0.0894171])
        qd0 = np.array([-1.10118, 0.0430172])
        target = np.array([-0.747263, -0.989789])

        model = _build_two_link(device)
        state = model.state()
        state.joint_q.assign(q0.astype(np.float32))
        state.joint_qd.assign(qd0.astype(np.float32))
        control = model.control()
        control.joint_target_q.assign(target.astype(np.float32))
        response = JointSpaceResponse(model)
        response_matrix = _response_at_state(model, state).astype(np.float64)

        def solve(ls_iterations: int) -> tuple[np.ndarray, np.ndarray]:
            actuator = Actuator(
                indices=wp.array([0, 1], dtype=wp.uint32, device=device),
                control=ActuatorControlPD(
                    kp=wp.full(2, kp, dtype=float, device=device),
                    kd=wp.full(2, kd, dtype=float, device=device),
                ),
                clamping=[
                    ClampingEffortSpeed(
                        saturation_effort=wp.full(2, sat, dtype=float, device=device),
                        velocity_limit=wp.full(2, vel_lim, dtype=float, device=device),
                        max_motor_effort=wp.full(2, max_e, dtype=float, device=device),
                    )
                ],
                control_target_pos_attr="joint_target_q",
                control_target_vel_attr="joint_target_qd",
            )
            actuator.set_effort_mode_implicit(
                response=response, options=Actuator.ImplicitOptions(ls_iterations=ls_iterations)
            )
            control.joint_f.zero_()
            _refresh_and_step(actuator, response, state, control, h)

            effort = control.joint_f.numpy().astype(np.float64)
            qd_p = qd0 + response_matrix @ (h * effort)
            q_p = q0 + h * qd_p
            bounds = np.array([_dc_bounds(sat, vel_lim, max_e, v) for v in qd_p])
            expected = np.clip(kp * (target - q_p) - kd * qd_p, bounds[:, 0], bounds[:, 1])
            return effort, expected

        effort, expected = solve(ls_iterations=8)
        np.testing.assert_allclose(effort, expected, rtol=1e-3, atol=1e-3)

        # Same iteration budget without backtracking: full steps keep jumping between the limits.
        effort, expected = solve(ls_iterations=0)
        self.assertGreater(np.max(np.abs(effort - expected)), 1e-2)

    def test_small_efforts_still_take_a_newton_step(self):
        """Efforts below the residual tolerance are solved implicitly, not returned as the explicit warm start."""
        device = wp.get_device()
        h = 0.01
        model = _build_pendulum(device)
        state = model.state()
        alpha = float(_response_at_state(model, state)[0, 0])
        # kd makes the implicit effort half the explicit one; kp keeps the explicit impulse below residual_tol.
        kp, kd, target = 1.0, 1.0 / (alpha * h), 1.0e-4
        control = model.control()
        control.joint_target_q.assign([target])
        actuator, response = _make_implicit_actuator(
            model,
            device,
            kp=wp.array([kp], dtype=float, device=device),
            kd=wp.array([kd], dtype=float, device=device),
        )
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)

        expected = _expected_implicit_pd(model, state, kp, kd, target, h)
        self.assertLess(h * kp * target, Actuator.ImplicitOptions().residual_tol)
        np.testing.assert_allclose(control.joint_f.numpy()[0], expected, rtol=1e-3)

    def test_warm_start_zero_reaches_the_same_solution(self):
        """``warm_start="zero"`` converges to the same effort as the explicit start.

        The two warm starts only change the initial guess, so a converged solve
        must not depend on which was used. Nothing else exercises the ``"zero"``
        branch, and starting from zero also makes the Newton loop climb from a
        genuinely bad guess.
        """
        device = wp.get_device()
        h = 0.01
        kp_val, kd_val = 5.0e3, 12.0

        def run(warm_start: str) -> np.ndarray:
            model = _build_two_link(device)
            state = model.state()
            state.joint_q.assign(np.array([0.1, -0.2], dtype=np.float32))
            state.joint_qd.assign(np.array([0.5, 0.25], dtype=np.float32))
            control = model.control()
            control.joint_target_q.assign(np.array([0.8, 0.4], dtype=np.float32))
            actuator, response = _make_implicit_actuator(
                model,
                device,
                kp=wp.array([kp_val, kp_val], dtype=float, device=device),
                kd=wp.array([kd_val, kd_val], dtype=float, device=device),
                options=newton.actuators.Actuator.ImplicitOptions(warm_start=warm_start),
            )
            control.joint_f.zero_()
            _refresh_and_step(actuator, response, state, control, h)
            return control.joint_f.numpy().copy()

        np.testing.assert_allclose(run("zero"), run("explicit"), rtol=1e-5, atol=1e-6)

    def test_singular_jacobian_stays_finite(self):
        """A degenerate Jacobian must not leak Inf/NaN into the effort.

        ``derivative_floor`` bounds the pivot used by the elimination; the same
        floored value has to reach the back-substitution divide, otherwise a
        vanishing diagonal produces a non-finite impulse. With kp = kd = 0 the
        force law is identically zero, so the residual is flat and the solve
        leans on that floor. The correct effort is exactly zero, so asserting
        that (rather than only finiteness) also pins the sign of the floored
        pivot: a floor that drops the sign still returns a finite wrong answer.
        """
        device = wp.get_device()
        h = 0.01
        model = _build_pendulum(device)
        state = model.state()
        state.joint_q.assign(np.array([0.2], dtype=np.float32))
        control = model.control()
        control.joint_target_q.assign(np.array([1.0], dtype=np.float32))

        actuator, response = _make_implicit_actuator(
            model,
            device,
            kp=wp.zeros(model.joint_dof_count, dtype=float, device=device),
            kd=wp.zeros(model.joint_dof_count, dtype=float, device=device),
            options=newton.actuators.Actuator.ImplicitOptions(derivative_floor=1.0e-8),
        )
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)
        np.testing.assert_allclose(control.joint_f.numpy(), 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 6. Joint-space response — the per-articulation inv(H) the implicit solve reads
# ---------------------------------------------------------------------------


class TestJointSpaceResponse(unittest.TestCase):
    """JointSpaceResponse: the per-articulation inv(H) the implicit solve reads."""

    def test_singular_one_dof_mass_matrix_uses_float32_floor(self):
        """Bound the inverse of a singular one-DOF mass matrix by float32 epsilon."""
        model = _build_pendulum(wp.get_device())
        response = JointSpaceResponse(model)
        response._H.zero_()

        response._invert_blocks()

        expected = 1.0 / np.finfo(np.float32).eps
        self.assertAlmostEqual(float(response.inverse_blocks.numpy()[0, 0, 0]), expected)

    def test_tile_inverse_matches_dense_inverse(self):
        """The CUDA tile inverse matches a dense inverse, and a singular block falls back to the floored kernel."""
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("the tile inverse runs on CUDA only")
        model = _build_chain(device)
        n = model.joint_dof_count // model.world_count
        state = model.state()
        state.joint_q.assign(np.random.default_rng(1).uniform(-0.6, 0.6, model.joint_dof_count).astype(np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        response = JointSpaceResponse(model)
        self.assertIsNotNone(response._tile)

        response.refresh(state)

        H = newton.eval_mass_matrix(model, state).numpy()
        blocks = response.inverse_blocks.numpy()
        for art in range(model.articulation_count):
            expected = np.linalg.inv(H[art, :n, :n].astype(np.float64))
            np.testing.assert_allclose(blocks[art, :n, :n], expected, rtol=1e-3, atol=1e-3 * np.abs(expected).max())

        # A zero block makes the tile Cholesky fail; the repair redoes it with floored pivots.
        response._H.zero_()
        response._invert_blocks()
        expected = np.eye(n) / np.finfo(np.float32).eps
        np.testing.assert_allclose(response.inverse_blocks.numpy()[0, :n, :n], expected, rtol=1e-5)

    def test_inverse_blocks_match_dense_inverse(self):
        """refresh() fills the full per-articulation inverse mass block.

        inverse_blocks[a] must equal inv(H_a).
        """
        device = wp.get_device()
        model = _build_two_link(device, worlds=2)
        n = len(_arm_dofs(model)) // model.world_count
        q0 = np.array([0.3, -0.8], dtype=np.float32)
        state = model.state()
        _set_arm(model, state.joint_q, np.tile(q0, model.world_count))

        response = JointSpaceResponse(model)
        response.refresh(state)

        blocks = response.inverse_blocks.numpy()
        dofs = len(_arm_dofs(model))
        Hinv = _response_at(model, np.tile(q0, model.world_count), np.zeros(dofs, dtype=np.float32))
        np.testing.assert_allclose(blocks[0, :n, :n], Hinv, rtol=1e-4, atol=1e-6)
        # Each world holds an identical articulation, so their blocks must agree.
        for art in range(1, model.articulation_count):
            np.testing.assert_allclose(blocks[art, :n, :n], blocks[0, :n, :n], rtol=1e-5, atol=1e-6)

    def test_armature_enters_the_response(self):
        """Joint armature is rotor inertia the solver feels, so it must reduce alpha."""
        device = wp.get_device()
        q0 = np.array([0.3, -0.8], dtype=np.float32)

        def alpha_for(armature: float) -> np.ndarray:
            m = _two_link_builder(armature=armature).finalize(device=device)
            st = m.state()
            st.joint_q.assign(q0)
            o = JointSpaceResponse(m)
            o.refresh(st)
            return np.diag(o.inverse_blocks.numpy()[0, :2, :2]).copy()

        bare = alpha_for(0.0)
        with_armature = alpha_for(0.5)
        self.assertTrue(np.all(with_armature < bare))

        # alpha must match a dense inverse of H, which already includes the armature.
        m = _two_link_builder(armature=0.5).finalize(device=device)
        st = m.state()
        st.joint_q.assign(q0)
        newton.eval_fk(m, st.joint_q, st.joint_qd, st)
        H = newton.eval_mass_matrix(m, st).numpy()[0, :2, :2]
        np.testing.assert_allclose(with_armature, np.diag(np.linalg.inv(H)), rtol=1e-4)

    def test_refresh_does_not_mutate_state(self):
        """``refresh()`` must not write back into the caller's state.

        It runs forward kinematics internally; doing that on the caller's state
        would overwrite ``body_q``/``body_qd``, which are authoritative for
        maximal-coordinate solvers.
        """
        device = wp.get_device()
        model = _build_two_link(device)
        state = model.state()
        state.joint_q.assign(np.array([0.3, -0.8], dtype=np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        # Move the body pose away from FK of joint_q.
        body_q = state.body_q.numpy().copy()
        body_q[:, 0] += 5.0
        state.body_q.assign(body_q)

        JointSpaceResponse(model).refresh(state)
        np.testing.assert_allclose(state.body_q.numpy(), body_q, rtol=0, atol=0)

    def test_multi_articulation_indexing(self):
        """Two articulations in one model solve with their own response blocks.

        Every other test uses a single articulation, so ``art_base`` is always 0
        and an articulation-local index bug would be invisible. Here the second
        articulation's DOFs start at a nonzero base and carry different gains.
        """
        device = wp.get_device()
        h = 0.01
        kp = np.array([300.0, 200.0, 500.0, 400.0], dtype=np.float32)
        kd = np.array([3.0, 2.0, 5.0, 4.0], dtype=np.float32)
        q0 = np.array([0.3, -0.8, 0.1, -0.2], dtype=np.float32)
        target = np.array([0.6, 0.4, -0.3, 0.5], dtype=np.float32)

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(2):
            builder.add_builder(_two_link_builder())
        model = builder.finalize(device=device)
        self.assertEqual(model.articulation_count, 2)
        n = model.joint_dof_count
        self.assertEqual(n, 4)

        state = model.state()
        state.joint_q.assign(q0)
        control = model.control()
        control.joint_target_q.assign(target)

        actuator, response = _make_implicit_actuator(
            model,
            device,
            kp=wp.array(kp, dtype=float, device=device),
            kd=wp.array(kd, dtype=float, device=device),
        )
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)

        # Each articulation is its own 2x2 coupled solve.
        blocks = response.inverse_blocks.numpy()
        expected = np.zeros(n, dtype=np.float64)
        for a in range(2):
            sl = slice(2 * a, 2 * a + 2)
            A = blocks[a, :2, :2]
            f0 = kp[sl] * (target[sl] - q0[sl])
            J = np.eye(2) + h * np.diag(h * kp[sl] + kd[sl]) @ A
            expected[sl] = np.linalg.solve(J, h * f0) / h
        np.testing.assert_allclose(_arm_values(model, control.joint_f), expected, rtol=1e-3, atol=1e-3)

    @requires(*MUJOCO_MODULES)
    def test_refresh_from_solve_captures_without_warmup(self):
        """refresh_from_solve captures and replays, with no warm-up call first.

        Deliberately captures straight after constructing the response, so the whole
        path -- scratch setup, the per-column solves and the scatter -- has to be
        capture-safe. Where the device has no memory pool, allocating on a
        capturing stream would fail here.
        """
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("graph capture requires CUDA")

        model = _build_two_link(device, dummy_body=True)
        n = len(_arm_dofs(model))
        state = model.state()
        _set_arm(model, state.joint_q, [0.3, -0.8])
        solver = _mujoco_solver(self, model)
        solver.step(state, model.state(), model.control(), None, 0.01)

        response = JointSpaceResponse(model)  # fresh: nothing allocated by a prior call
        with wp.ScopedCapture(device) as capture:
            _refresh_from_mujoco(response, solver)
        wp.capture_launch(capture.graph)

        reference = JointSpaceResponse(model)
        reference.refresh(state)
        np.testing.assert_allclose(
            response.inverse_blocks.numpy()[0, :n, :n],
            reference.inverse_blocks.numpy()[0, :n, :n],
            rtol=2e-3,
            atol=1e-6,
        )

    @requires(*MUJOCO_MODULES)
    def test_response_from_mujoco_factorization(self):
        """Fill the response from the factorized inertia of MuJoCo's last step.

        MuJoCo recomputes its inertia at the step-start pose every step, so --
        unlike the compile-time, diagonal-only ``dof_invweight0`` -- the recovered
        inverse tracks inertial coupling at the current configuration. Checks
        :meth:`JointSpaceResponse.refresh_from_solve` against a host-side
        inverse-and-remap of that inertia, against the built-in dense recompute, and by
        driving the coupled implicit solve with it.
        """
        device = wp.get_device()
        h = 0.01
        kp = np.array([300.0, 200.0], dtype=np.float32)
        kd = np.array([3.0, 2.0], dtype=np.float32)
        q0 = np.array([0.3, -0.8], dtype=np.float32)  # away from qpos0: alpha differs from invweight0
        target = np.array([0.6, 0.4], dtype=np.float32)

        model = _build_two_link(device, dummy_body=True, worlds=2)
        worlds = model.world_count
        state = model.state()
        _set_arm(model, state.joint_q, np.tile(q0, worlds))
        control = model.control()
        _set_arm(model, control.joint_target_q, np.tile(target, worlds))

        # One solver step populates qM at the state's pose (computed before integration).
        solver = _mujoco_solver(self, model)
        state_out = model.state()
        solver.step(state, state_out, control, None, h)

        n = len(_arm_dofs(model)) // worlds
        self.assertEqual(solver.mj_model.nv * worlds, model.joint_dof_count)

        mjc_response = JointSpaceResponse(model)
        _refresh_from_mujoco(mjc_response, solver)
        response_newton = mjc_response.inverse_blocks.numpy()[0, :n, :n]

        # The solver's mass matrix must agree with the response's own dense recompute.
        response_ref = JointSpaceResponse(model)
        response_ref.refresh(state)
        np.testing.assert_allclose(response_newton, response_ref.inverse_blocks.numpy()[0, :n, :n], rtol=1e-4)

        # Drive the implicit solve with the solver-provided values (no refresh()).
        actuator, response = _make_implicit_actuator(
            model,
            device,
            kp=wp.array(np.tile(kp, worlds), dtype=float, device=device),
            kd=wp.array(np.tile(kd, worlds), dtype=float, device=device),
        )
        _refresh_from_mujoco(response, solver)
        np.testing.assert_allclose(response.inverse_blocks.numpy()[0, :n, :n], response_newton, rtol=1e-4)
        control.joint_f.zero_()
        actuator.step(state, control, dt=h)

        f0 = kp * (target - q0)
        jacobian = np.eye(n) + h * np.diag(h * kp + kd) @ response_newton
        expected = np.linalg.solve(jacobian, h * f0) / h
        np.testing.assert_allclose(_arm_values(model, control.joint_f)[:n], expected, rtol=1e-3, atol=1e-3)
        _assert_worlds_match(self, model, control.joint_f, rtol=1e-4, atol=1e-4)

    @requires(*MUJOCO_MODULES)
    def test_response_from_mujoco_free_and_ball_joints(self):
        """Verify refresh_from_solve converts MuJoCo's free and ball joint coordinates.

        The base hangs from a rotated parent frame with an offset CoM, so the
        frame rotation and the origin-to-CoM shift both matter.
        """
        device = wp.get_device()
        template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        base = template.add_link(
            com=wp.vec3(0.3, -0.2, 0.25), inertia=wp.mat33(0.2, 0.01, 0.0, 0.01, 0.3, 0.02, 0.0, 0.02, 0.25), mass=2.0
        )
        parent_rot = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.3, 0.2)), 0.9)
        root = template.add_joint_free(
            parent=-1, child=base, parent_xform=wp.transform(wp.vec3(0.4, -0.7, 1.1), parent_rot)
        )
        arm = template.add_link(
            com=wp.vec3(0.4, 0.0, 0.05), inertia=wp.mat33(0.05, 0.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.04), mass=1.0
        )
        hinge = template.add_joint_revolute(
            parent=base, child=arm, axis=newton.Axis.Y, parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0))
        )
        tip = template.add_link(
            com=wp.vec3(0.1, 0.2, 0.0), inertia=wp.mat33(0.03, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.04), mass=0.7
        )
        ball = template.add_joint_ball(
            parent=arm,
            child=tip,
            parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5)),
            child_xform=wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.4)),
        )
        template.add_articulation([root, hinge, ball])
        template.joint_q[3:7] = list(wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.2, 1.0, -0.4)), 0.7))
        template.joint_q[7] = 0.6
        template.joint_q[8:12] = list(wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.5, -0.3, 1.0)), 0.8))
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.replicate(template, 2)
        model = builder.finalize(device=device)

        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = _mujoco_solver(self, model)
        solver.step(state, model.state(), model.control(), None, 1.0e-6)

        response = JointSpaceResponse(model)
        _refresh_from_mujoco(response, solver, state)
        reference = JointSpaceResponse(model)
        reference.refresh(state)
        np.testing.assert_allclose(
            response.inverse_blocks.numpy(), reference.inverse_blocks.numpy(), rtol=1e-4, atol=1e-5
        )

    @requires(*MUJOCO_MODULES)
    def test_full_loop_response_from_mujoco_matches_refresh(self):
        """Closed-loop run with the coupled response from MuJoCo's inertia.

        Runs the same simulation twice, updating the response every step
        either from the solver's own factorization (``refresh_from_solve`` --
        the "solver-owned response" path) or with the built-in ``response.refresh()``.
        The refresh is scheduled at the same one-step-stale phase as the
        factorization, so the trajectories must coincide. On CUDA the
        whole step (actuator + solver + response update) is graph-captured, which
        is what requires both update paths to be kernel-only.
        """
        device = wp.get_device()
        h = 0.005
        outer_iters = 30
        kp = np.array([300.0, 200.0], dtype=np.float32)
        kd = np.array([3.0, 2.0], dtype=np.float32)
        q_init = np.array([0.3, -0.8], dtype=np.float32)
        target = np.array([0.6, 0.4], dtype=np.float32)

        def run(use_qm: bool) -> np.ndarray:
            model = _build_two_link(device, dummy_body=True)
            states = [model.state(), model.state()]
            control = model.control()
            _set_arm(model, control.joint_target_q, target)

            solver = _mujoco_solver(self, model)
            actuator, response = _make_implicit_actuator(
                model,
                device,
                kp=wp.array(kp, dtype=float, device=device),
                kd=wp.array(kd, dtype=float, device=device),
            )

            self.assertEqual(solver.mj_model.nv, model.joint_dof_count)

            def update_response(state_prev: newton.State) -> None:
                if use_qm:
                    # Full inverse response from the solver's factorization at the
                    # pose of the step that just ran — same staleness as refresh().
                    _refresh_from_mujoco(response, solver)
                else:
                    response.refresh(state_prev)

            def two_steps():
                for _ in range(2):  # even count: state buffers line up for graph replay
                    control.joint_f.zero_()
                    actuator.step(states[0], control, dt=h)
                    solver.step(states[0], states[1], control, None, h)
                    update_response(states[0])  # states[0] still holds the pre-step pose
                    states[0], states[1] = states[1], states[0]

            def reset():
                _set_arm(model, states[0].joint_q, q_init)
                states[0].joint_qd.zero_()
                newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
                response.refresh(states[0])  # prime the response at the initial pose

            reset()
            two_steps()  # warm-up: module loads and lazy allocations before capture

            reset()
            if device.is_cuda:
                with wp.ScopedCapture(device) as capture:
                    two_steps()
                step_fn = lambda: wp.capture_launch(capture.graph)  # noqa: E731
            else:
                step_fn = two_steps

            traj = []
            for _ in range(outer_iters):
                step_fn()
                traj.append(states[0].joint_q.numpy().copy())
            return np.array(traj)

        traj_qm = run(use_qm=True)
        traj_ref = run(use_qm=False)
        self.assertTrue(np.all(np.isfinite(traj_qm)))
        np.testing.assert_allclose(traj_qm, traj_ref, atol=1e-4)


# ---------------------------------------------------------------------------
# 7. Builder — from USD, programmatic, and free-joint replication
# ---------------------------------------------------------------------------


class TestActuatorBuilder(unittest.TestCase):
    """ModelBuilder actuator construction — grouping, params, state, and index layouts."""

    def test_modeling_spaces(self):
        """Reject mixed modeling paths and batch configurable spaces separately."""
        builder = newton.ModelBuilder()
        link = builder.add_link(mass=1.0, inertia=_POINT_MASS_INERTIA)
        joint = builder.add_joint_revolute(-1, link)
        index = builder.joint_qd_start[joint]
        motor = (MotorDC, {"kt": 0.5, "resistance": 2.0, "supply_voltage": 12.0})
        invalid = [
            ({"motor": motor}, "DUTY control"),
            ({"output_space": OutputSpace.DUTY}, "requires a motor"),
            ({"clamping": [(ClampingCurrentDuty, {})]}, "DUTY clamp"),
            (
                {
                    "motor": motor,
                    "output_space": OutputSpace.DUTY,
                    "clamping": [(ClampingMaxEffort, {"max_effort": 1.0})],
                },
                "EFFORT clamps",
            ),
            (
                {
                    "motor": motor,
                    "output_space": OutputSpace.DUTY,
                    "clamping": [(ClampingEffortSpeed, {"saturation_effort": 1.0, "velocity_limit": 10.0})],
                },
                "EFFORT clamps",
            ),
        ]
        for kwargs, message in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                builder.add_actuator(ActuatorControlPD, index=index, kp=1.0, **kwargs)
        builder.add_actuator(
            ActuatorControlPD, index=index, kp=1.0, clamping=[(ClampingMaxEffort, {"max_effort": 0.1})]
        )
        builder.add_actuator(ActuatorControlPD, index=index, kp=1.0, output_space=OutputSpace.DUTY, motor=motor)
        model = builder.finalize()
        self.assertEqual(len(model.actuators), 2)
        state, control = model.state(), model.control()
        control.joint_target_q.fill_(0.25)
        for actuator in model.actuators:
            actuator.step(state, control, dt=0.01)
        np.testing.assert_allclose(control.joint_f.numpy(), [0.85])

        # Direct construction enforces the same rules as the builder.
        def array(value):
            return wp.array([value], dtype=float)

        indices = wp.array([0], dtype=wp.uint32)
        with self.assertRaisesRegex(ValueError, "DUTY control"):
            Actuator(
                indices,
                control=ActuatorControlPD(array(1.0), array(0.0)),
                motor=MotorDC(array(0.5), array(2.0), array(12.0), use_power_supply=array(0.0)),
            )
        with self.assertRaisesRegex(ValueError, "EFFORT clamps"):
            Actuator(
                indices,
                control=ActuatorControlPD(array(1.0), array(0.0), output_space=OutputSpace.DUTY),
                clamping=[ClampingMaxEffort(array(1.0))],
                motor=MotorDC(array(0.5), array(2.0), array(12.0), use_power_supply=array(0.0)),
            )

    @requires("pxr.Usd")
    def test_from_usd(self):
        """Load actuators from a USD stage and verify params after finalize.

        The asset has two actuators:
          Joint1Actuator: PD (kp=100, kd=10) + MaxForce(50)
          Joint2Actuator: PD (kp=200, kd=20) + Delay(5)
        Different clamping/delay splits them into separate groups.
        """
        test_dir = os.path.dirname(__file__)
        usd_path = os.path.join(test_dir, "assets", "actuator_test.usda")
        if not os.path.exists(usd_path):
            self.skipTest(f"Test USD file not found: {usd_path}")

        builder = newton.ModelBuilder()
        result = parse_usd(builder, usd_path)
        self.assertGreater(result["actuator_count"], 0)
        model = builder.finalize()

        self.assertEqual(len(model.actuators), 2)
        clamped = next(a for a in model.actuators if a.clamping)
        delayed = next(a for a in model.actuators if _delay_of(a) is not None)

        self.assertEqual(clamped.num_actuators, 1)
        self.assertAlmostEqual(clamped.control.kp.numpy()[0], 100.0, places=3)
        self.assertAlmostEqual(clamped.control.kd.numpy()[0], 10.0, places=3)
        self.assertIsInstance(clamped.clamping[0], ClampingMaxEffort)
        self.assertAlmostEqual(clamped.clamping[0].max_effort.numpy()[0], 50.0, places=3)

        self.assertEqual(delayed.num_actuators, 1)
        self.assertAlmostEqual(delayed.control.kp.numpy()[0], 200.0, places=3)
        self.assertAlmostEqual(delayed.control.kd.numpy()[0], 20.0, places=3)
        np.testing.assert_array_equal(_delay_of(delayed).delay_steps.numpy(), [5])
        self.assertEqual(_delay_of(delayed).buf_depth, 5)

        stage = Usd.Stage.Open(usd_path)
        parsed = parse_actuator_prim(stage.GetPrimAtPath("/World/Robot/Joint1Actuator"))
        self.assertIsNotNone(parsed)
        self.assertIsInstance(parsed, ActuatorParsed)
        self.assertEqual(parsed.control_class, ActuatorControlPD)

    @requires("pxr.Usd")
    def test_from_usd_ignore_paths(self):
        """Actuator prims matched by ignore_paths are not registered."""
        test_dir = os.path.dirname(__file__)
        usd_path = os.path.join(test_dir, "assets", "actuator_test.usda")

        builder = newton.ModelBuilder()
        result = parse_usd(builder, usd_path, ignore_paths=[".*Joint1Actuator"])
        self.assertEqual(result["actuator_count"], 1)

        builder2 = newton.ModelBuilder()
        result2 = parse_usd(builder2, usd_path, ignore_paths=[".*Actuator"])
        self.assertEqual(result2["actuator_count"], 0)

    @requires("pxr.Usd", "newton_usd_schemas")
    def test_from_usd_instanceable(self):
        """Actuators and power supplies under instanceable prims import like the uninstanced asset."""
        from pxr import UsdPhysics

        test_dir = os.path.join(os.path.dirname(__file__), "assets")

        def load(asset, instanceable):
            stage = Usd.Stage.CreateInMemory()
            UsdPhysics.Scene.Define(stage, "/PhysicsScene")
            for i in range(2):
                robot = stage.DefinePrim(f"/World/Robot{i}")
                robot.GetReferences().AddReference(os.path.join(test_dir, asset), "/World/Robot")
                robot.SetInstanceable(instanceable)
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            result = parse_usd(builder, stage)
            actuator_dofs = {
                actuator: dof
                for entry in builder._actuator_entries.values()
                for actuator, dof in zip(entry.actuator_indices, entry.indices, strict=True)
            }
            dof_start = [builder.joint_qd_start[joint] for joint in builder.articulation_start]
            dof_start.append(builder.joint_dof_count)
            # Actuators are added in stage order, so each robot owns the next half of them.
            per_robot = len(actuator_dofs) // 2
            robot_dofs = []
            for i in range(2):
                dofs = [actuator_dofs[actuator] for actuator in range(i * per_robot, (i + 1) * per_robot)]
                # Older USD keeps the kinematic base out of the articulation, so a robot can own several.
                articulations = [bisect.bisect_right(dof_start, dof) - 1 for dof in dofs]
                for articulation in articulations:
                    self.assertEqual(builder.articulation_label[articulation], f"/World/Robot{i}")
                robot_dofs.append([dof - dof_start[a] for dof, a in zip(dofs, articulations, strict=True)])
            self.assertEqual(robot_dofs[0], robot_dofs[1])
            model = builder.finalize()
            loads = [supply.loads.numpy().tolist() for supply in model.power_supplies]
            return result["actuator_count"], builder.joint_count, robot_dofs, loads

        for asset, actuator_count, loads in (
            ("actuator_test.usda", 4, []),
            ("actuator_bam_test.usda", 6, [[0, 1, 3, 4]]),
        ):
            with self.subTest(asset=asset):
                expected = load(asset, instanceable=False)
                self.assertEqual((expected[0], expected[3]), (actuator_count, loads))
                self.assertEqual(load(asset, instanceable=True), expected)

    @requires("pxr.Usd")
    def test_from_usd_schema_plugin_not_loaded(self):
        """parse_actuator_prim works when the USD schema plugin is not registered.

        Simulates the headless case where GetAppliedSchemas() returns [] because
        the Newton schema plugin failed to load, but the raw apiSchemas metadata
        is still present on the prim.
        """
        test_dir = os.path.dirname(__file__)
        usd_path = os.path.join(test_dir, "assets", "actuator_test.usda")
        if not os.path.exists(usd_path):
            self.skipTest(f"Test USD file not found: {usd_path}")

        stage = Usd.Stage.Open(usd_path)
        prim = stage.GetPrimAtPath("/World/Robot/Joint1Actuator")

        with patch.object(type(prim), "GetAppliedSchemas", return_value=[]):
            self.assertEqual(prim.GetAppliedSchemas(), [], "patch must be active for this test to be meaningful")
            parsed = parse_actuator_prim(prim)

        self.assertIsNotNone(parsed)
        self.assertIsInstance(parsed, ActuatorParsed)
        self.assertEqual(parsed.control_class, ActuatorControlPD)
        self.assertAlmostEqual(parsed.control_kwargs["kp"], 100.0)
        self.assertAlmostEqual(parsed.control_kwargs["kd"], 10.0)

    def test_programmatic(self):
        """Mixed drive types, clamping, and delays via add_actuator.

        3-joint chain: PD, PID with DC motor clamping, PD with delay=4.
        Verifies grouping (3 groups), per-DOF params, and state shapes.
        """
        builder = newton.ModelBuilder()
        links = [builder.add_link() for _ in range(3)]
        joints = []
        for i, link in enumerate(links):
            parent = -1 if i == 0 else links[i - 1]
            joints.append(builder.add_joint_revolute(parent=parent, child=link, axis=newton.Axis.Z))
        builder.add_articulation(joints)
        dofs = [builder.joint_qd_start[j] for j in joints]

        builder.add_actuator(ActuatorControlPD, index=dofs[0], kp=50.0, kd=5.0, bias=1.0)
        builder.add_actuator(
            ActuatorControlPID,
            index=dofs[1],
            kp=100.0,
            ki=10.0,
            kd=20.0,
            clamping=[
                (ClampingEffortSpeed, {"saturation_effort": 80.0, "velocity_limit": 15.0, "max_motor_effort": 200.0})
            ],
        )
        builder.add_actuator(
            ActuatorControlPD, index=dofs[2], kp=150.0, command_interface=(CommandInterfaceDelay, {"delay_steps": 4})
        )

        model = builder.finalize()
        self.assertEqual(len(model.actuators), 3)

        pd_plain = next(a for a in model.actuators if isinstance(a.control, ActuatorControlPD) and _delay_of(a) is None)
        pid_act = next(a for a in model.actuators if isinstance(a.control, ActuatorControlPID))
        pd_delay = next(
            a for a in model.actuators if isinstance(a.control, ActuatorControlPD) and _delay_of(a) is not None
        )

        self.assertEqual(pd_plain.num_actuators, 1)
        np.testing.assert_array_almost_equal(pd_plain.control.kp.numpy(), [50.0])
        np.testing.assert_array_almost_equal(pd_plain.control.kd.numpy(), [5.0])
        np.testing.assert_array_almost_equal(pd_plain.control.bias.numpy(), [1.0])
        self.assertIsNone(pd_plain.state())

        self.assertEqual(pid_act.num_actuators, 1)
        np.testing.assert_array_almost_equal(pid_act.control.kp.numpy(), [100.0])
        np.testing.assert_array_almost_equal(pid_act.control.ki.numpy(), [10.0])
        np.testing.assert_array_almost_equal(pid_act.control.kd.numpy(), [20.0])
        self.assertIsInstance(pid_act.clamping[0], ClampingEffortSpeed)
        self.assertAlmostEqual(pid_act.clamping[0].saturation_effort.numpy()[0], 80.0, places=3)
        self.assertAlmostEqual(pid_act.clamping[0].max_motor_effort.numpy()[0], 200.0, places=3)
        pid_state = pid_act.state()
        self.assertIsNotNone(pid_state.control_state)
        self.assertEqual(pid_state.control_state.integral.shape, (1,))
        np.testing.assert_array_equal(pid_state.control_state.integral.numpy(), [0.0])

        self.assertEqual(pd_delay.num_actuators, 1)
        np.testing.assert_array_almost_equal(pd_delay.control.kp.numpy(), [150.0])
        np.testing.assert_array_equal(_delay_of(pd_delay).delay_steps.numpy(), [4])
        self.assertEqual(_delay_of(pd_delay).buf_depth, 4)
        ds = _delay_state_of(pd_delay.state())
        self.assertEqual(ds.buffer_pos.shape, (4, 1))
        np.testing.assert_array_equal(ds.num_pushes.numpy(), [0])

    def test_free_joint_with_replication(self):
        """Free-joint base + 2 revolute children x 3 envs.

        Verifies:
        - pos_indices != indices when joint_q layout differs from joint_qd
        - Correct per-DOF parameter replication across environments
        - The shared delay buffer is as deep as the largest max_delay
        - State shapes scale with num_envs
        """
        num_envs = 3

        template = newton.ModelBuilder()
        base = template.add_link()
        j_free = template.add_joint_free(child=base)
        link1 = template.add_link()
        j1 = template.add_joint_revolute(parent=base, child=link1, axis=newton.Axis.Z)
        link2 = template.add_link()
        j2 = template.add_joint_revolute(parent=link1, child=link2, axis=newton.Axis.Y)
        template.add_articulation([j_free, j1, j2])

        dof1 = template.joint_qd_start[j1]
        dof2 = template.joint_qd_start[j2]

        template.add_actuator(
            ActuatorControlPD,
            index=dof1,
            kp=100.0,
            kd=10.0,
            pos_index=template.joint_q_start[j1],
            command_interface=(CommandInterfaceDelay, {"delay_steps": 2, "max_delay": 10}),
        )
        template.add_actuator(
            ActuatorControlPD,
            index=dof2,
            kp=200.0,
            kd=20.0,
            pos_index=template.joint_q_start[j2],
            command_interface=(CommandInterfaceDelay, {"delay_steps": 3}),
        )

        builder = newton.ModelBuilder()
        builder.replicate(template, num_envs)
        model = builder.finalize()

        self.assertEqual(len(model.actuators), 1)
        act = model.actuators[0]
        n = 2 * num_envs
        self.assertEqual(act.num_actuators, n)

        pos_idx = act.pos_indices.numpy()
        vel_idx = act.indices.numpy()
        self.assertFalse(
            np.array_equal(pos_idx, vel_idx),
            "pos_indices should differ from indices for free-joint articulations",
        )

        np.testing.assert_array_almost_equal(act.control.kp.numpy(), [100.0, 200.0] * num_envs)
        np.testing.assert_array_almost_equal(act.control.kd.numpy(), [10.0, 20.0] * num_envs)

        np.testing.assert_array_equal(_delay_of(act).delay_steps.numpy(), [2, 3] * num_envs)
        self.assertEqual(_delay_of(act).buf_depth, 10)

        act_state = act.state()
        self.assertEqual(_delay_state_of(act_state).buffer_pos.shape, (10, n))
        np.testing.assert_array_equal(_delay_state_of(act_state).num_pushes.numpy(), [0] * n)

    def test_power_supply_validation(self):
        """add_power_supply rejects invalid input, and finalize warns about motors without their power supply."""
        template = newton.ModelBuilder()
        link = template.add_link()
        joint = template.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        template.add_actuator(
            ActuatorControlPD,
            output_space=OutputSpace.DUTY,
            index=template.joint_qd_start[joint],
            kp=1.0,
            motor=(MotorDC, {"kt": 1.0, "resistance": 1.0, "supply_voltage": 12.0, "use_power_supply": True}),
        )
        builder = newton.ModelBuilder()
        builder.add_world(template)
        builder.begin_world()
        builder.add_builder(template)
        builder.add_actuator(ActuatorControlPD, index=builder.joint_qd_start[-1], kp=1.0)
        builder.add_power_supply(PowerSupplyDCSource, [1], nominal_voltage=12.0, resistance=0.5)

        valid = {"nominal_voltage": 12.0, "resistance": 0.5, "capacitance": 1e-3}
        battery = {"ocv_voltage": (3.0, 4.2), "series_cells": 6, "capacity_ah": 2.0}
        cases = {
            "at least one": (PowerSupplyDCSource, [], valid),
            "requires 'nominal_voltage'": (PowerSupplyDCSource, [2], {"resistance": 0.5}),
            "resistance must be non-negative": (PowerSupplyDCSource, [2], {**valid, "resistance": -0.5}),
            "capacitance must be non-negative": (PowerSupplyDCSource, [2], {**valid, "capacitance": -1.0}),
            r"unknown argument\(s\) \['min_voltage'\]": (PowerSupplyDCSource, [2], {**valid, "min_voltage": 9.0}),
            "requires 'capacity'": (PowerSupplyBattery, [2], {"ocv_voltage": (3.0, 4.2)}),
            "ocv_voltage must be finite, non-negative and not decrease": (
                PowerSupplyBattery,
                [2],
                {**battery, "ocv_voltage": (4.2, 3.0)},
            ),
            "already draws": (PowerSupplyDCSource, [1], valid),
            "does not draw from a power supply": (PowerSupplyDCSource, [2], valid),
            "does not exist": (PowerSupplyDCSource, [3], valid),
            "belongs to world 0": (PowerSupplyDCSource, [0], valid),
        }
        for message, (supply_class, actuators, kwargs) in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                builder.add_power_supply(supply_class, actuators, **kwargs)
        builder.end_world()
        with self.assertWarnsRegex(NewtonWarning, r"actuator\(s\) \[0\] have no power supply"):
            builder.finalize()

    def test_attribute_frequencies(self):
        """Control and the actuator containers report the frequencies of their arrays."""
        template = newton.ModelBuilder()
        links = [template.add_link() for _ in range(2)]
        joints = [
            template.add_joint_revolute(parent=-1, child=links[0], axis=newton.Axis.Z),
            template.add_joint_revolute(parent=links[0], child=links[1], axis=newton.Axis.Z),
        ]
        template.add_articulation(joints)
        template.add_actuator(
            ActuatorControlPD,
            index=template.joint_qd_start[joints[0]],
            kp=1.0,
            clamping=[(ClampingMaxEffort, {"max_effort": 1.0})],
        )
        servo = template.add_actuator(
            ActuatorControlPD,
            output_space=OutputSpace.DUTY,
            index=template.joint_qd_start[joints[1]],
            kp=1.0,
            motor=(MotorDC, {"kt": 1.0, "resistance": 1.0, "supply_voltage": 12.0, "use_power_supply": True}),
        )
        template.add_power_supply(PowerSupplyDCSource, [servo], nominal_voltage=12.0, resistance=0.5)
        builder = newton.ModelBuilder()
        builder.replicate(template, 3)
        model = builder.finalize()
        control = model.control()
        actuator = newton.Model.AttributeFrequency.ACTUATOR

        self.assertEqual(model.actuator_count, 6)
        (supplies,) = model.power_supplies
        self.assertEqual(supplies.num_power_supplies, 3)
        np.testing.assert_array_equal(supplies.load_start.numpy(), [0, 1, 2, 3])
        np.testing.assert_array_equal(supplies.loads.numpy(), [1, 3, 5])
        np.testing.assert_array_equal(supplies.world.numpy(), [0, 1, 2])
        for name, frequency in {
            "actuator_supply_current": actuator,
            "actuator_supply_conductance": actuator,
            "actuator_supply_voltage": actuator,
            "joint_target_q": newton.Model.AttributeFrequency.JOINT_COORD,
        }.items():
            self.assertEqual(control.get_attribute_frequency(name), frequency)
        motor = next(a for a in model.actuators if a.motor is not None)
        sim_state, sim_control = motor.sim_state(), motor.sim_control()
        for source, name, frequency in (
            (sim_state, "joint_q", newton.Model.AttributeFrequency.JOINT_COORD),
            (sim_control, "joint_f", newton.Model.AttributeFrequency.JOINT_DOF),
            (sim_control, "actuator_supply_voltage", actuator),
            (sim_control, "actuator_supply_current", actuator),
            (sim_control, "actuator_supply_conductance", actuator),
        ):
            self.assertEqual(source.get_attribute_frequency(name), frequency)
        for source, name in ((control, "kp"), (sim_control, "kp")):
            with self.subTest(name=name), self.assertRaisesRegex(KeyError, f"'{name}' is not known"):
                source.get_attribute_frequency(name)

    @requires("pxr.Usd")
    def test_usd_unknown_actuator_schema_warns(self):
        """An unknown Newton actuator API token warns; registered tokens and their bases do not."""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            """#usda 1.0
def Xform "World"
{
    def PhysicsRevoluteJoint "Joint"
    {
    }
    def NewtonActuator "Actuator" (
        prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI", "NewtonActuatorDelayAPI", "NewtonFooAPI"]
    )
    {
        rel newton:targets = </World/Joint>
    }
}
"""
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parsed = parse_actuator_prim(stage.GetPrimAtPath("/World/Actuator"))
        self.assertEqual(parsed.control_class, ActuatorControlPD)
        messages = [str(w.message) for w in caught if "actuator schema" in str(w.message)]
        self.assertEqual(len(messages), 1)
        self.assertIn("NewtonFooAPI", messages[0])

    @requires("pxr.Usd")
    def test_usd_registered_sensor_joint_relationship(self):
        """A registered sensor reads its joint parameter from the USD relationship of the same name."""
        from newton._src.actuators.usd_parser import _SCHEMA_REGISTRY  # noqa: PLC0415

        newton.actuators.register_actuator_component(
            "TestEncoderAPI", ActuatorSensorEncoder, newton.actuators.ComponentKind.SENSOR
        )
        self.addCleanup(_SCHEMA_REGISTRY.pop, "TestEncoderAPI")
        asset = os.path.join(os.path.dirname(__file__), "assets", "actuator_test.usda")

        def load(output_joint: str | None) -> tuple[newton.ModelBuilder, dict]:
            stage = Usd.Stage.Open(asset)
            stage.SetEditTarget(stage.GetSessionLayer())
            prim = stage.GetPrimAtPath("/World/Robot/Joint1Actuator")
            prim.AddAppliedSchema("TestEncoderAPI")
            if output_joint is not None:
                prim.CreateRelationship("newton:outputJoint").SetTargets([output_joint])
            builder = newton.ModelBuilder()
            return builder, parse_usd(builder, stage)

        builder, result = load("/World/Robot/Joint2")
        model = builder.finalize()
        encoders = [
            actuator.sensor for actuator in model.actuators if isinstance(actuator.sensor, ActuatorSensorEncoder)
        ]
        self.assertEqual(len(encoders), 1)
        joint2 = result["path_joint_map"]["/World/Robot/Joint2"]
        np.testing.assert_array_equal(encoders[0].output_joint_indices.numpy(), [builder.joint_qd_start[joint2]])

        with self.assertRaisesRegex(ValueError, "not a known joint"):
            load("/World/Robot/Base")
        with self.assertRaisesRegex(ValueError, "output_joint"):
            load(None)


@requires("pxr.Usd", "newton_usd_schemas")
class TestActuatorUsdMotor(unittest.TestCase):
    """USD import of motors, duty clamps, power supplies and the renamed schema attributes."""

    _ASSET = os.path.join(os.path.dirname(__file__), "assets", "actuator_bam_test.usda")

    def _stage(self) -> "Usd.Stage":
        """Open the BAM asset with the session layer as edit target."""
        stage = Usd.Stage.Open(self._ASSET)
        stage.SetEditTarget(stage.GetSessionLayer())
        return stage

    @staticmethod
    def _inline_stage(schemas: Sequence[str], attributes: str = "") -> "Usd.Stage":
        """Return a stage with one revolute joint driven by an actuator with *schemas* and *attributes*."""
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().ImportFromString(
            f"""#usda 1.0
def Xform "World"
{{
    def PhysicsRevoluteJoint "Joint"
    {{
    }}
    def NewtonActuator "Actuator" (
        prepend apiSchemas = {json.dumps(list(schemas))}
    )
    {{
        rel newton:targets = </World/Joint>
        {attributes}
    }}
}}
"""
        )
        return stage

    def test_motor_from_usd(self):
        """Servos with a DC motor, duty clamps and a shared DC source, loaded from USD and replicated.

        The knee and ankle servos draw from PowerSupply and estimate the
        current from its voltage. The toe servo has a fixed 5 V supply and
        estimates the current from a nominal 12 V with its own firmware
        estimates of kt and resistance. SpareBattery has no actuators, so it
        is not imported. Each servo computes the duty ``0.5 * error``,
        bounded by the current window ``resistance_estimate * max_current /
        voltage_estimate`` at rest and by ``max_duty``, and the source of
        nominal voltage ``E`` and resistance ``R`` settles at
        ``E / (1 + R * sum(duty**2 / resistance))`` for loads at rest.
        """
        template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        result = parse_usd(template, self._stage())
        self.assertEqual(result["actuator_count"], 3)
        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize()

        self.assertEqual(len(model.actuators), 2)
        knee_and_ankle = next(a for a in model.actuators if a.num_actuators == 4)
        toe = next(a for a in model.actuators if a.num_actuators == 2)
        np.testing.assert_allclose(knee_and_ankle.motor.kt.numpy(), [0.6] * 4)
        np.testing.assert_allclose(knee_and_ankle.motor.resistance.numpy(), [2.0] * 4)
        np.testing.assert_array_equal(knee_and_ankle.motor.use_power_supply.numpy(), [1.0] * 4)
        np.testing.assert_allclose(toe.motor.supply_voltage.numpy(), [5.0] * 2)
        np.testing.assert_array_equal(toe.motor.use_power_supply.numpy(), [0.0] * 2)
        (clamp,) = toe.clamping
        self.assertIsInstance(clamp, ClampingCurrentDuty)
        self.assertIs(clamp.voltage_source, ClampingCurrentDuty.VoltageSource.NOMINAL)
        for name, value in {
            "max_current": 1.0,
            "max_duty": 0.3,
            "kt_estimate": 0.8,
            "resistance_estimate": 3.0,
            "voltage_estimate": 12.0,
            "min_voltage_estimate": 0.5,
        }.items():
            np.testing.assert_allclose(getattr(clamp, name).numpy(), [value] * 2, rtol=1e-6, err_msg=name)
        self.assertIs(knee_and_ankle.clamping[0].voltage_source, ClampingCurrentDuty.VoltageSource.INPUT)
        np.testing.assert_array_equal(_delay_of(toe).delay_steps.numpy(), [2, 2])
        (sources,) = model.power_supplies
        self.assertIsInstance(sources, PowerSupplyDCSource)
        np.testing.assert_allclose(sources.nominal_voltage.numpy(), [6.0, 6.0])
        np.testing.assert_allclose(sources.resistance.numpy(), [0.5, 0.5])
        np.testing.assert_allclose(sources.bus_time_constant.numpy(), [0.0, 0.0])
        np.testing.assert_array_equal(sources.load_start.numpy(), [0, 2, 4])
        np.testing.assert_array_equal(sources.loads.numpy(), [0, 1, 3, 4])
        np.testing.assert_array_equal(sources.world.numpy(), [0, 1])

        coords = [
            template.joint_q_start[template.joint_label.index(f"/World/Robot/{n}")] for n in ("knee", "ankle", "toe")
        ]
        q = np.zeros(model.joint_coord_count, dtype=np.float32)
        for world, values in enumerate(([0.3, -0.1, 0.2], [-0.2, 0.4, -0.3])):
            q[np.array(coords) + world * template.joint_coord_count] = values
        state, control = model.state(), model.control()
        state.joint_q.assign(q)
        control.joint_target_q.fill_(1.0)
        dof = _actuator_dofs(model)
        duty_request = 0.5 * (1.0 - q[dof])
        on_source = np.tile([True, True, False], 2)
        source = np.repeat([0, 1], 3)
        kt, resistance = 0.6, 2.0
        resistance_estimate, max_duty = np.tile([2.0, 2.0, 3.0], 2), np.tile([1.0, 1.0, 0.3], 2)
        source_voltage = np.array([6.0, 6.0])
        states = [(actuator, actuator.state(), actuator.state()) for actuator in model.actuators]
        for step in range(2):
            voltage = np.where(on_source, source_voltage[source], 5.0)
            window = resistance_estimate * 1.0 / np.where(on_source, voltage, 12.0)
            duty = np.clip(np.clip(duty_request, -window, window), -max_duty, max_duty)
            control.joint_f.zero_()
            for actuator, current, nxt in states:
                actuator.step(state, control, current, nxt, dt=0.01)
            states = [(actuator, nxt, current) for actuator, current, nxt in states]
            sources.step(control)
            applied = np.zeros(model.joint_dof_count)
            applied[dof] = kt * duty * voltage / resistance
            np.testing.assert_allclose(control.joint_f.numpy(), applied, rtol=1e-5, err_msg=f"step {step}")
            conductance = np.bincount(source[on_source], (duty**2 / resistance)[on_source], minlength=2)
            source_voltage = 6.0 / (1.0 + 0.5 * conductance)
        self.assertTrue(np.all(source_voltage < 6.0))

    def test_power_supply_prims(self):
        """Power supply prims parse to their class and authored parameters, which the class accepts."""
        from newton._src.actuators.usd_parser import _parse_power_supply_prim  # noqa: PLC0415

        stage = self._stage()
        cls, kwargs = _parse_power_supply_prim(stage.GetPrimAtPath("/World/Robot/PowerSupply"))
        self.assertIs(cls, PowerSupplyDCSource)
        self.assertEqual(kwargs, {"nominal_voltage": 6.0, "resistance": 0.5})
        cls, kwargs = _parse_power_supply_prim(stage.GetPrimAtPath("/World/Robot/SpareBattery"))
        self.assertIs(cls, PowerSupplyBattery)
        resolved = cls.resolve_arguments(kwargs)
        for name, value in {
            "capacity": 7200.0,
            "ocv_voltage": (18.0, 22.2, 25.2),
            "ocv_state_of_charge": (0.0, 0.2, 1.0),
            "resistance": 0.1,
            "polarization_resistance": (0.02,),
            "polarization_time_constant": (30.0,),
            "min_voltage": 18.0,
            "initial_state_of_charge": 0.8,
            "coulombic_efficiency": 1.0,
        }.items():
            np.testing.assert_allclose(resolved[name], value, rtol=1e-6, err_msg=name)
        self.assertIsNone(_parse_power_supply_prim(stage.GetPrimAtPath("/World/Robot/knee")))

    def test_bias_and_deprecated_const_effort(self):
        """newton:bias maps to bias; the deprecated newton:constEffort is used, with a warning, only without it."""
        for bias, const_effort, expected in ((0.25, None, 0.25), (None, 0.5, 0.5), (0.25, 0.5, 0.25)):
            with self.subTest(bias=bias, const_effort=const_effort):
                stage = self._stage()
                prim = stage.GetPrimAtPath("/World/Robot/knee_actuator")
                for name, value in (("newton:bias", bias), ("newton:constEffort", const_effort)):
                    if value is not None:
                        prim.GetAttribute(name).Set(value)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    parsed = parse_actuator_prim(prim)
                self.assertEqual(parsed.control_kwargs["bias"], expected)
                self.assertNotIn("const_effort", parsed.control_kwargs)
                deprecations = [str(w.message) for w in caught if issubclass(w.category, NewtonDeprecationWarning)]
                if bias is None:
                    self.assertEqual(len(deprecations), 1)
                    self.assertIn("/World/Robot/knee_actuator", deprecations[0])
                else:
                    self.assertEqual(deprecations, [])
                builder = newton.ModelBuilder()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", NewtonDeprecationWarning)
                    parse_usd(builder, stage)
                model = builder.finalize()
                knee_and_ankle = next(a for a in model.actuators if a.num_actuators == 2)
                np.testing.assert_allclose(knee_and_ankle.control.bias.numpy(), [expected, 0.0])

    def test_effort_speed_clamping(self):
        """NewtonEffortSpeedClampingAPI and the deprecated NewtonDCMotorClampingAPI map to ClampingEffortSpeed."""
        attributes = "float newton:saturationEffort = 8.0\n        float newton:velocityLimit = 4.0"
        for schema, deprecated in (("NewtonEffortSpeedClampingAPI", False), ("NewtonDCMotorClampingAPI", True)):
            with self.subTest(schema=schema), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                stage = self._inline_stage(["NewtonPDControlAPI", schema], attributes)
                parsed = parse_actuator_prim(stage.GetPrimAtPath("/World/Actuator"))
                self.assertEqual(
                    parsed.component_specs,
                    [(ClampingEffortSpeed, {"saturation_effort": 8.0, "velocity_limit": 4.0})],
                )
                deprecations = [str(w.message) for w in caught if issubclass(w.category, NewtonDeprecationWarning)]
                self.assertEqual(len(deprecations), int(deprecated))
                if deprecated:
                    self.assertIn("NewtonEffortSpeedClampingAPI", deprecations[0])
        stage = self._inline_stage(
            ["NewtonPDControlAPI", "NewtonEffortSpeedClampingAPI", "NewtonDCMotorClampingAPI"], attributes
        )
        with self.assertRaisesRegex(ValueError, "/World/Actuator.*applies both"):
            parse_actuator_prim(stage.GetPrimAtPath("/World/Actuator"))

    def test_parse_errors(self):
        """Invalid motor, duty and power supply setups raise errors that name the actuator prim."""
        newton.actuators.register_actuator_component("TestMotorAPI", MotorDC, newton.actuators.ComponentKind.MOTOR)
        from newton._src.actuators.usd_parser import _SCHEMA_REGISTRY  # noqa: PLC0415

        self.addCleanup(_SCHEMA_REGISTRY.pop, "TestMotorAPI")
        cases = {
            "multiple motors": lambda prim: prim.AddAppliedSchema("TestMotorAPI"),
            "EFFORT clamps cannot be combined with a motor": lambda prim: prim.AddAppliedSchema(
                "NewtonMaxEffortClampingAPI"
            ),
            "A DUTY control requires a motor": lambda prim: prim.RemoveAppliedSchema("NewtonDCMotorAPI"),
            "not a power supply prim": lambda prim: prim.CreateRelationship("newton:powerSupply").SetTargets(
                ["/World/Robot/knee"]
            ),
            r"missing parameter\(s\): kt": lambda prim: prim.GetAttribute("newton:kt").Block(),
            "NOMINAL voltage_source requires": lambda prim: prim.GetAttribute("newton:voltageEstimate").Block(),
        }
        for message, author in cases.items():
            with self.subTest(message):
                stage = self._stage()
                author(stage.GetPrimAtPath("/World/Robot/toe_actuator"))
                with self.assertRaisesRegex(ValueError, f"/World/Robot/toe_actuator'.*{message}"):
                    parse_usd(newton.ModelBuilder(), stage)


# ---------------------------------------------------------------------------
# 8. Parameter binding and access via ArticulationView
# ---------------------------------------------------------------------------


class TestActuatorSelectionAPI(unittest.TestCase):
    """Tests for actuator parameter access via ArticulationView."""

    def build_actuator_view(self):
        single_world_builder = newton.ModelBuilder()
        body = single_world_builder.add_link()
        joint = single_world_builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z)
        single_world_builder.add_articulation([joint], label="robot")
        single_world_builder.add_actuator(
            ActuatorControlPD,
            index=single_world_builder.joint_qd_start[joint],
            kp=100.0,
        )

        builder = newton.ModelBuilder()
        builder.replicate(single_world_builder, 2)
        model = builder.finalize()
        view = ArticulationView(model, "robot")
        return model.actuators[0], view

    def run_test_actuator_selection(self, use_mask: bool, use_multiple_artics_per_view: bool):
        mjcf = """<?xml version="1.0" ?>
<mujoco model="myart">
    <worldbody>
    <body name="root" pos="0 0 0">
      <body name="link1" pos="0.0 -0.5 0">
        <joint name="joint1" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      </body>
      <body name="link2" pos="-0.0 -0.7 0">
        <joint name="joint2" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      </body>
      <body name="link3" pos="-0.0 -0.9 0">
        <joint name="joint3" type="slide" axis="1 0 0" range="-50.5 50.5"/>
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

        num_joints_per_articulation = 3
        num_articulations_per_world = 2
        num_worlds = 3
        num_actuators = num_joints_per_articulation * num_articulations_per_world * num_worlds

        single_articulation_builder = newton.ModelBuilder()
        single_articulation_builder.add_mjcf(mjcf)

        joint_names = [
            "myart/worldbody/root/link1/joint1",
            "myart/worldbody/root/link2/joint2",
            "myart/worldbody/root/link3/joint3",
        ]
        for i, jname in enumerate(joint_names):
            j_idx = single_articulation_builder.joint_label.index(jname)
            dof = single_articulation_builder.joint_qd_start[j_idx]
            single_articulation_builder.add_actuator(ActuatorControlPD, index=dof, kp=100.0 * (i + 1))

        single_world_builder = newton.ModelBuilder()
        for _i in range(num_articulations_per_world):
            single_world_builder.add_builder(single_articulation_builder)

        single_world_builder.articulation_label[1] = "art1"
        if use_multiple_artics_per_view:
            single_world_builder.articulation_label[0] = "art1"
        else:
            single_world_builder.articulation_label[0] = "art0"

        builder = newton.ModelBuilder()
        for _i in range(num_worlds):
            builder.add_world(single_world_builder)

        model = builder.finalize()

        joints_to_include = ["joint3"]
        joint_view = ArticulationView(model, "art1", include_joints=joints_to_include)

        actuator = model.actuators[0]

        kp_values = joint_view.get_actuator_parameter(actuator, actuator.control, "kp").numpy().copy()

        if use_multiple_artics_per_view:
            self.assertEqual(kp_values.shape, (num_worlds, 2))
            np.testing.assert_array_almost_equal(kp_values, [[300.0, 300.0]] * num_worlds)
        else:
            self.assertEqual(kp_values.shape, (num_worlds, 1))
            np.testing.assert_array_almost_equal(kp_values, [[300.0]] * num_worlds)

        val = 1000.0
        for world_idx in range(kp_values.shape[0]):
            for dof_idx in range(kp_values.shape[1]):
                kp_values[world_idx, dof_idx] = val
                val += 100.0

        mask = None
        if use_mask:
            mask = wp.array([False, True, False], dtype=bool, device=model.device)

        wp_kp = wp.array(kp_values, dtype=float, device=model.device)
        joint_view.set_actuator_parameter(actuator, actuator.control, "kp", wp_kp, mask=mask)

        expected_kp = []
        if use_mask:
            if use_multiple_artics_per_view:
                expected_kp = [
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    1200.0,
                    100.0,
                    200.0,
                    1300.0,
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    300.0,
                ]
            else:
                expected_kp = [
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    1100.0,
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    300.0,
                ]
        else:
            if use_multiple_artics_per_view:
                expected_kp = [
                    100.0,
                    200.0,
                    1000.0,
                    100.0,
                    200.0,
                    1100.0,
                    100.0,
                    200.0,
                    1200.0,
                    100.0,
                    200.0,
                    1300.0,
                    100.0,
                    200.0,
                    1400.0,
                    100.0,
                    200.0,
                    1500.0,
                ]
            else:
                expected_kp = [
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    1000.0,
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    1100.0,
                    100.0,
                    200.0,
                    300.0,
                    100.0,
                    200.0,
                    1200.0,
                ]

        measured_kp = actuator.control.kp.numpy()
        for i in range(num_actuators):
            self.assertAlmostEqual(
                expected_kp[i],
                measured_kp[i],
                places=4,
                msg=f"Expected kp[{i}]={expected_kp[i]}, got {measured_kp[i]}",
            )

    def test_actuator_selection_one_per_view_no_mask(self):
        self.run_test_actuator_selection(use_mask=False, use_multiple_artics_per_view=False)

    def test_actuator_selection_two_per_view_no_mask(self):
        self.run_test_actuator_selection(use_mask=False, use_multiple_artics_per_view=True)

    def test_actuator_selection_one_per_view_with_mask(self):
        self.run_test_actuator_selection(use_mask=True, use_multiple_artics_per_view=False)

    def test_actuator_selection_two_per_view_with_mask(self):
        self.run_test_actuator_selection(use_mask=True, use_multiple_artics_per_view=True)

    def test_actuator_parameter_of_multi_joint_actuator(self):
        """Map a multi-joint actuator's parameters to its first joint's DOF, and reject per-joint parameters."""
        template = newton.ModelBuilder()
        joints = [
            template.add_joint_revolute(parent=-1, child=template.add_link(), axis=newton.Axis.Z) for _ in range(2)
        ]
        template.add_articulation(joints, label="robot")
        template.add_actuator(
            ActuatorControlPD,
            index=[template.joint_qd_start[j] for j in joints],
            kp=5.0,
            transmission=(TransmissionFixed, {"gear": [1.0, 2.0]}),
        )
        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize()
        view = ArticulationView(model, "robot")
        actuator = model.actuators[0]

        kp = view.get_actuator_parameter(actuator, actuator.control, "kp")
        np.testing.assert_allclose(kp.numpy().reshape(view.world_count, -1), [[5.0, 0.0]] * view.world_count)
        with self.assertRaisesRegex(ValueError, "one entry per actuator"):
            view.get_actuator_parameter(actuator, actuator.transmission, "gear")

    def test_set_actuator_parameter_rejects_invalid_masks_before_launch(self):
        actuator, view = self.build_actuator_view()
        values = wp.ones((view.world_count, 1), dtype=wp.float32, device=view.device)

        invalid_masks = (
            (wp.ones((view.world_count, 1), dtype=wp.bool, device=view.device), "mask shape"),
            (wp.ones(view.world_count, dtype=wp.int32, device=view.device), "Boolean mask"),
        )
        if wp.is_cuda_available():
            other_device = "cpu" if view.device.is_cuda else "cuda:0"
            invalid_masks += ((wp.ones(view.world_count, dtype=wp.bool, device=other_device), "device"),)

        for mask, message in invalid_masks:
            with self.subTest(shape=mask.shape, dtype=mask.dtype, device=mask.device):
                with patch.object(wp, "launch") as launch:
                    with self.assertRaisesRegex(ValueError, message):
                        view.set_actuator_parameter(actuator, actuator.control, "kp", values, mask=mask)
                    launch.assert_not_called()

    def test_selection_api_updates_implicit_solve(self):
        """Gain writes reach the installed implicit solve, through either write path.

        ``set_effort_mode_implicit`` re-points the drive's parameter arrays
        at columns of a packed array. Both the masked scatter used by
        ``set_actuator_parameter`` and a direct ``.assign`` must land in that
        pack. Re-installing the mode must also reuse the same pack, otherwise
        the second bind would detach the views handed out by the first.
        """
        device = wp.get_device()
        h = 0.01
        kp1, kp2, kd_val = 500.0, 2000.0, 5.0
        q0, target = 0.2, 1.0

        model = _build_pendulum(device)
        state = model.state()
        state.joint_q.assign(np.array([q0], dtype=np.float32))
        control = model.control()
        control.joint_target_q.assign(np.array([target], dtype=np.float32))

        actuator, response = _make_implicit_actuator(
            model,
            device,
            kp=wp.array([kp1], dtype=float, device=device),
            kd=wp.array([kd_val], dtype=float, device=device),
        )

        view = ArticulationView(model, "*", verbose=False)
        np.testing.assert_allclose(view.get_actuator_parameter(actuator, actuator.control, "kp").numpy(), [[kp1]])
        view.set_actuator_parameter(actuator, actuator.control, "kp", wp.array([[kp2]], dtype=float, device=device))
        np.testing.assert_allclose(actuator.control.kp.numpy(), [kp2])

        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)
        expected = _expected_implicit_pd(model, state, kp2, kd_val, target, h)
        self.assertAlmostEqual(control.joint_f.numpy()[0], expected, delta=abs(expected) * 1e-4)

        # Re-installing must keep the same pack, so a direct assign still lands.
        pack = actuator.control._param_pack
        actuator.set_effort_mode_implicit(response=response)
        self.assertIs(actuator.control._param_pack, pack)
        actuator.control.kp.assign(np.array([kp1], dtype=np.float32))
        control.joint_f.zero_()
        _refresh_and_step(actuator, response, state, control, h)
        expected = _expected_implicit_pd(model, state, kp1, kd_val, target, h)
        self.assertAlmostEqual(control.joint_f.numpy()[0], expected, delta=abs(expected) * 1e-4)


# ---------------------------------------------------------------------------
# 9. State reset (masked and full)
# ---------------------------------------------------------------------------


class TestStateReset(unittest.TestCase):
    """Exercise State.reset() for delay, PID, and composed Actuator.State."""

    def test_delay_masked_reset(self):
        """Push data into 4-DOF delay buffer, reset DOFs 1 and 3, verify others untouched."""
        n, max_delay = 4, 2
        device = wp.get_device()
        delays = wp.array([max_delay] * n, dtype=wp.int32, device=device)
        delay = CommandInterfaceDelay(delay_steps=delays, max_delay=max_delay)
        delay.finalize(device, n)

        state_0 = delay.state(n, device)
        state_1 = delay.state(n, device)
        indices = wp.array(list(range(n)), dtype=wp.uint32, device=device)

        for step in range(3):
            tgt = wp.array([float(step + 1) * 10] * n, dtype=wp.float32, device=device)
            vel = wp.zeros(n, dtype=wp.float32, device=device)
            delay.update_state(tgt, vel, None, indices, indices, state_0, state_1)
            state_0, state_1 = state_1, state_0

        pushes_before = state_0.num_pushes.numpy().copy()
        self.assertTrue(all(p > 0 for p in pushes_before), "all DOFs should have data")

        mask = wp.array([False, True, False, True], dtype=wp.bool, device=device)
        state_0.reset(mask)

        pushes_after = state_0.num_pushes.numpy()
        self.assertEqual(pushes_after[0], pushes_before[0], "DOF 0 should be untouched")
        self.assertEqual(pushes_after[1], 0, "DOF 1 should be reset")
        self.assertEqual(pushes_after[2], pushes_before[2], "DOF 2 should be untouched")
        self.assertEqual(pushes_after[3], 0, "DOF 3 should be reset")

        buf_pos = state_0.buffer_pos.numpy()
        for row in range(max_delay):
            self.assertEqual(buf_pos[row, 1], 0.0, f"buffer_pos[{row}, 1] should be zeroed")
            self.assertEqual(buf_pos[row, 3], 0.0, f"buffer_pos[{row}, 3] should be zeroed")
            self.assertNotEqual(buf_pos[row, 0], 0.0, f"buffer_pos[{row}, 0] should be preserved")

    def test_delay_full_reset(self):
        """Full reset (mask=None) zeros everything and resets write_idx."""
        n, max_delay = 2, 3
        device = wp.get_device()
        delays = wp.array([max_delay] * n, dtype=wp.int32, device=device)
        delay = CommandInterfaceDelay(delay_steps=delays, max_delay=max_delay)
        delay.finalize(device, n)

        state = delay.state(n, device)
        indices = wp.array(list(range(n)), dtype=wp.uint32, device=device)
        state_tmp = delay.state(n, device)

        for step in range(4):
            tgt = wp.array([float(step + 1)] * n, dtype=wp.float32, device=device)
            vel = wp.zeros(n, dtype=wp.float32, device=device)
            delay.update_state(tgt, vel, None, indices, indices, state, state_tmp)
            state, state_tmp = state_tmp, state

        self.assertTrue(any(p > 0 for p in state.num_pushes.numpy()))

        state.reset()

        np.testing.assert_array_equal(state.num_pushes.numpy(), [0] * n)
        np.testing.assert_array_equal(state.buffer_pos.numpy(), np.zeros((max_delay, n)))
        np.testing.assert_array_equal(state.buffer_vel.numpy(), np.zeros((max_delay, n)))
        np.testing.assert_array_equal(state.buffer_act.numpy(), np.zeros((max_delay, n)))
        self.assertEqual(state.write_idx.numpy()[0], max_delay - 1)

    def test_pid_masked_reset(self):
        """PID integral accumulator: masked reset zeros selected DOFs only."""
        n = 3
        device = wp.get_device()

        def _f(vals: Sequence[float]) -> wp.array[float]:
            return wp.array(vals, dtype=wp.float32, device=device)

        indices = wp.array(list(range(n)), dtype=wp.uint32, device=device)
        ctrl = ActuatorControlPID(
            kp=_f([50.0] * n),
            ki=_f([10.0] * n),
            kd=_f([5.0] * n),
            integral_max=_f([math.inf] * n),
            bias=_f([0.0] * n),
        )
        ctrl.finalize(device, n)

        state_0 = ctrl.state(n, device)
        state_1 = ctrl.state(n, device)

        for _ in range(3):
            forces = wp.zeros(n, dtype=wp.float32, device=device)
            ctrl.compute(
                positions=_f([0.0] * n),
                velocities=_f([0.0] * n),
                target_pos=_f([1.0] * n),
                target_vel=_f([0.0] * n),
                feedforward=None,
                pos_indices=indices,
                vel_indices=indices,
                target_pos_indices=indices,
                target_vel_indices=indices,
                output=forces,
                state=state_0,
                dt=0.01,
                device=device,
            )
            ctrl.update_state(state_0, state_1)
            state_0, state_1 = state_1, state_0

        integral_before = state_0.integral.numpy().copy()
        self.assertTrue(all(v > 0 for v in integral_before), "integrals should have accumulated")

        mask = wp.array([True, False, True], dtype=wp.bool, device=device)
        with patch("newton._src.actuators.controls.control_pid.wp.launch", wraps=wp.launch) as launch:
            state_0.reset(mask)

        launch.assert_called_once()
        self.assertEqual(launch.call_args.kwargs["device"], state_0.integral.device)

        integral_after = state_0.integral.numpy()
        self.assertAlmostEqual(integral_after[0], 0.0, places=6, msg="DOF 0 should be reset")
        self.assertAlmostEqual(integral_after[1], integral_before[1], places=6, msg="DOF 1 should be untouched")
        self.assertAlmostEqual(integral_after[2], 0.0, places=6, msg="DOF 2 should be reset")

    def test_pid_masked_reset_rejects_invalid_mask(self):
        state = ActuatorControlPID.State(integral=wp.zeros(3, dtype=wp.float32, device="cpu"))

        with self.assertRaisesRegex(ValueError, "one-dimensional Boolean array"):
            state.reset(wp.zeros(3, dtype=wp.int32, device="cpu"))
        with self.assertRaisesRegex(ValueError, "one-dimensional Boolean array"):
            state.reset(wp.zeros((1, 3), dtype=wp.bool, device="cpu"))
        with self.assertRaisesRegex(ValueError, r"mask length \(2\) must match integral length \(3\)"):
            state.reset(wp.zeros(2, dtype=wp.bool, device="cpu"))

    @unittest.skipUnless(wp.get_cuda_device_count() > 0, "CUDA device required")
    def test_pid_masked_reset_rejects_wrong_device(self):
        state = ActuatorControlPID.State(integral=wp.zeros(3, dtype=wp.float32, device="cuda:0"))
        mask = wp.zeros(3, dtype=wp.bool, device="cpu")

        with self.assertRaisesRegex(ValueError, "mask device .* must match integral device"):
            state.reset(mask)

    def test_actuator_composed_reset(self):
        """Actuator.State.reset delegates to both delay and drive sub-states."""
        num_envs = 2
        device = wp.get_device()

        template = newton.ModelBuilder()
        link = template.add_link()
        joint = template.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        template.add_articulation([joint])
        dof = template.joint_qd_start[joint]
        template.add_actuator(
            ActuatorControlPID,
            index=dof,
            kp=50.0,
            ki=10.0,
            kd=5.0,
            command_interface=(CommandInterfaceDelay, {"delay_steps": 2}),
        )

        builder = newton.ModelBuilder()
        builder.replicate(template, num_envs)
        model = builder.finalize()

        actuator = model.actuators[0]
        n = actuator.num_actuators
        self.assertEqual(n, num_envs)

        state = model.state()
        state_0 = actuator.state()
        state_1 = actuator.state()
        dofs = actuator.indices.numpy().tolist()

        control = model.control()
        for _step in range(3):
            _write_dof_values(model, control.joint_target_q, dofs, [10.0] * n)
            control.joint_f.zero_()
            actuator.step(state, control, state_0, state_1, 0.01)
            state_0, state_1 = state_1, state_0

        self.assertTrue(all(p > 0 for p in _delay_state_of(state_0).num_pushes.numpy()))
        self.assertTrue(all(v > 0 for v in state_0.control_state.integral.numpy()))

        mask = wp.array([True, False], dtype=wp.bool, device=device)
        state_0.reset(mask)

        self.assertEqual(_delay_state_of(state_0).num_pushes.numpy()[0], 0, "env 0 delay should be reset")
        self.assertGreater(_delay_state_of(state_0).num_pushes.numpy()[1], 0, "env 1 delay should be untouched")
        self.assertAlmostEqual(
            state_0.control_state.integral.numpy()[0], 0.0, places=6, msg="env 0 integral should be reset"
        )
        self.assertGreater(state_0.control_state.integral.numpy()[1], 0.0, msg="env 1 integral should be untouched")


# ---------------------------------------------------------------------------
# 10. CUDA graph capture — end-to-end with Newton solver + delayed actuator
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    wp.get_device().is_cuda and wp.is_mempool_enabled(wp.get_device()),
    "CUDA graph capture requires CUDA device with memory pools",
)
@requires(*MUJOCO_MODULES)
class TestDelayGraphCapture(unittest.TestCase):
    """Verify delayed actuator is graph-safe with device-side write_idx.

    Captures N actuator + K physics substeps as a CUDA graph and replays
    with varying targets. With N even and N % buf_depth != 0, the test
    confirms graph replay matches eager execution — proving the write
    pointer advances correctly on-device during replay.
    """

    def test_delay_graph_n_not_multiple_matches_eager(self):
        """N=2, buf_depth=5: graph matches eager across multiple cycles.

        This configuration (N < buf_depth, N % buf_depth != 0) previously
        failed when write_idx was a host-side scalar baked into the graph.
        With device-side write_idx the kernel advances the pointer on-GPU,
        making graph replay correct for any even N.
        """
        max_delay = 5
        N = 2  # 2 % 5 != 0, N < buf_depth, N is even
        K = 2
        dt = 0.02
        warmup_target = 0.0
        cycle_targets = [2.0, -3.0, 5.0, -1.0]

        # Build a single-DOF revolute pendulum with delayed PD actuator
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.density = 1000.0
        link = builder.add_link()
        joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        builder.add_shape_sphere(body=link, radius=0.1)
        builder.add_articulation([joint])
        dof = builder.joint_qd_start[joint]
        builder.add_actuator(
            ActuatorControlPD,
            index=dof,
            kp=200.0,
            kd=10.0,
            command_interface=(CommandInterfaceDelay, {"delay_steps": max_delay}),
            clamping=[(ClampingMaxEffort, {"max_effort": 500.0})],
        )
        model = builder.finalize()
        device = model.device
        ndof = model.joint_coord_count

        def _setup():
            solver = newton.solvers.SolverMuJoCo(model, iterations=4, ls_iterations=4)
            s0 = model.state()
            s1 = model.state()
            ctrl = model.control()
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            act = model.actuators[0]
            act_a, act_b = act.state(), act.state()
            return solver, s0, s1, ctrl, act, act_a, act_b

        def _loop(
            solver: newton.solvers.SolverMuJoCo,
            s0: newton.State,
            s1: newton.State,
            ctrl: newton.Control,
            act: Actuator,
            act_a: Actuator.State,
            act_b: Actuator.State,
            n: int,
        ) -> tuple[newton.State, newton.State, Actuator.State, Actuator.State]:
            sub_dt = dt / K
            for _ in range(n):
                ctrl.joint_f.zero_()
                act.step(s0, ctrl, act_a, act_b, dt=dt)
                act_a, act_b = act_b, act_a
                for _ in range(K):
                    s0.clear_forces()
                    solver.step(s0, s1, ctrl, None, sub_dt)
                    s0, s1 = s1, s0
            return s0, s1, act_a, act_b

        # --- Eager ---
        solver, s0, s1, ctrl, act, act_a, act_b = _setup()
        wp.copy(ctrl.joint_target_q, wp.full(ndof, warmup_target, dtype=wp.float32, device=device))
        s0, s1, act_a, act_b = _loop(solver, s0, s1, ctrl, act, act_a, act_b, max_delay)
        eager_results = []
        for tgt in cycle_targets:
            wp.copy(ctrl.joint_target_q, wp.full(ndof, tgt, dtype=wp.float32, device=device))
            s0, s1, act_a, act_b = _loop(solver, s0, s1, ctrl, act, act_a, act_b, N)
            eager_results.append(s0.joint_q.numpy().copy())

        # --- Graph ---
        solver_g, s0_g, s1_g, ctrl_g, act_g, act_a_g, act_b_g = _setup()
        wp.copy(ctrl_g.joint_target_q, wp.full(ndof, warmup_target, dtype=wp.float32, device=device))
        s0_g, s1_g, act_a_g, act_b_g = _loop(solver_g, s0_g, s1_g, ctrl_g, act_g, act_a_g, act_b_g, max_delay)
        sub_dt = dt / K
        with wp.ScopedCapture(device=device) as capture:
            for _ in range(N):
                ctrl_g.joint_f.zero_()
                act_g.step(s0_g, ctrl_g, act_a_g, act_b_g, dt=dt)
                act_a_g, act_b_g = act_b_g, act_a_g
                for _ in range(K):
                    s0_g.clear_forces()
                    solver_g.step(s0_g, s1_g, ctrl_g, None, sub_dt)
                    s0_g, s1_g = s1_g, s0_g
        graph = capture.graph

        graph_results = []
        for tgt in cycle_targets:
            wp.copy(ctrl_g.joint_target_q, wp.full(ndof, tgt, dtype=wp.float32, device=device))
            wp.capture_launch(graph)
            graph_results.append(s0_g.joint_q.numpy().copy())

        for ci in range(len(cycle_targets)):
            np.testing.assert_allclose(
                graph_results[ci],
                eager_results[ci],
                rtol=1e-4,
                err_msg=f"Cycle {ci}: graph should match eager with device-side write_idx",
            )


class TestActuatorStateAssign(unittest.TestCase):
    """Cover the :meth:`Actuator.State.assign` copy contract."""

    def test_assign_copies_built_in_state(self):
        """Copy every array in the built-in delay and PID drive state."""
        device = wp.get_device()
        builder = newton.ModelBuilder()
        link = builder.add_link()
        joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z)
        builder.add_articulation([joint])
        builder.add_actuator(
            ActuatorControlPID,
            index=builder.joint_qd_start[joint],
            kp=0.0,
            ki=1.0,
            kd=0.0,
            command_interface=(CommandInterfaceDelay, {"delay_steps": 2}),
        )
        actuator = builder.finalize(device=device).actuators[0]
        current, advanced = actuator.state(), actuator.state()

        delay_fields = ("buffer_pos", "buffer_vel", "buffer_act", "num_pushes", "write_idx")
        for value, name in enumerate(delay_fields, start=1):
            getattr(_delay_state_of(advanced), name).fill_(value)
        advanced.control_state.integral.fill_(6.0)

        current.assign(advanced)

        for value, name in enumerate(delay_fields, start=1):
            with self.subTest(name=name):
                np.testing.assert_array_equal(getattr(_delay_state_of(current), name).numpy(), value)
        np.testing.assert_array_equal(current.control_state.integral.numpy(), 6.0)

    def test_assign_delegates_to_custom_control_state(self):
        """Delegate nested and slotted storage to the custom drive state."""

        class _CustomState(ActuatorControlBase.State):
            __slots__ = ("nested",)

            def __init__(self, num_actuators: int, device: wp.Device):
                self.nested = types.SimpleNamespace(value=wp.zeros(num_actuators, dtype=wp.float32, device=device))

            def assign(self, other: ActuatorControlBase.State) -> None:
                self.nested.value.assign(other.nested.value)

        device = wp.get_device()
        current, advanced = _CustomState(1, device), _CustomState(1, device)
        advanced.nested.value.fill_(1.0)

        Actuator.State(control_state=current).assign(Actuator.State(control_state=advanced))

        self.assertEqual(current.nested.value.numpy()[0], 1.0)
        self.assertIsNot(current.nested, advanced.nested)

    def test_assign_copies_slotted_dataclass_state(self):
        """Copy a custom slotted dataclass through the default implementation."""

        @dataclass(slots=True)
        class _CustomState(ActuatorControlBase.State):
            value: wp.array | None = None

        device = wp.get_device()
        current = _CustomState(wp.zeros(1, dtype=wp.float32, device=device))
        advanced = _CustomState(wp.ones(1, dtype=wp.float32, device=device))
        destination = current.value

        Actuator.State(control_state=current).assign(Actuator.State(control_state=advanced))

        self.assertIs(current.value, destination)
        self.assertEqual(current.value.numpy()[0], 1.0)

    def test_assign_copies_neural_warp_state_in_place(self):
        """Copy neural Warp arrays while preserving destination storage."""
        device = wp.get_device()
        cases = (
            (
                ActuatorControlNeuralMLP.State(
                    pos_error_history=wp.zeros((2, 1), dtype=wp.float32, device=device),
                    vel_history=wp.zeros((2, 1), dtype=wp.float32, device=device),
                ),
                ActuatorControlNeuralMLP.State(
                    pos_error_history=wp.ones((2, 1), dtype=wp.float32, device=device),
                    vel_history=wp.ones((2, 1), dtype=wp.float32, device=device),
                ),
                ("pos_error_history", "vel_history"),
            ),
            (
                ActuatorControlNeuralLSTM.State(
                    hidden=wp.zeros((1, 1, 2), dtype=wp.float32, device=device),
                    cell=wp.zeros((1, 1, 2), dtype=wp.float32, device=device),
                ),
                ActuatorControlNeuralLSTM.State(
                    hidden=wp.ones((1, 1, 2), dtype=wp.float32, device=device),
                    cell=wp.ones((1, 1, 2), dtype=wp.float32, device=device),
                ),
                ("hidden", "cell"),
            ),
        )

        for current, advanced, fields in cases:
            destinations = {name: getattr(current, name) for name in fields}
            Actuator.State(control_state=current).assign(Actuator.State(control_state=advanced))
            for name in fields:
                destination = destinations[name]
                self.assertIs(getattr(current, name), destination)
                np.testing.assert_array_equal(destination.numpy(), 1.0)

    def test_assign_rejects_undecorated_custom_control_state(self):
        """Reject an undeclared custom state rather than silently skipping it."""

        class _CustomState(ActuatorControlBase.State):
            def __init__(self, device: wp.Device):
                self.value = wp.zeros(1, dtype=wp.float32, device=device)

        current = _CustomState(wp.get_device())
        advanced = _CustomState(wp.get_device())
        with self.assertRaisesRegex(NotImplementedError, "decorated with @dataclass or implement assign"):
            Actuator.State(control_state=current).assign(Actuator.State(control_state=advanced))

    def test_assign_rejects_undeclared_attribute(self):
        """Reject an attribute present on only one otherwise compatible state."""

        @dataclass
        class _CustomState(ActuatorControlBase.State):
            value: wp.array | None = None

        device = wp.get_device()
        current = _CustomState(wp.zeros(1, dtype=wp.float32, device=device))
        advanced = _CustomState(wp.ones(1, dtype=wp.float32, device=device))
        current.extra = None

        with self.assertRaisesRegex(ValueError, "undeclared state attributes: extra"):
            Actuator.State(control_state=current).assign(Actuator.State(control_state=advanced))

    @requires("torch")
    def test_assign_copies_torch_state_without_aliasing(self):
        """Copy Torch-backed drive state without aliasing the source tensors."""
        with _torch.inference_mode():
            current = ActuatorControlNeuralLSTM.State(hidden=_torch.zeros((1, 1, 1)), cell=_torch.zeros((1, 1, 1)))
            advanced = ActuatorControlNeuralLSTM.State(hidden=_torch.ones((1, 1, 1)), cell=_torch.ones((1, 1, 1)))

        Actuator.State(control_state=current).assign(Actuator.State(control_state=advanced))

        self.assertIsNot(current.hidden, advanced.hidden)
        self.assertIsNot(current.cell, advanced.cell)
        with _torch.inference_mode():
            advanced.hidden.zero_()
            advanced.cell.zero_()
        self.assertEqual(current.hidden.item(), 1.0)
        self.assertEqual(current.cell.item(), 1.0)

    def test_assign_rejects_mismatched_components(self):
        """Raise rather than silently skip when only one state holds a component."""
        state = ActuatorControlPID.State(integral=wp.zeros(1, dtype=wp.float32, device=wp.get_device()))
        with self.assertRaisesRegex(ValueError, "control_state"):
            Actuator.State(control_state=state).assign(Actuator.State())


@unittest.skipUnless(
    wp.get_device().is_cuda and wp.is_mempool_enabled(wp.get_device()),
    "CUDA graph capture requires CUDA device with memory pools",
)
class TestActuatorControlStateGraphCapture(unittest.TestCase):
    """Drive state must advance per replay, not only for an even captured step count.

    A PID with only ``ki`` set, held at a constant position error by a model no
    solver moves, accumulates exactly ``ki * error * dt`` per actuator step
    however the loop is chunked.  A graph cannot re-point its state buffers
    between replays, so an odd-length captured region needs either a boundary
    :meth:`Actuator.State.assign` or a second graph of the opposite parity.
    """

    DT = 0.01
    KI = 1.0
    TARGET = 1.0
    STEPS = 12

    def _integral_after_all_steps(self, implicit: bool, steps_per_graph: int | None, parity_graphs: bool) -> float:
        """Run :attr:`STEPS` actuator steps and return the resulting PID integral.

        Args:
            implicit: Solve the control law implicitly instead of explicitly.
                Both effort modes advance the integral through the same state.
            steps_per_graph: Steps per captured region, or ``None`` to run eagerly.
            parity_graphs: Capture one graph per state-buffer orientation and
                alternate them, instead of assigning at the region boundary.
        """
        device = wp.get_device()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        # Mass and inertia only matter to the implicit response.
        body = builder.add_link(com=wp.vec3(0.5, 0.0, 0.0), inertia=_POINT_MASS_INERTIA, mass=1.0)
        joint = builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z)
        builder.add_articulation([joint])
        builder.add_actuator(ActuatorControlPID, index=builder.joint_qd_start[joint], kp=0.0, ki=self.KI, kd=0.0)
        model = builder.finalize(device=device)

        actuator = model.actuators[0]
        response = JointSpaceResponse(model) if implicit else None
        if response is not None:
            actuator.set_effort_mode_implicit(response=response)
        state, control = model.state(), model.control()
        control.joint_target_q.fill_(self.TARGET)  # joint_q stays 0, so the error is constant
        s0, s1 = actuator.state(), actuator.state()

        def run(s0, s1, steps, boundary_assign=False):
            """Step the actuator, swapping state as the documented loop does."""
            for i in range(steps):
                control.joint_f.zero_()
                if response is not None:
                    response.refresh(state)
                actuator.step(state, control, s0, s1, dt=self.DT)
                if boundary_assign and steps % 2 == 1 and i == steps - 1:
                    s0.assign(s1)  # keeps a single odd-length graph correct
                else:
                    s0, s1 = s1, s0
            return s0, s1

        if steps_per_graph is None:
            s0, s1 = run(s0, s1, self.STEPS)
        else:
            # Module loading and lazy allocation have to happen before a capture.
            s0, s1 = run(s0, s1, 1)
            s0.control_state.integral.zero_()
            s1.control_state.integral.zero_()
            graphs = {}
            for _ in range(self.STEPS // steps_per_graph):
                # Keying on the current buffer builds one graph per orientation.
                key = id(s0) if parity_graphs else None
                if key not in graphs:
                    with wp.ScopedCapture(device) as capture:
                        after = run(s0, s1, steps_per_graph, boundary_assign=not parity_graphs)
                    graphs[key] = (capture.graph, after)
                graph, (s0, s1) = graphs[key]
                wp.capture_launch(graph)
            self.assertLessEqual(len(graphs), 2, msg="alternating parity needs at most two graphs")
        return float(s0.control_state.integral.numpy()[0])

    def test_pid_integral_advances_per_replay_boundary_assign(self):
        """Assign at an odd-length region's boundary and match the eager integral."""
        expected = self.KI * self.TARGET * self.DT * self.STEPS
        for implicit in (False, True):
            for steps_per_graph in (None, 1, 2, 3):
                with self.subTest(implicit=implicit, steps_per_graph=steps_per_graph):
                    got = self._integral_after_all_steps(implicit, steps_per_graph, parity_graphs=False)
                    self.assertAlmostEqual(got, expected, places=6)

    def test_pid_integral_advances_per_replay_parity_graphs(self):
        """Alternate one graph per buffer orientation and match the eager integral."""
        expected = self.KI * self.TARGET * self.DT * self.STEPS
        for steps_per_graph in (1, 2, 3):
            with self.subTest(steps_per_graph=steps_per_graph):
                got = self._integral_after_all_steps(False, steps_per_graph, parity_graphs=True)
                self.assertAlmostEqual(got, expected, places=6)


# ---------------------------------------------------------------------------
# 11. Neural drive via USD parsing (parse_actuator_prim)
# ---------------------------------------------------------------------------


@requires("pxr.Usd")
class TestNeuralActuatorUsdParsing(unittest.TestCase):
    """Verify ``parse_actuator_prim`` correctly handles neural drive
    prims with asset-typed ``newton:modelPath`` attributes.

    This exercises the full USD parsing path — the same path that
    ``ModelBuilder.add_usd`` uses — rather than constructing drives
    directly from a file path.
    """

    def setUp(self):
        self._tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _make_mlp_checkpoint(self, metadata: dict | None = None) -> str:
        """Create a minimal ONNX MLP checkpoint with optional metadata."""
        path = os.path.join(self._tmp_dir, "mlp.onnx")
        weights = np.zeros((1, 2), dtype=np.float32)
        bias = np.ones((1,), dtype=np.float32)
        _build_mlp_onnx(path, weights, bias, metadata)
        return path

    def _make_lstm_checkpoint(self, metadata: dict | None = None) -> str:
        """Create a minimal ONNX LSTM checkpoint with optional metadata."""
        path = os.path.join(self._tmp_dir, "lstm.onnx")
        _build_lstm_onnx(path, hidden_size=8, num_layers=1, metadata=metadata)
        return path

    def _build_neural_stage(self, model_path: str) -> "Usd.Stage":
        """Create a minimal USD stage with a neural actuator prim.

        The stage has a two-link articulation with a single revolute
        joint and a ``NewtonActuator`` prim with ``NewtonNeuralControlAPI``
        applied, referencing *model_path* via the ``newton:modelPath``
        asset attribute.
        """
        from pxr import Sdf

        stage = Usd.Stage.CreateInMemory()
        world = stage.DefinePrim("/World", "Xform")
        stage.SetDefaultPrim(world)

        stage.DefinePrim("/World/PhysicsScene", "PhysicsScene")

        robot = stage.DefinePrim("/World/Robot", "Xform")
        schemas = Sdf.TokenListOp()
        schemas.prependedItems = ["PhysicsArticulationRootAPI"]
        robot.SetMetadata("apiSchemas", schemas)

        base = stage.DefinePrim("/World/Robot/Base", "Xform")
        base_schemas = Sdf.TokenListOp()
        base_schemas.prependedItems = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        base.SetMetadata("apiSchemas", base_schemas)
        base.CreateAttribute("physics:mass", Sdf.ValueTypeNames.Float).Set(1.0)
        base.CreateAttribute("physics:kinematicEnabled", Sdf.ValueTypeNames.Bool).Set(True)

        link1 = stage.DefinePrim("/World/Robot/Link1", "Xform")
        link1_schemas = Sdf.TokenListOp()
        link1_schemas.prependedItems = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        link1.SetMetadata("apiSchemas", link1_schemas)
        link1.CreateAttribute("physics:mass", Sdf.ValueTypeNames.Float).Set(0.5)

        joint = stage.DefinePrim("/World/Robot/Joint1", "PhysicsRevoluteJoint")
        joint_schemas = Sdf.TokenListOp()
        joint_schemas.prependedItems = ["PhysicsDriveAPI:angular"]
        joint.SetMetadata("apiSchemas", joint_schemas)
        joint.CreateRelationship("physics:body0").SetTargets([Sdf.Path("/World/Robot/Base")])
        joint.CreateRelationship("physics:body1").SetTargets([Sdf.Path("/World/Robot/Link1")])
        joint.CreateAttribute("physics:axis", Sdf.ValueTypeNames.Token).Set("Z")

        act_prim = stage.DefinePrim("/World/Robot/NeuralActuator", "NewtonActuator")
        act_schemas = Sdf.TokenListOp()
        act_schemas.prependedItems = ["NewtonNeuralControlAPI", "NewtonEffortSpeedClampingAPI"]
        act_prim.SetMetadata("apiSchemas", act_schemas)
        act_prim.CreateRelationship("newton:targets").SetTargets([Sdf.Path("/World/Robot/Joint1")])
        act_prim.CreateAttribute("newton:modelPath", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(model_path))
        act_prim.CreateAttribute("newton:saturationEffort", Sdf.ValueTypeNames.Float).Set(100.0)
        act_prim.CreateAttribute("newton:velocityLimit", Sdf.ValueTypeNames.Float).Set(20.0)
        act_prim.CreateAttribute("newton:maxMotorEffort", Sdf.ValueTypeNames.Float).Set(200.0)

        return stage

    @requires("onnx")
    def test_parse_mlp_from_usd(self):
        """parse_actuator_prim resolves Sdf.AssetPath for MLP checkpoint."""
        model_path = self._make_mlp_checkpoint(metadata={"model_type": "mlp"})
        stage = self._build_neural_stage(model_path)
        prim = stage.GetPrimAtPath("/World/Robot/NeuralActuator")

        parsed = parse_actuator_prim(prim)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.control_class, ActuatorControlNeuralMLP)
        self.assertEqual(parsed.control_kwargs["model_path"], model_path)
        self.assertEqual(parsed.target_path, "/World/Robot/Joint1")

        self.assertEqual(len(parsed.component_specs), 1)
        cls, kwargs = parsed.component_specs[0]
        self.assertEqual(cls, ClampingEffortSpeed)
        self.assertAlmostEqual(kwargs["saturation_effort"], 100.0)

    @requires("onnx")
    def test_parse_lstm_from_usd(self):
        """parse_actuator_prim resolves Sdf.AssetPath for LSTM checkpoint."""
        model_path = self._make_lstm_checkpoint(metadata={"model_type": "lstm"})
        stage = self._build_neural_stage(model_path)
        prim = stage.GetPrimAtPath("/World/Robot/NeuralActuator")

        parsed = parse_actuator_prim(prim)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.control_class, ActuatorControlNeuralLSTM)
        self.assertEqual(parsed.control_kwargs["model_path"], model_path)

    def test_usd_torch_checkpoint_requires_opt_in(self):
        """Require a valid model path and trust before importing a Torch checkpoint."""
        from pxr import Sdf

        model_path = os.path.join(self._tmp_dir, "mlp.pt2")
        with zipfile.ZipFile(model_path, "w") as archive:
            archive.writestr("archive/archive_format", "pt2")
            archive.writestr("archive/extra/metadata.json", json.dumps({"model_type": "mlp"}))

        stage_path = os.path.join(self._tmp_dir, "robot.usda")
        stage = self._build_neural_stage("mlp.pt2")
        stage.GetRootLayer().Export(stage_path)

        with self.assertRaisesRegex(ValueError, "allow_unsafe_torch_checkpoints"):
            newton.ModelBuilder().add_usd(stage_path)

        builder = newton.ModelBuilder()
        with self.assertWarnsRegex(NewtonDeprecationWarning, "allow_unsafe_torch_checkpoints") as cm:
            result = builder.add_usd(stage_path, allow_unsafe_torch_checkpoints=True)
        self.assertEqual(cm.filename, __file__)
        self.assertEqual(result["actuator_count"], 1)
        self.assertEqual(next(iter(builder._actuator_entries.values())).drive_shared_kwargs["model_path"], model_path)

        prim = stage.GetPrimAtPath("/World/Robot/NeuralActuator")
        prim.GetAttribute("newton:modelPath").Set(Sdf.AssetPath(""))
        message = (
            "Actuator prim '/World/Robot/NeuralActuator': "
            "NewtonNeuralControlAPI requires a non-empty newton:modelPath attribute"
        )
        with self.assertWarnsRegex(NewtonDeprecationWarning, "allow_unsafe_torch_checkpoints") as cm:
            with self.assertRaisesRegex(ValueError, message):
                parse_actuator_prim(prim, allow_unsafe_torch_checkpoints=True)
        self.assertEqual(cm.filename, __file__)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "allow_unsafe_torch_checkpoints", NewtonDeprecationWarning)
            for allow_unsafe in (False, True):
                with self.subTest(allow_unsafe_torch_checkpoints=allow_unsafe):
                    with self.assertRaisesRegex(ValueError, message):
                        parse_actuator_prim(prim, allow_unsafe_torch_checkpoints=allow_unsafe)
                    with self.assertRaisesRegex(ValueError, message):
                        newton.ModelBuilder().add_usd(stage, allow_unsafe_torch_checkpoints=allow_unsafe)


# ---------------------------------------------------------------------------
# 12. target_pos_indices separation from pos_indices
# ---------------------------------------------------------------------------


class TestTargetPosIndicesSeparation(unittest.TestCase):
    """Actuator must read joint_target_q via target_pos_indices, not pos_indices."""

    def test_target_pos_read_from_custom_index(self):
        """Read a custom target buffer through its explicit index mapping."""
        device = wp.get_device()

        def _a(vals: Sequence[float], dtype: type = wp.float32) -> wp.array[Any]:
            return wp.array(vals, dtype=dtype, device=device)

        kp = 100.0
        actual_pos = 0.5
        correct_target = 2.0
        sentinel = 99.0  # placed at coord index 3 to catch wrong index usage

        indices = _a([1], dtype=wp.uint32)  # DOF index 1
        pos_indices = _a([3], dtype=wp.uint32)  # coord index 3 (joint_q layout)
        target_pos_indices = _a([1], dtype=wp.uint32)  # index 1 in a custom target buffer

        ctrl = ActuatorControlPD(kp=_a([kp]), kd=_a([0.0]), bias=_a([0.0]))
        actuator = Actuator(
            indices=indices,
            control=ctrl,
            pos_indices=pos_indices,
            target_pos_indices=target_pos_indices,
        )

        # joint_q is coord-shaped; actual position at coord index 3
        joint_q = _a([0.0, 0.0, 0.0, actual_pos])
        joint_qd = _a([0.0, 0.0])
        # joint_target_q padded to size 4 so both index 1 (correct) and
        # index 3 (sentinel) are reachable — lets us distinguish the two code paths
        joint_target_q = _a([0.0, correct_target, 0.0, sentinel])
        joint_target_qd = _a([0.0, 0.0, 0.0, 0.0])
        joint_f = wp.zeros(4, dtype=wp.float32, device=device)

        sim_state = types.SimpleNamespace(joint_q=joint_q, joint_qd=joint_qd)
        sim_control = types.SimpleNamespace(
            joint_target_q=joint_target_q,
            joint_target_qd=joint_target_qd,
            joint_act=None,
            joint_f=joint_f,
        )

        actuator.step(sim_state, sim_control, None, None, dt=0.01)

        expected = kp * (correct_target - actual_pos)  # 150.0
        wrong = kp * (sentinel - actual_pos)  # 9850.0
        got = joint_f.numpy()[1]
        self.assertAlmostEqual(
            got,
            expected,
            places=3,
            msg=(
                f"Force should be {expected} (target_pos_indices path); "
                f"got {got}. If {wrong}, pos_indices was wrongly used for target lookup."
            ),
        )


class TestControlTargetAttrDefaults(unittest.TestCase):
    """``control_target_pos_attr`` / ``control_target_vel_attr`` accept ``None``.

    Explicit ``None`` must select the canonical target attribute names
    instead of reaching ``getattr()`` with a non-string.
    """

    def _actuator(self, **kwargs):
        device = wp.get_device()
        indices = wp.array([0], dtype=wp.uint32, device=device)
        drive = ActuatorControlPD(
            kp=wp.array([10.0], dtype=wp.float32, device=device),
            kd=wp.array([0.0], dtype=wp.float32, device=device),
        )
        return Actuator(indices=indices, control=drive, **kwargs)

    def test_omitted_attrs_default_to_canonical_names(self):
        """Verify omitted attributes select canonical names."""
        actuator = self._actuator()
        self.assertEqual(actuator.control_target_pos_attr, "joint_target_q")
        self.assertEqual(actuator.control_target_vel_attr, "joint_target_qd")

    def test_explicit_none_normalizes_to_canonical_names(self):
        """Verify explicit None normalizes to canonical names."""
        actuator = self._actuator(control_target_pos_attr=None, control_target_vel_attr=None)
        self.assertEqual(actuator.control_target_pos_attr, "joint_target_q")
        self.assertEqual(actuator.control_target_vel_attr, "joint_target_qd")

    def test_explicit_none_still_steps(self):
        """Verify stepping succeeds after passing explicit None."""
        device = wp.get_device()
        actuator = self._actuator(control_target_pos_attr=None, control_target_vel_attr=None)

        def _a(vals: Sequence[float]) -> wp.array[float]:
            return wp.array(vals, dtype=wp.float32, device=device)

        sim_state = types.SimpleNamespace(joint_q=_a([0.0]), joint_qd=_a([0.0]))
        sim_control = types.SimpleNamespace(
            joint_target_q=_a([1.0]),
            joint_target_qd=_a([0.0]),
            joint_act=None,
            joint_f=wp.zeros(1, dtype=wp.float32, device=device),
        )
        actuator.step(sim_state, sim_control, dt=0.01)
        # kp * (target - pos) = 10 * (1.0 - 0.0)
        self.assertAlmostEqual(float(sim_control.joint_f.numpy()[0]), 10.0, places=4)

    def test_custom_attr_names_are_preserved(self):
        """Verify caller-supplied attribute names remain unchanged."""
        actuator = self._actuator(control_target_pos_attr="my_pos", control_target_vel_attr="my_vel")
        self.assertEqual(actuator.control_target_pos_attr, "my_pos")
        self.assertEqual(actuator.control_target_vel_attr, "my_vel")


if __name__ == "__main__":
    unittest.main()
