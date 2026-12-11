# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import keyword
import math
import os
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, ClassVar

import numpy as np
import warp as wp

from ...utils.onnx import require_onnx
from ..space import OutputSpace
from ..utils import load_metadata
from ._linearization import (
    IMPLICIT_JACOBIAN_MARGIN,
    _assemble_linear_params_kernel,
    _gather_slot_state_kernel,
    _linear_force,
)
from .base import ActuatorControlBase

_FEATURE_POSITION = 0
_FEATURE_TARGET_POSITION = 1
_FEATURE_POSITION_ERROR = 2
_FEATURE_VELOCITY = 3
_FEATURE_TARGET_VELOCITY = 4
_FEATURE_VELOCITY_ERROR = 5
_FEATURE_CUSTOM_INPUT = 6
_INPUT_FEATURE_CODES = {
    "position": _FEATURE_POSITION,
    "target_position": _FEATURE_TARGET_POSITION,
    "position_error": _FEATURE_POSITION_ERROR,
    "velocity": _FEATURE_VELOCITY,
    "target_velocity": _FEATURE_TARGET_VELOCITY,
    "velocity_error": _FEATURE_VELOCITY_ERROR,
}


@wp.kernel
def _compute_inputs_kernel(
    positions: wp.array[float],
    velocities: wp.array[float],
    target_pos: wp.array[float],
    target_vel: wp.array[float],
    custom_input: wp.array[float],
    pos_indices: wp.array[wp.uint32],
    vel_indices: wp.array[wp.uint32],
    target_pos_indices: wp.array[wp.uint32],
    target_vel_indices: wp.array[wp.uint32],
    feature_codes: wp.array[wp.int32],
    means: wp.array[float],
    stds: wp.array[float],
    output: wp.array2d[float],
):
    i, column = wp.tid()
    position = positions[pos_indices[i]]
    velocity = velocities[vel_indices[i]]
    feature = feature_codes[column]
    value = 0.0
    if feature == _FEATURE_POSITION:
        value = position
    elif feature == _FEATURE_TARGET_POSITION:
        value = target_pos[target_pos_indices[i]]
    elif feature == _FEATURE_POSITION_ERROR:
        value = target_pos[target_pos_indices[i]] - position
    elif feature == _FEATURE_VELOCITY:
        value = velocity
    elif feature == _FEATURE_TARGET_VELOCITY:
        value = target_vel[target_vel_indices[i]]
    elif feature == _FEATURE_VELOCITY_ERROR:
        value = target_vel[target_vel_indices[i]] - velocity
    elif feature == _FEATURE_CUSTOM_INPUT:
        value = custom_input[vel_indices[i]]
    output[i, column] = (value - means[column]) / stds[column]


@wp.kernel
def _write_effort_kernel(
    network_output: wp.array2d[float],
    network_scale: float,
    effort_mean: float,
    effort_std: float,
    forces: wp.array[float],
):
    i = wp.tid()
    forces[i] = network_output[i, 0] * network_scale * effort_std + effort_mean


@wp.kernel(enable_backward=False)
def _effort_and_slopes_kernel(
    network_output: wp.array2d[float],
    input_grad: wp.array2d[float],
    feature_codes: wp.array[wp.int32],
    stds: wp.array[float],
    network_scale: float,
    effort_mean: float,
    effort_std: float,
    tau: wp.array[float],
    dtau_dq: wp.array[float],
    dtau_dqd: wp.array[float],
):
    """Effort and its state derivatives from the network output and input gradients.

    Each input column is ``(feature - mean) / std``; ``position`` and
    ``velocity`` enter with ``+1``, the ``*_error`` features with ``-1``, and
    the remaining features do not depend on the joint state.
    """
    i = wp.tid()
    scale = network_scale * effort_std
    tau[i] = network_output[i, 0] * scale + effort_mean
    dq = float(0.0)
    dqd = float(0.0)
    for column in range(input_grad.shape[1]):
        grad = input_grad[i, column] / stds[column]
        feature = feature_codes[column]
        if feature == _FEATURE_POSITION:
            dq += grad
        elif feature == _FEATURE_POSITION_ERROR:
            dq -= grad
        elif feature == _FEATURE_VELOCITY:
            dqd += grad
        elif feature == _FEATURE_VELOCITY_ERROR:
            dqd -= grad
    dtau_dq[i] = dq * scale
    dtau_dqd[i] = dqd * scale


@wp.kernel
def _zero_masked_hidden_kernel(hidden: wp.array3d[float], mask: wp.array[wp.bool]):
    layer, actuator, feature = wp.tid()
    if mask[actuator]:
        hidden[layer, actuator, feature] = 0.0


@dataclass(frozen=True)
class _GRULayerDescription:
    input_size: int
    hidden_size: int
    weight_ih: np.ndarray
    weight_hh: np.ndarray
    bias_ih: np.ndarray | None
    bias_hh: np.ndarray | None


@dataclass(frozen=True)
class _GRUNetworkDescription:
    layers: tuple[_GRULayerDescription, ...]
    head_weight: np.ndarray
    head_bias: np.ndarray
    apply_tanh: bool
    output_scale: float


def _parse_input_feature_keys(metadata: dict[str, Any], model_path: str) -> tuple[str, ...]:
    """Return validated, ordered input feature names from checkpoint metadata."""
    input_columns = metadata.get("input_columns")
    if (
        not isinstance(input_columns, list)
        or not input_columns
        or not all(isinstance(name, str) for name in input_columns)
    ):
        raise ValueError(
            f"ActuatorControlNeuralGRU checkpoint '{model_path}' input_columns must be a non-empty list of strings; "
            f"got {input_columns!r}"
        )
    if len(set(input_columns)) != len(input_columns):
        raise ValueError(
            f"ActuatorControlNeuralGRU checkpoint '{model_path}' input_columns must not contain duplicates"
        )
    custom = _parse_custom_input_names(metadata, model_path)
    unselected_custom = sorted(set(custom).difference(input_columns))
    if unselected_custom:
        raise ValueError(
            f"ActuatorControlNeuralGRU checkpoint '{model_path}' custom_inputs must name columns in input_columns: "
            f"{', '.join(unselected_custom)}"
        )
    unsupported = sorted(set(input_columns).difference(_INPUT_FEATURE_CODES).difference(custom))
    if unsupported:
        raise ValueError(
            f"ActuatorControlNeuralGRU checkpoint '{model_path}' has unsupported input_columns: {', '.join(unsupported)}. "
            f"Name caller-supplied columns in the checkpoint's custom_inputs metadata."
        )
    return tuple(input_columns)


def _custom_inputs(selected: tuple[str, ...]) -> tuple[str, ...]:
    """Return the selected columns that are not built-in features."""
    return tuple(name for name in selected if name not in _INPUT_FEATURE_CODES)


def _parse_custom_input_names(metadata: dict[str, Any], model_path: str) -> tuple[str, ...]:
    """Return the input columns the caller supplies, from ``custom_inputs`` metadata."""
    names = metadata.get("custom_inputs", [])
    if not isinstance(names, list) or not all(
        isinstance(name, str) and name.isidentifier() and not keyword.iskeyword(name) for name in names
    ):
        raise ValueError(
            f"ActuatorControlNeuralGRU checkpoint '{model_path}' custom_inputs must be a list of valid, non-keyword "
            f"identifiers; got {names!r}"
        )
    if len(names) > 1:
        raise ValueError(
            f"ActuatorControlNeuralGRU checkpoint '{model_path}' supports at most one custom input; got {names!r}"
        )
    clashing = sorted(set(names).intersection(_INPUT_FEATURE_CODES))
    if clashing:
        raise ValueError(
            f"ActuatorControlNeuralGRU checkpoint '{model_path}' custom_inputs may not reuse built-in feature names: "
            f"{', '.join(clashing)}"
        )
    return tuple(names)


def _node_attributes(onnx, node) -> dict[str, Any]:
    return {attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in node.attribute}


def _concrete_onnx_dimension(dimension: Any) -> int | None:
    """Return a concrete ONNX dimension value, or ``None`` when symbolic."""
    return int(dimension.dim_value) if dimension.HasField("dim_value") else None


def _reorder_onnx_gru_gates(values: np.ndarray, hidden_size: int) -> np.ndarray:
    """Convert ONNX ``(z, r, h)`` gate order to Warp-NN ``(r, z, n)``."""
    return np.concatenate(
        (values[hidden_size : 2 * hidden_size], values[:hidden_size], values[2 * hidden_size :]), axis=0
    )


def _validate_onnx_data_path(
    onnx: Any,
    source_name: str,
    target_name: str,
    producers: dict[str, Any],
    constants: set[str],
    model_path: str,
    path_name: str,
) -> None:
    """Require an order-preserving shape-only path between two ONNX values."""
    value_name = target_name
    visited: set[str] = set()
    while value_name != source_name:
        if value_name in visited:
            raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' {path_name} contains a cycle")
        visited.add(value_name)

        node = producers.get(value_name)
        if node is None or node.op_type not in {"Identity", "Reshape", "Squeeze", "Transpose"}:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' {path_name} is not connected through "
                "supported shape-only operations"
            )
        if not node.input or not node.input[0]:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' {path_name} has an invalid {node.op_type}"
            )

        if node.op_type == "Identity":
            if len(node.input) != 1:
                raise ValueError(
                    f"ActuatorControlNeuralGRU checkpoint '{model_path}' {path_name} has an invalid Identity"
                )
        elif node.op_type == "Reshape":
            if len(node.input) != 2 or node.input[1] not in constants:
                raise ValueError(
                    f"ActuatorControlNeuralGRU checkpoint '{model_path}' {path_name} requires a constant Reshape shape"
                )
        elif node.op_type == "Squeeze":
            if len(node.input) > 2 or (len(node.input) == 2 and node.input[1] not in constants):
                raise ValueError(
                    f"ActuatorControlNeuralGRU checkpoint '{model_path}' {path_name} requires constant Squeeze axes"
                )
        else:
            attributes = _node_attributes(onnx, node)
            permutation = attributes.get("perm")
            if permutation is None or list(permutation) != list(range(len(permutation))):
                raise ValueError(
                    f"ActuatorControlNeuralGRU checkpoint '{model_path}' {path_name} has an unsupported Transpose; "
                    "only identity permutations preserve the reconstructed runtime order"
                )

        value_name = node.input[0]


def _load_network_description(model_path: str) -> _GRUNetworkDescription:
    """Read a supported GRU, scalar output head, and weights from ONNX."""
    if not os.path.isfile(model_path):
        raise ValueError(f"ActuatorControlNeuralGRU checkpoint does not exist or is not a local file: '{model_path}'")
    if os.path.splitext(model_path)[1].lower() != ".onnx":
        raise ValueError(f"ActuatorControlNeuralGRU requires an ONNX checkpoint; got '{model_path}'")

    onnx = require_onnx()
    model = onnx.load(model_path)
    initializers = {item.name: onnx.numpy_helper.to_array(item) for item in model.graph.initializer}
    constants: dict[str, np.ndarray] = {}
    for node in model.graph.node:
        if node.op_type == "Constant":
            attributes = _node_attributes(onnx, node)
            if "value" in attributes:
                constants[node.output[0]] = onnx.numpy_helper.to_array(attributes["value"])

    producers: dict[str, Any] = {}
    for node in model.graph.node:
        for output_name in node.output:
            if output_name:
                producers[output_name] = node
    constant_names = set(initializers).union(constants)
    graph_inputs = {value.name: value for value in model.graph.input}

    gru_nodes = [node for node in model.graph.node if node.op_type == "GRU"]
    if not gru_nodes:
        raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' contains no GRU node")
    if not model.graph.input or not gru_nodes[0].input or not gru_nodes[0].input[0]:
        raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' first GRU has no network-input data path")
    _validate_onnx_data_path(
        onnx,
        model.graph.input[0].name,
        gru_nodes[0].input[0],
        producers,
        constant_names,
        model_path,
        "first GRU data path from the network input",
    )

    layers: list[_GRULayerDescription] = []
    hidden_size: int | None = None
    initial_hidden_names: set[str] = set()
    for node in gru_nodes:
        attributes = _node_attributes(onnx, node)
        direction = attributes.get("direction", b"forward")
        if direction not in ("forward", b"forward"):
            raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' supports only forward GRU nodes")
        if int(attributes.get("layout", 0)) != 0:
            raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' requires GRU layout=0")
        if int(attributes.get("linear_before_reset", 0)) != 1:
            raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' requires GRU linear_before_reset=1")
        if len(node.input) > 4 and node.input[4]:
            raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' does not support GRU sequence_lens")
        if "clip" in attributes:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' does not support the GRU clip attribute"
            )
        if "activation_alpha" in attributes:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' does not support the GRU activation_alpha attribute"
            )
        if "activation_beta" in attributes:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' does not support the GRU activation_beta attribute"
            )
        activations = attributes.get("activations")
        if activations is not None:
            activation_names = tuple(
                value.decode("utf-8") if isinstance(value, bytes) else value for value in activations
            )
            if activation_names != ("Sigmoid", "Tanh"):
                raise ValueError(
                    f"ActuatorControlNeuralGRU checkpoint '{model_path}' supports only default GRU activations "
                    "['Sigmoid', 'Tanh']"
                )
        if len(node.input) < 3 or node.input[1] not in initializers or node.input[2] not in initializers:
            raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' must embed GRU weights")

        weight_ih_onnx = np.asarray(initializers[node.input[1]], dtype=np.float32)
        weight_hh_onnx = np.asarray(initializers[node.input[2]], dtype=np.float32)
        if weight_ih_onnx.ndim != 3 or weight_ih_onnx.shape[0] != 1:
            raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' GRU input weights have invalid shape")
        layer_hidden_size = int(attributes.get("hidden_size", weight_ih_onnx.shape[1] // 3))
        input_size = int(weight_ih_onnx.shape[2])
        if weight_ih_onnx.shape != (1, 3 * layer_hidden_size, input_size):
            raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' GRU input weights have invalid shape")
        if weight_hh_onnx.shape != (1, 3 * layer_hidden_size, layer_hidden_size):
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' GRU hidden weights have invalid shape"
            )
        if hidden_size is not None and (layer_hidden_size != hidden_size or input_size != hidden_size):
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' stacked GRU layers must share one hidden size"
            )
        hidden_size = layer_hidden_size

        initial_hidden_name = node.input[5] if len(node.input) > 5 else ""
        if not initial_hidden_name:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' requires an external initial_h for every GRU"
            )
        if initial_hidden_name in initial_hidden_names:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' requires a distinct external initial_h for every GRU"
            )
        initial_hidden_names.add(initial_hidden_name)
        initial_hidden = graph_inputs.get(initial_hidden_name)
        if initial_hidden is None or initial_hidden_name in initializers:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' GRU initial_h '{initial_hidden_name}' "
                "must be an external graph input"
            )
        initial_hidden_type = initial_hidden.type.tensor_type
        initial_hidden_shape = initial_hidden_type.shape.dim
        if initial_hidden_type.elem_type != onnx.TensorProto.FLOAT or len(initial_hidden_shape) != 3:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' GRU initial_h '{initial_hidden_name}' "
                "must be a float32 tensor with shape [1, batch, hidden_size]"
            )
        direction_size = _concrete_onnx_dimension(initial_hidden_shape[0])
        batch_size = _concrete_onnx_dimension(initial_hidden_shape[1])
        state_hidden_size = _concrete_onnx_dimension(initial_hidden_shape[2])
        if direction_size != 1 or state_hidden_size != layer_hidden_size or batch_size == 0:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' GRU initial_h '{initial_hidden_name}' "
                f"must have shape [1, batch, {layer_hidden_size}]"
            )

        bias_ih = None
        bias_hh = None
        if len(node.input) > 3 and node.input[3]:
            if node.input[3] not in initializers:
                raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' must embed GRU biases")
            bias = np.asarray(initializers[node.input[3]], dtype=np.float32)
            if bias.shape != (1, 6 * layer_hidden_size):
                raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' GRU biases have invalid shape")
            bias = bias.reshape(6 * layer_hidden_size)
            bias_ih = _reorder_onnx_gru_gates(bias[: 3 * layer_hidden_size], layer_hidden_size).reshape(-1, 1)
            bias_hh = _reorder_onnx_gru_gates(bias[3 * layer_hidden_size :], layer_hidden_size).reshape(-1, 1)

        layers.append(
            _GRULayerDescription(
                input_size=input_size,
                hidden_size=layer_hidden_size,
                weight_ih=_reorder_onnx_gru_gates(weight_ih_onnx[0], layer_hidden_size),
                weight_hh=_reorder_onnx_gru_gates(weight_hh_onnx[0], layer_hidden_size),
                bias_ih=bias_ih,
                bias_hh=bias_hh,
            )
        )

    for layer_index, (previous, current) in enumerate(pairwise(gru_nodes), start=1):
        if not previous.output or not previous.output[0] or not current.input or not current.input[0]:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' GRU layer {layer_index} has no data path"
            )
        _validate_onnx_data_path(
            onnx,
            previous.output[0],
            current.input[0],
            producers,
            constant_names,
            model_path,
            f"GRU layer {layer_index} data path",
        )

    gemm_nodes = [node for node in model.graph.node if node.op_type == "Gemm"]
    if len(gemm_nodes) != 1:
        raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' must contain one scalar Gemm output head")
    head = gemm_nodes[0]
    attributes = _node_attributes(onnx, head)
    if (
        int(attributes.get("transA", 0)) != 0
        or int(attributes.get("transB", 0)) != 1
        or float(attributes.get("alpha", 1.0)) != 1.0
        or float(attributes.get("beta", 1.0)) != 1.0
    ):
        raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' has an unsupported Gemm output head")
    if len(head.input) < 3 or head.input[1] not in initializers or head.input[2] not in initializers:
        raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' must embed output-head weights and bias")
    head_weight = np.asarray(initializers[head.input[1]], dtype=np.float32)
    head_bias = np.asarray(initializers[head.input[2]], dtype=np.float32)
    if head_weight.shape != (1, hidden_size) or head_bias.shape != (1,):
        raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' output head must produce one scalar")

    if not gru_nodes[-1].output or not gru_nodes[-1].output[0] or not head.input or not head.input[0]:
        raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' output head has no GRU data path")
    _validate_onnx_data_path(
        onnx,
        gru_nodes[-1].output[0],
        head.input[0],
        producers,
        constant_names,
        model_path,
        "output head data path from the final GRU output",
    )

    consumers: dict[str, list[Any]] = {}
    for node in model.graph.node:
        for input_name in node.input:
            consumers.setdefault(input_name, []).append(node)

    value_name = head.output[0]
    apply_tanh = False
    output_scale = 1.0
    has_output_scale = False
    while value_name in consumers:
        next_nodes = consumers[value_name]
        if len(next_nodes) != 1:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' output head must have one linear path"
            )
        node = next_nodes[0]
        if len(node.output) != 1 or not node.output[0]:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' has an invalid post-head '{node.op_type}' output"
            )
        if node.op_type == "Identity":
            if list(node.input) != [value_name]:
                raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' has an invalid output Identity")
            value_name = node.output[0]
        elif node.op_type == "Tanh" and not apply_tanh and not has_output_scale:
            if list(node.input) != [value_name]:
                raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' has an invalid output Tanh")
            apply_tanh = True
            value_name = node.output[0]
        elif node.op_type == "Mul" and not has_output_scale:
            if len(node.input) != 2 or list(node.input).count(value_name) != 1:
                raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' has an invalid output scale")
            scale_names = [name for name in node.input if name != value_name]
            if len(scale_names) != 1:
                raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' has an invalid output scale")
            scale = initializers.get(scale_names[0], constants.get(scale_names[0]))
            if scale is None or np.asarray(scale).size != 1:
                raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' output scale must be scalar")
            output_scale = float(np.asarray(scale).reshape(-1)[0])
            if not math.isfinite(output_scale):
                raise ValueError(f"ActuatorControlNeuralGRU checkpoint '{model_path}' output scale must be finite")
            has_output_scale = True
            value_name = node.output[0]
        else:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{model_path}' has unsupported output operation order at "
                f"'{node.op_type}'; expected Gemm, optional Tanh, then optional scalar Mul"
            )

    graph_outputs = {output.name for output in model.graph.output}
    if value_name not in graph_outputs:
        raise ValueError(
            f"ActuatorControlNeuralGRU checkpoint '{model_path}' output head does not reach a graph output"
        )

    return _GRUNetworkDescription(
        layers=tuple(layers),
        head_weight=head_weight,
        head_bias=head_bias,
        apply_tanh=apply_tanh,
        output_scale=output_scale,
    )


class ActuatorControlNeuralGRU(ActuatorControlBase):
    """Stateful gated recurrent unit (GRU) actuator control using Warp-NN.

    The network and its weights are read from an ONNX checkpoint and evaluated
    with Warp-NN. Hidden state is kept across timesteps through the
    double-buffered :class:`Actuator.State` lifecycle. The implicit effort mode
    is supported through a per-step linearization of the network.

    **Checkpoint metadata.** A JSON block embedded in the ONNX file must
    provide:

    .. list-table::
        :header-rows: 1
        :widths: 22 78

        * - Key
          - Meaning
        * - ``input_columns``
          - Ordered list of the network's input feature names, one per input
            column. Non-empty and duplicate-free.
        * - ``custom_inputs``
          - Optional list naming at most one column of ``input_columns`` that
            the application supplies. The name must be a valid identifier and
            must not be a built-in feature name.
        * - ``normalization``
          - ``inputs.mean`` and ``inputs.std`` per name in ``input_columns``,
            and ``targets.mean.torque`` and ``targets.std.torque``.
        * - ``sample_dt_s``
          - Timestep [s] the network was trained at. The runtime actuator
            timestep must match it.

    **Input features.** Each name in ``input_columns`` is one of the built-in
    features below, or the column named in ``custom_inputs``. Any other name is
    rejected.

    The control computes the built-in features from the State and Control arrays
    every control receives:

    * ``position``
    * ``target_position``
    * ``position_error`` — ``target_position - position``, without angle wrapping
    * ``velocity``
    * ``target_velocity``
    * ``velocity_error`` — ``target_velocity - velocity``

    The application supplies the custom column. It is declared through
    :attr:`ActuatorControlBase.custom_inputs` and read from ``sim_control``; see
    :ref:`custom-control-inputs`.

    Normalization is applied per column as ``(value - mean) / std``. The
    scalar output is converted to physical torque [N or N·m] as
    ``output * torque_std + torque_mean``. Any output-head activation or scale
    is part of the exported network and is not applied again.

    **ONNX graph.** One or more forward ``GRU`` nodes followed by a scalar
    ``Gemm`` output head, optionally followed by ``Tanh`` and a scalar ``Mul``.
    GRU nodes use ``layout=0`` and ``linear_before_reset=1``; stacked layers
    share one hidden size; all weights must be embedded in the file. Per
    invocation the network takes an input of shape ``[1, N, F]`` and a hidden
    state of shape ``[layer_count, N, hidden_size]``, and returns one scalar
    per actuator. The supported graph processes each actuator independently,
    so implicit mode can use each lane's own effort derivatives.

    .. warning::

        :class:`ActuatorControlNeuralGRU` is experimental. Its checkpoint metadata
        contract, the set of supported ONNX graph shapes, and the custom
        inputs it declares may change without the normal deprecation period.
    """

    SHARED_PARAMS: ClassVar[set[str]] = {"model_path", "output_space"}

    @dataclass
    class State(ActuatorControlBase.State):
        """GRU hidden state."""

        hidden: wp.array3d[float] | None = None
        """Hidden state, shape [layer_count, actuator_count, hidden_size]."""

        def reset(self, mask: wp.array[wp.bool] | None = None) -> None:
            """Reset all or selected actuator hidden-state lanes.

            Args:
                mask: Boolean mask with shape [actuator_count]. ``True``
                    entries are reset. If ``None``, all lanes are reset.
            """
            if self.hidden is None:
                raise ValueError("ActuatorControlNeuralGRU.State has no hidden array to reset")
            if mask is None:
                self.hidden.zero_()
                return
            if len(mask) < self.hidden.shape[1]:
                raise ValueError(f"mask has length {len(mask)}; expected at least {self.hidden.shape[1]}.")
            wp.launch(
                _zero_masked_hidden_kernel,
                dim=self.hidden.shape,
                inputs=[self.hidden, mask],
                device=self.hidden.device,
            )

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Validate and return the shared checkpoint argument.

        Args:
            args: User-provided control arguments.

        Returns:
            Resolved arguments containing ``model_path``.
        """
        if "model_path" not in args:
            raise ValueError("ActuatorControlNeuralGRU requires 'model_path' argument")
        model_path = args["model_path"]
        if not model_path:
            raise ValueError("ActuatorControlNeuralGRU requires a non-empty 'model_path'")
        return {
            "model_path": model_path,
            "output_space": OutputSpace(args.get("output_space", OutputSpace.EFFORT)),
        }

    def __init__(self, model_path: str, *, output_space: OutputSpace = OutputSpace.EFFORT):
        """Initialize the control from an ONNX GRU network.

        Args:
            model_path: Local path to an ONNX checkpoint.
            output_space: Interpretation of checkpoint outputs, EFFORT or DUTY.
                The checkpoint must be trained for these units.
        """
        self.output_space = OutputSpace(output_space)
        self.model_path = os.fspath(model_path)
        """Local path to the ONNX checkpoint."""
        self._description = _load_network_description(self.model_path)
        metadata = load_metadata(self.model_path)

        normalization = metadata["normalization"]
        input_normalization = normalization["inputs"]
        self._input_feature_keys = _parse_input_feature_keys(metadata, self.model_path)
        self.custom_inputs = _custom_inputs(self._input_feature_keys)
        if self._description.layers[0].input_size != len(self._input_feature_keys):
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{self.model_path}' GRU input size "
                f"{self._description.layers[0].input_size} does not match input_columns "
                f"{len(self._input_feature_keys)}"
            )
        try:
            self._input_means = tuple(float(input_normalization["mean"][name]) for name in self._input_feature_keys)
            self._input_stds = tuple(float(input_normalization["std"][name]) for name in self._input_feature_keys)
            self._effort_mean = float(normalization["targets"]["mean"]["torque"])
            self._effort_std = float(normalization["targets"]["std"]["torque"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{self.model_path}' has invalid normalization metadata"
            ) from exc
        for name, mean, std in zip(self._input_feature_keys, self._input_means, self._input_stds, strict=True):
            if not math.isfinite(mean):
                raise ValueError(
                    f"ActuatorControlNeuralGRU checkpoint '{self.model_path}' normalization.inputs.mean.{name} "
                    f"must be finite; got {mean}"
                )
            if not math.isfinite(std) or std <= 0.0:
                raise ValueError(
                    f"ActuatorControlNeuralGRU checkpoint '{self.model_path}' normalization.inputs.std.{name} "
                    f"must be finite and positive; got {std}"
                )
        if not math.isfinite(self._effort_mean):
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{self.model_path}' normalization.targets.mean.torque "
                f"must be finite; got {self._effort_mean}"
            )
        if not math.isfinite(self._effort_std) or self._effort_std <= 0.0:
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{self.model_path}' normalization.targets.std.torque "
                f"must be finite and positive; got {self._effort_std}"
            )
        self._sample_dt_s = float(metadata["sample_dt_s"])

        self._device: wp.Device | None = None
        self._num_actuators = 0
        self._input_means_wp: wp.array[float] | None = None
        self._input_stds_wp: wp.array[float] | None = None
        self._input_feature_codes_wp: wp.array[wp.int32] | None = None
        self._net_input: wp.array2d[float] | None = None
        self._gru_layers: list[Any] = []
        self._head: Any = None
        self._activation: Any = None
        self._next_hidden: list[wp.array2d[float]] | None = None
        self._grad_seed: wp.array2d[float] | None = None
        self._lin_params: wp.array2d[float] | None = None

    def finalize(self, device: wp.Device, num_actuators: int, requires_grad: bool = False) -> None:
        """Create the Warp-NN layers and inference buffers once.

        Args:
            device: Device on which inference runs.
            num_actuators: Number of vectorized actuator lanes.
        """
        if self._device is not None:
            if self._device != device or self._num_actuators != num_actuators:
                raise RuntimeError(
                    "ActuatorControlNeuralGRU is already finalized for a different actuator; construct one control per actuator."
                )
            return

        try:
            from warp_nn import nn  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "ActuatorControlNeuralGRU requires Warp-NN and ONNX. Install them with `pip install newton[onnx]`."
            ) from exc

        self._num_actuators = num_actuators
        self._input_means_wp = wp.array(self._input_means, dtype=wp.float32, device=device)
        self._input_stds_wp = wp.array(self._input_stds, dtype=wp.float32, device=device)
        self._input_feature_codes_wp = wp.array(
            [_INPUT_FEATURE_CODES.get(name, _FEATURE_CUSTOM_INPUT) for name in self._input_feature_keys],
            dtype=wp.int32,
            device=device,
        )
        self._net_input = wp.zeros((num_actuators, len(self._input_feature_keys)), dtype=wp.float32, device=device)
        self._gru_layers = []
        with wp.ScopedDevice(device):
            for description in self._description.layers:
                layer = nn.GRUCell(
                    description.input_size,
                    description.hidden_size,
                    bias=description.bias_ih is not None,
                    requires_grad=False,
                )
                state_dict = {
                    "weight_ih": description.weight_ih,
                    "weight_hh": description.weight_hh,
                }
                if description.bias_ih is not None:
                    state_dict["bias_ih"] = description.bias_ih
                    state_dict["bias_hh"] = description.bias_hh
                layer.load_state_dict(state_dict)
                self._gru_layers.append(layer)

            self._head = nn.Linear(self._description.layers[-1].hidden_size, 1, requires_grad=False)
            self._head.load_state_dict(
                {
                    "weight": self._description.head_weight,
                    "bias": self._description.head_bias.reshape(1, 1),
                }
            )
            self._activation = nn.Tanh(requires_grad=False) if self._description.apply_tanh else None

        self._warm_network(device)
        self._device = device

    def _warm_network(self, device: wp.Device, *, requires_grad: bool = False) -> None:
        # Prime the Warp-NN output caches before capture. When implicit mode
        # is enabled, attach adjoints only to the input and intermediate values.
        with wp.ScopedDevice(device):
            hidden = wp.zeros(
                (self._num_actuators, self._description.layers[0].hidden_size), dtype=wp.float32, device=device
            )
            output = self._net_input
            output.requires_grad = requires_grad
            for layer in self._gru_layers:
                output = layer(output, hidden)
                output.requires_grad = requires_grad
            output = self._head(output)
            output.requires_grad = requires_grad
            if self._activation is not None:
                self._activation(output).requires_grad = requires_grad

    def is_stateful(self) -> bool:
        """Return ``True`` because the GRU maintains hidden state."""
        return True

    def is_graphable(self) -> bool:
        """Return ``True`` because inference uses graph-capturable Warp operations."""
        return True

    #: The network enters the general implicit solve as a per-step-linearized
    #: in-kernel law (see :meth:`prepare_implicit`), like any other control.
    evaluate_force = _linear_force

    def bind_params(self) -> wp.array2d[float] | None:
        """Return the linearization pack, or ``None`` before :meth:`finalize`.

        The first binding allocates the pack ``[tau0, a, b, q0, qd0]`` and the
        implicit workspace. :meth:`prepare_implicit` rewrites the pack in place.
        """
        if self._device is None:
            return None
        if self._lin_params is None:
            device = self._device
            n = self._num_actuators
            self._warm_network(device, requires_grad=True)
            self._grad_seed = wp.ones((n, 1), dtype=wp.float32, device=device)
            self._q0 = wp.zeros(n, dtype=wp.float32, device=device)
            self._qd0 = wp.zeros(n, dtype=wp.float32, device=device)
            self._tq0 = wp.zeros(n, dtype=wp.float32, device=device)
            self._tqd0 = wp.zeros(n, dtype=wp.float32, device=device)
            self._tau0 = wp.zeros(n, dtype=wp.float32, device=device)
            self._dtau_dq = wp.zeros(n, dtype=wp.float32, device=device)
            self._dtau_dqd = wp.zeros(n, dtype=wp.float32, device=device)
            self._lin_params = wp.zeros((n, 5), dtype=wp.float32, device=device)
        return self._lin_params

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
        control_state: ActuatorControlNeuralGRU.State | None,
        dt: float,
        inv_mass: wp.array[float] | None = None,
        device: wp.Device | None = None,
        *,
        custom_inputs: dict[str, Any] | None = None,
    ) -> None:
        """Refresh the linearization of the network about the current state.

        One forward + autodiff backward at the current per-slot state, with the
        incoming hidden state held fixed, gives ``tau0, d(tau)/dq,
        d(tau)/dqd``, packed as ``[tau0, a, b, q0, qd0]`` into
        :meth:`bind_params`. The forward also advances the hidden state for
        :meth:`update_state`.
        """
        if inv_mass is None:
            raise ValueError("ActuatorControlNeuralGRU.prepare_implicit requires inv_mass (the per-slot response)")
        params = self.bind_params()
        if params is None:
            raise RuntimeError("ActuatorControlNeuralGRU.prepare_implicit requires finalize() to have run")
        device = device or self._device
        n = self._num_actuators
        self._compute_net_input(
            positions,
            velocities,
            target_pos,
            target_vel,
            pos_indices,
            vel_indices,
            target_pos_indices,
            target_vel_indices,
            control_state,
            dt,
            device,
            custom_inputs,
        )
        wp.launch(
            _gather_slot_state_kernel,
            dim=n,
            inputs=[
                positions,
                velocities,
                target_pos,
                target_vel,
                pos_indices,
                vel_indices,
                target_pos_indices,
                target_vel_indices,
            ],
            outputs=[self._q0, self._qd0, self._tq0, self._tqd0],
            device=device,
        )
        tape = wp.Tape()
        with tape:
            output = self._forward(control_state.hidden)
        tape.backward(grads={output: self._grad_seed})
        wp.launch(
            _effort_and_slopes_kernel,
            dim=n,
            inputs=[
                output,
                self._net_input.grad,
                self._input_feature_codes_wp,
                self._input_stds_wp,
                self._description.output_scale,
                self._effort_mean,
                self._effort_std,
            ],
            outputs=[self._tau0, self._dtau_dq, self._dtau_dqd],
            device=device,
        )
        tape.zero()
        wp.launch(
            _assemble_linear_params_kernel,
            dim=n,
            inputs=[
                self._tau0,
                self._dtau_dq,
                self._dtau_dqd,
                self._q0,
                self._qd0,
                inv_mass,
                float(dt),
                IMPLICIT_JACOBIAN_MARGIN,
            ],
            outputs=[params],
            device=device,
        )

    def state(self, num_actuators: int, device: wp.Device) -> ActuatorControlNeuralGRU.State:
        """Create zero-initialized hidden state.

        Args:
            num_actuators: Number of vectorized actuator lanes.
            device: Device on which to allocate state.

        Returns:
            New GRU control state.
        """
        if self._device is None:
            raise RuntimeError("ActuatorControlNeuralGRU must be finalized before creating state")
        if device != self._device:
            raise ValueError(f"GRU state device {device} must match control device {self._device}")
        return ActuatorControlNeuralGRU.State(
            hidden=wp.zeros(
                (len(self._description.layers), num_actuators, self._description.layers[0].hidden_size),
                dtype=wp.float32,
                device=device,
            )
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
        state: ActuatorControlNeuralGRU.State,
        dt: float,
        device: wp.Device | None = None,
        *,
        custom_inputs: dict[str, Any] | None = None,
    ) -> None:
        """Evaluate one GRU sample and write physical effort."""
        runtime_device = device or self._device
        self._compute_net_input(
            positions,
            velocities,
            target_pos,
            target_vel,
            pos_indices,
            vel_indices,
            target_pos_indices,
            target_vel_indices,
            state,
            dt,
            runtime_device,
            custom_inputs,
        )
        net_output = self._forward(state.hidden)
        wp.launch(
            _write_effort_kernel,
            dim=self._num_actuators,
            inputs=[
                net_output,
                self._description.output_scale,
                self._effort_mean,
                self._effort_std,
            ],
            outputs=[output],
            device=runtime_device,
        )

    def _compute_net_input(
        self,
        positions: wp.array[float],
        velocities: wp.array[float],
        target_pos: wp.array[float],
        target_vel: wp.array[float],
        pos_indices: wp.array[wp.uint32],
        vel_indices: wp.array[wp.uint32],
        target_pos_indices: wp.array[wp.uint32],
        target_vel_indices: wp.array[wp.uint32],
        state: ActuatorControlNeuralGRU.State | None,
        dt: float,
        device: wp.Device,
        custom_inputs: dict[str, Any] | None,
    ) -> None:
        """Validate one step's inputs and write the normalized network input."""
        self._next_hidden = None
        custom_input = None
        if self.custom_inputs:
            name = self.custom_inputs[0]
            custom_input = (custom_inputs or {}).get(name)
            if custom_input is None:
                raise RuntimeError(
                    f"ActuatorControlNeuralGRU input_columns includes '{name}', but no array was supplied. Pass a "
                    f"sim_control carrying '{name}' with shape (model.joint_dof_count,)."
                )
            if not isinstance(custom_input, (wp.array, wp.indexedarray, wp.fabricarray)):
                raise ValueError(
                    f"ActuatorControlNeuralGRU custom input 'sim_control.{name}' must be a Warp array; "
                    f"got {type(custom_input).__name__}."
                )
            if len(custom_input) != len(velocities):
                raise ValueError(
                    f"ActuatorControlNeuralGRU custom input 'sim_control.{name}' has length {len(custom_input)}; "
                    f"expected {len(velocities)}."
                )
        if state is None or state.hidden is None:
            raise ValueError("ActuatorControlNeuralGRU requires a current control state with hidden data")

        try:
            runtime_dt = float(dt) if not isinstance(dt, bool) else math.nan
        except (TypeError, ValueError):
            runtime_dt = math.nan
        if (
            not math.isfinite(runtime_dt)
            or runtime_dt <= 0.0
            or not math.isclose(runtime_dt, self._sample_dt_s, rel_tol=1.0e-5, abs_tol=1.0e-9)
        ):
            raise ValueError(
                f"ActuatorControlNeuralGRU checkpoint '{self.model_path}' was trained for "
                f"sample_dt_s={self._sample_dt_s}; received actuator evaluation dt={dt!r}"
            )

        wp.launch(
            _compute_inputs_kernel,
            dim=(self._num_actuators, len(self._input_feature_keys)),
            inputs=[
                positions,
                velocities,
                target_pos,
                target_vel,
                custom_input,
                pos_indices,
                vel_indices,
                target_pos_indices,
                target_vel_indices,
                self._input_feature_codes_wp,
                self._input_means_wp,
                self._input_stds_wp,
            ],
            outputs=[self._net_input],
            device=device,
        )

    def _forward(self, hidden: wp.array3d[float]) -> wp.array2d[float]:
        """Run the GRU layers and head on the current network input.

        Records the per-layer hidden outputs for :meth:`update_state` and
        returns the head output before effort denormalization.
        """
        output = self._net_input
        next_hidden = []
        for layer_index, layer in enumerate(self._gru_layers):
            output = layer(output, hidden[layer_index])
            next_hidden.append(output)
        self._next_hidden = next_hidden

        output = self._head(output)
        if self._activation is not None:
            output = self._activation(output)
        return output

    def update_state(
        self,
        current_state: ActuatorControlNeuralGRU.State,
        next_state: ActuatorControlNeuralGRU.State,
    ) -> None:
        """Copy the most recent GRU hidden output into the next state.

        Args:
            current_state: Current state, retained for the common control API.
            next_state: State receiving the next hidden values.
        """
        if self._next_hidden is None:
            raise RuntimeError(
                "ActuatorControlNeuralGRU has no next hidden state; compute must run before update_state"
            )
        if next_state is None or next_state.hidden is None:
            raise ValueError("ActuatorControlNeuralGRU requires a next control state")
        for layer_index, layer_hidden in enumerate(self._next_hidden):
            wp.copy(next_state.hidden[layer_index], layer_hidden)
        self._next_hidden = None
