# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import operator
import re
import warnings
import weakref
from fnmatch import fnmatch
from types import NoneType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import warp as wp
from warp.types import is_array, type_size, type_size_in_bytes

from ..exceptions import NewtonDeprecationWarning
from ..sim import (
    Control,
    JointType,
    Model,
    State,
    eval_fk,
    eval_inverse_dynamics_force,
    eval_inverse_dynamics_passive,
    eval_jacobian,
)
from ..sim.articulation import _INCLUDE_ARMATURE_DEPRECATION_MSG, _eval_mass_matrix
from ..solvers.solver import SolverBase

if TYPE_CHECKING:
    from ..actuators.actuator import Actuator

logger = logging.getLogger(__name__)

AttributeFrequency = Model.AttributeFrequency


@wp.kernel
def set_model_articulation_mask_kernel(
    world_arti_mask: wp.array2d[bool],  # (world, arti) mask in ArticulationView
    view_to_model_map: wp.array2d[int],  # map (world, arti) indices to Model articulation id
    model_articulation_mask: wp.array[bool],  # output: mask of Model articulation indices
):
    """
    Set Model articulation mask from a 2D (world, arti) mask in an ArticulationView.
    """
    world, arti = wp.tid()
    if world_arti_mask[world, arti]:
        model_articulation_mask[view_to_model_map[world, arti]] = True


@wp.kernel
def set_model_articulation_mask_per_world_kernel(
    world_mask: wp.array[bool],  # world mask in ArticulationView
    view_to_model_map: wp.array2d[int],  # map (world, arti) indices to Model articulation id
    model_articulation_mask: wp.array[bool],  # output: mask of Model articulation indices
):
    """
    Set Model articulation mask from a 1D world mask in an ArticulationView.
    """
    world, arti = wp.tid()
    if world_mask[world]:
        model_articulation_mask[view_to_model_map[world, arti]] = True


# @wp.kernel
# def set_articulation_attribute_1d_kernel(
#     view_mask: wp.array2d[bool],  # (world, arti) mask in ArticulationView
#     values: Any,  # 1d array or indexedarray
#     attrib: Any,  # 1d array or indexedarray
# ):
#     i = wp.tid()
#     if view_mask[i]:
#         attrib[i] = values[i]


# @wp.kernel
# def set_articulation_attribute_2d_kernel(
#     view_mask: wp.array2d[bool],  # (world, arti) mask in ArticulationView
#     values: Any,  # 2d array or indexedarray
#     attrib: Any,  # 2d array or indexedarray
# ):
#     i, j = wp.tid()
#     if view_mask[i, j]:
#         attrib[i, j] = values[i, j]


@wp.kernel
def set_articulation_attribute_3d_kernel(
    view_mask: wp.array2d[bool],  # (world, arti) mask in ArticulationView
    values: Any,  # 3d array or indexedarray
    attrib: Any,  # 3d array or indexedarray
):
    i, j, k = wp.tid()
    if view_mask[i, j]:
        attrib[i, j, k] = values[i, j, k]


@wp.kernel
def set_articulation_attribute_4d_kernel(
    view_mask: wp.array2d[bool],  # (world, arti) mask in ArticulationView
    values: Any,  # 4d array or indexedarray
    attrib: Any,  # 4d array or indexedarray
):
    i, j, k, l = wp.tid()
    if view_mask[i, j]:
        attrib[i, j, k, l] = values[i, j, k, l]


# @wp.kernel
# def set_articulation_attribute_1d_per_world_kernel(
#     view_mask: wp.array[bool],  # world mask in ArticulationView
#     values: Any,  # 1d array or indexedarray
#     attrib: Any,  # 1d array or indexedarray
# ):
#     i = wp.tid()
#     if view_mask[i]:
#         attrib[i] = values[i]


# @wp.kernel
# def set_articulation_attribute_2d_per_world_kernel(
#     view_mask: wp.array[bool],  # world mask in ArticulationView
#     values: Any,  # 2d array or indexedarray
#     attrib: Any,  # 2d array or indexedarray
# ):
#     i, j = wp.tid()
#     if view_mask[i]:
#         attrib[i, j] = values[i, j]


@wp.kernel
def set_articulation_attribute_3d_per_world_kernel(
    view_mask: wp.array[bool],  # world mask in ArticulationView
    values: Any,  # 3d array or indexedarray
    attrib: Any,  # 3d array or indexedarray
):
    i, j, k = wp.tid()
    if view_mask[i]:
        attrib[i, j, k] = values[i, j, k]


@wp.kernel
def set_articulation_attribute_4d_per_world_kernel(
    view_mask: wp.array[bool],  # world mask in ArticulationView
    values: Any,  # 4d array or indexedarray
    attrib: Any,  # 4d array or indexedarray
):
    i, j, k, l = wp.tid()
    if view_mask[i]:
        attrib[i, j, k, l] = values[i, j, k, l]


# explicit overloads to avoid module reloading
for dtype in [float, int, wp.transform, wp.spatial_vector]:
    for src_array_type in [wp.array, wp.indexedarray]:
        for dst_array_type in [wp.array, wp.indexedarray]:
            # wp.overload(
            #     set_articulation_attribute_1d_kernel,
            #     {"values": src_array_type(dtype=dtype, ndim=1), "attrib": dst_array_type(dtype=dtype, ndim=1)},
            # )
            # wp.overload(
            #     set_articulation_attribute_2d_kernel,
            #     {"values": src_array_type(dtype=dtype, ndim=2), "attrib": dst_array_type(dtype=dtype, ndim=2)},
            # )
            wp.overload(
                set_articulation_attribute_3d_kernel,
                {"values": src_array_type(dtype=dtype, ndim=3), "attrib": dst_array_type(dtype=dtype, ndim=3)},
            )
            wp.overload(
                set_articulation_attribute_4d_kernel,
                {"values": src_array_type(dtype=dtype, ndim=4), "attrib": dst_array_type(dtype=dtype, ndim=4)},
            )
            wp.overload(
                set_articulation_attribute_3d_per_world_kernel,
                {"values": src_array_type(dtype=dtype, ndim=3), "attrib": dst_array_type(dtype=dtype, ndim=3)},
            )
            wp.overload(
                set_articulation_attribute_4d_per_world_kernel,
                {"values": src_array_type(dtype=dtype, ndim=4), "attrib": dst_array_type(dtype=dtype, ndim=4)},
            )


# ========================================================================================
# Differentiable gather kernels for indexed -> contiguous copy


@wp.kernel
def _gather_indexed_3d_kernel(
    src: Any,  # 3d wp.array (pre-indexed, has .grad)
    indices: wp.array[int],  # index mapping for dimension 2
    dst: Any,  # 3d wp.array (contiguous staging buffer, has .grad)
):
    i, j, k = wp.tid()
    dst[i, j, k] = src[i, j, indices[k]]


@wp.kernel
def _gather_indexed_4d_kernel(
    src: Any,  # 4d wp.array
    indices: wp.array[int],
    dst: Any,  # 4d wp.array
):
    i, j, k, l = wp.tid()
    dst[i, j, k, l] = src[i, j, indices[k], l]


for _dtype in [float, wp.transform, wp.spatial_vector]:
    wp.overload(
        _gather_indexed_3d_kernel,
        {"src": wp.array3d[_dtype], "dst": wp.array3d[_dtype]},
    )
    wp.overload(
        _gather_indexed_4d_kernel,
        {"src": wp.array4d[_dtype], "dst": wp.array4d[_dtype]},
    )


# ========================================================================================
# Actuator scatter/gather kernels


def _check_actuator_parameter_shape(actuator: Any, component: Any, name: str, values: Any) -> None:
    """Raise ValueError unless *values* is a 1-D array with one entry per actuator."""
    if values.ndim != 1 or values.shape[0] != actuator.num_actuators:
        raise ValueError(
            f"{type(component).__name__}.{name} has shape {values.shape}; only parameters with one entry per "
            f"actuator ({actuator.num_actuators},) are supported"
        )


@wp.kernel
def _build_actuator_dof_lookup_kernel(actuator_dofs: wp.array[wp.uint32], lookup: wp.array[int]):
    """Scatter ``lookup[actuator_dofs[i]] = i``, skipping DOFs beyond the lookup range.

    ``lookup`` must be filled with -1. If an actuator lists a DOF more than once, the last entry wins.
    """
    i = wp.tid()
    dof = int(actuator_dofs[i])
    if dof < lookup.shape[0]:
        wp.atomic_max(lookup, dof, i)


@wp.kernel
def _map_regular_dofs_to_actuator_kernel(
    lookup: wp.array[int],
    offset: int,
    stride_between_worlds: int,
    stride_within_worlds: int,
    slice_start: int,
    local_indices: wp.array[int],
    use_local_indices: int,
    mapping: wp.array3d[int],
):
    """Gather ``mapping[world, arti, value] = lookup[dof]`` for the view's regular-layout DOF rows."""
    world, arti, value = wp.tid()
    local = slice_start + value
    if use_local_indices != 0:
        local = local_indices[value]
    mapping[world, arti, value] = lookup[offset + world * stride_between_worlds + arti * stride_within_worlds + local]


@wp.kernel
def _map_explicit_dofs_to_actuator_kernel(
    lookup: wp.array[int],
    model_indices: wp.array3d[int],
    mapping: wp.array3d[int],
):
    """Gather ``mapping[world, arti, value] = lookup[model_indices[world, arti, value]]``."""
    world, arti, value = wp.tid()
    mapping[world, arti, value] = lookup[model_indices[world, arti, value]]


@wp.kernel
def _gather_1d_kernel(
    src: Any,
    indices: wp.array[int],
    dst: Any,
):
    """Gather ``dst[tid] = src[indices[tid]]``. Index -1 means skip (leave dst unchanged)."""
    tid = wp.tid()
    idx = indices[tid]
    if idx >= 0:
        dst[tid] = src[idx]


@wp.kernel
def _scatter_masked_2d_kernel(
    values: Any,
    mapping: wp.array[int],
    mask: wp.array[bool],
    cols: int,
    dst: Any,
):
    """Scatter ``dst[mapping[row * cols + col]] = values[row, col]`` where ``mask[row]`` is true.

    Mapping entries of -1 are skipped.
    """
    row, col = wp.tid()
    if mask[row]:
        dst_idx = mapping[row * cols + col]
        if dst_idx >= 0:
            dst[dst_idx] = values[row, col]


# ========================================================================================
# Gather/scatter kernels for layouts addressed through explicit model indices


@wp.kernel
def _gather_explicit_2d_kernel(src: Any, indices: wp.array2d[int], dst: Any):
    world, arti = wp.tid()
    dst[world, arti] = src[indices[world, arti]]


@wp.kernel
def _gather_explicit_3d_kernel(src: Any, indices: wp.array3d[int], dst: Any):
    world, arti, value = wp.tid()
    dst[world, arti, value] = src[indices[world, arti, value]]


@wp.kernel
def _gather_explicit_3d_trailing_kernel(src: Any, indices: wp.array2d[int], dst: Any):
    world, arti, trailing = wp.tid()
    dst[world, arti, trailing] = src[indices[world, arti], trailing]


@wp.kernel
def _gather_explicit_4d_kernel(src: Any, indices: wp.array3d[int], dst: Any):
    world, arti, value, trailing = wp.tid()
    dst[world, arti, value, trailing] = src[indices[world, arti, value], trailing]


@wp.kernel
def _scatter_explicit_2d_world_kernel(values: Any, indices: wp.array2d[int], mask: wp.array[bool], dst: Any):
    world, arti = wp.tid()
    if mask[world]:
        dst[indices[world, arti]] = values[world, arti]


@wp.kernel
def _scatter_explicit_2d_articulation_kernel(values: Any, indices: wp.array2d[int], mask: wp.array2d[bool], dst: Any):
    world, arti = wp.tid()
    if mask[world, arti]:
        dst[indices[world, arti]] = values[world, arti]


@wp.kernel
def _scatter_explicit_3d_world_kernel(values: Any, indices: wp.array3d[int], mask: wp.array[bool], dst: Any):
    world, arti, value = wp.tid()
    if mask[world]:
        dst[indices[world, arti, value]] = values[world, arti, value]


@wp.kernel
def _scatter_explicit_3d_articulation_kernel(values: Any, indices: wp.array3d[int], mask: wp.array2d[bool], dst: Any):
    world, arti, value = wp.tid()
    if mask[world, arti]:
        dst[indices[world, arti, value]] = values[world, arti, value]


@wp.kernel
def _scatter_explicit_3d_trailing_world_kernel(values: Any, indices: wp.array2d[int], mask: wp.array[bool], dst: Any):
    world, arti, trailing = wp.tid()
    if mask[world]:
        dst[indices[world, arti], trailing] = values[world, arti, trailing]


@wp.kernel
def _scatter_explicit_3d_trailing_articulation_kernel(
    values: Any, indices: wp.array2d[int], mask: wp.array2d[bool], dst: Any
):
    world, arti, trailing = wp.tid()
    if mask[world, arti]:
        dst[indices[world, arti], trailing] = values[world, arti, trailing]


@wp.kernel
def _scatter_explicit_4d_world_kernel(values: Any, indices: wp.array3d[int], mask: wp.array[bool], dst: Any):
    world, arti, value, trailing = wp.tid()
    if mask[world]:
        dst[indices[world, arti, value], trailing] = values[world, arti, value, trailing]


@wp.kernel
def _scatter_explicit_4d_articulation_kernel(values: Any, indices: wp.array3d[int], mask: wp.array2d[bool], dst: Any):
    world, arti, value, trailing = wp.tid()
    if mask[world, arti]:
        dst[indices[world, arti, value], trailing] = values[world, arti, value, trailing]


# (index ndim, source ndim) -> gather kernel; (index ndim, source ndim, mask ndim) -> scatter kernel
_EXPLICIT_GATHER_KERNELS = {
    (2, 1): _gather_explicit_2d_kernel,
    (3, 1): _gather_explicit_3d_kernel,
    (2, 2): _gather_explicit_3d_trailing_kernel,
    (3, 2): _gather_explicit_4d_kernel,
}
_EXPLICIT_SCATTER_KERNELS = {
    (2, 1, 1): _scatter_explicit_2d_world_kernel,
    (2, 1, 2): _scatter_explicit_2d_articulation_kernel,
    (3, 1, 1): _scatter_explicit_3d_world_kernel,
    (3, 1, 2): _scatter_explicit_3d_articulation_kernel,
    (2, 2, 1): _scatter_explicit_3d_trailing_world_kernel,
    (2, 2, 2): _scatter_explicit_3d_trailing_articulation_kernel,
    (3, 2, 1): _scatter_explicit_4d_world_kernel,
    (3, 2, 2): _scatter_explicit_4d_articulation_kernel,
}


# NOTE: Python slice objects are not hashable in Python < 3.12, so we use this instead.
class Slice:
    def __init__(self, start=None, stop=None):
        self.start = start
        self.stop = stop

    def __hash__(self):
        return hash((self.start, self.stop))

    def __eq__(self, other):
        return isinstance(other, Slice) and self.start == other.start and self.stop == other.stop

    def __str__(self):
        return f"({self.start}, {self.stop})"

    def get(self):
        return slice(self.start, self.stop)


class FrequencyLayout:
    """Placement of one attribute frequency's selected rows in the model arrays.

    A regular layout addresses row ``offset + world * stride_between_worlds + articulation *
    stride_within_worlds + index`` for each selected ``index``. When the articulations' start rows
    are not regularly spaced within or between worlds, ``model_starts`` gives the absolute start row of each
    ``(world, articulation)`` instead, and attributes are gathered and scattered through
    :meth:`get_model_indices`. When the selected values are not at the same offsets in every
    articulation, ``model_indices`` gives the absolute row of each selected value of each
    ``(world, articulation)`` instead. The stride fields of such a layout describe only the first
    articulations and do not address the others.
    """

    def __init__(
        self,
        offset: int,
        stride_between_worlds: int,
        stride_within_worlds: int,
        value_count: int,
        indices: list[int],
        device,
        *,
        model_starts: np.ndarray | list[list[int]] | None = None,
        model_indices: np.ndarray | None = None,
    ):
        self.offset = offset  # number of values to skip at the beginning of attribute array
        self.stride_between_worlds = stride_between_worlds
        self.stride_within_worlds = stride_within_worlds
        self.value_count = value_count
        self._selected_indices = list(indices)
        self._device = device
        self._model_starts = None if model_starts is None else np.asarray(model_starts, dtype=np.int64)
        # absolute row of every selected value, shaped (world_count, count_per_world, len(indices))
        self._model_value_indices = None if model_indices is None else np.asarray(model_indices, dtype=np.int64)
        self._model_index_cache = {}
        self.slice = None
        self.indices = None
        if len(indices) == 0:
            self.slice = slice(0, 0)
        elif is_contiguous_slice(indices):
            self.slice = slice(indices[0], indices[-1] + 1)
        else:
            self.indices = wp.array(indices, dtype=int, device=device)

    @property
    def is_contiguous(self):
        return self.slice is not None and not self.uses_explicit_model_indices

    @property
    def uses_explicit_model_indices(self) -> bool:
        """Whether attributes are gathered and scattered through absolute model indices."""
        return self._model_starts is not None or self._model_value_indices is not None

    def _local_indices(self, value_slice: Slice | slice | int | None) -> tuple[list[int], bool]:
        """Return the selected value positions and whether the value axis is dropped."""
        if isinstance(value_slice, Slice):
            value_slice = value_slice.get()
        if value_slice is None:
            return self._selected_indices, False
        if isinstance(value_slice, int):
            return [value_slice], True
        if isinstance(value_slice, slice):
            start, stop, step = value_slice.indices(self.value_count)
            if step != 1:
                raise ValueError("ArticulationView attribute slices must have step 1")
            return list(range(start, stop)), False
        raise ValueError(f"Invalid slice type: expected slice or int, got {type(value_slice)}")

    def _selected_positions(self, local_indices: list[int]) -> list[int]:
        """Map value offsets of the first articulation to positions among its selected values."""
        positions = {index: position for position, index in enumerate(self._selected_indices)}
        missing = [index for index in local_indices if index not in positions]
        if missing:
            raise ValueError(
                f"Values {missing} are not selected; this layout addresses only its selected values per articulation"
            )
        return [positions[index] for index in local_indices]

    def get_model_indices(self, value_slice: Slice | slice | int | None = None) -> wp.array2d[int] | wp.array3d[int]:
        """Return the absolute model row of every selected value of an explicit layout.

        Args:
            value_slice: Positions within each articulation's rows, as for an attribute slice.
                ``None`` selects the layout's selected values; an integer drops the value axis.

        Returns:
            An integer array shaped ``(world_count, count_per_world, value_count)``, or
            ``(world_count, count_per_world)`` for an integer ``value_slice``, on the layout's device.

        Raises:
            RuntimeError: If the layout is regular (see ``uses_explicit_model_indices``).
        """
        if not self.uses_explicit_model_indices:
            raise RuntimeError("Explicit model indices are unavailable for this regular layout")
        # native slices are unhashable before Python 3.12
        if isinstance(value_slice, Slice):
            value_slice = value_slice.get()
        key = (value_slice.start, value_slice.stop, value_slice.step) if isinstance(value_slice, slice) else value_slice
        model_indices = self._model_index_cache.get(key)
        if model_indices is None:
            device = wp.get_device(self._device)
            if device.is_cuda and wp.get_stream(device).is_capturing:
                raise RuntimeError(
                    "Explicit model indices for this attribute slice are copied to the device on first access, "
                    "which cannot run during CUDA graph capture. Access the attribute once before capturing."
                )
            local_indices, drop_value_axis = self._local_indices(value_slice)
            if self._model_value_indices is not None:
                host_indices = np.ascontiguousarray(
                    self._model_value_indices[..., self._selected_positions(local_indices)]
                )
            else:
                host_indices = self._model_starts[..., None] + np.asarray(local_indices, dtype=np.int64)
            if drop_value_axis:
                host_indices = host_indices[..., 0]
            model_indices = wp.array(host_indices, dtype=int, device=self._device)
            self._model_index_cache[key] = model_indices
        return model_indices

    def get_absolute_indices(self, world_count: int, count_per_world: int) -> np.ndarray:
        """Return host absolute model rows shaped ``(world_count, count_per_world, selected_value_count)``.

        Works for regular and explicit layouts and does not read device memory.
        """
        selected = np.asarray(self._selected_indices, dtype=np.int64)
        if self._model_value_indices is not None:
            return self._model_value_indices.copy()
        if self.uses_explicit_model_indices:
            return self._model_starts[..., None] + selected
        world_offsets = np.arange(world_count, dtype=np.int64) * self.stride_between_worlds
        articulation_offsets = np.arange(count_per_world, dtype=np.int64) * self.stride_within_worlds
        return self.offset + world_offsets[:, None, None] + articulation_offsets[None, :, None] + selected

    def max_model_index(self, world_count: int, count_per_world: int) -> int:
        """Return the largest absolute model row the layout selects, or -1 if it selects none.

        Computed from host layout metadata only, without reading device memory.
        """
        if not self._selected_indices or world_count == 0 or count_per_world == 0:
            return -1
        if self._model_value_indices is not None:
            return int(self._model_value_indices.max(initial=-1))
        if self._model_starts is not None:
            return int(self._model_starts.max()) + max(self._selected_indices)
        return (
            self.offset
            + (world_count - 1) * self.stride_between_worlds
            + (count_per_world - 1) * self.stride_within_worlds
            + max(self._selected_indices)
        )

    @property
    def selected_value_count(self):
        if self.slice is not None:
            return self.slice.stop - self.slice.start
        else:
            return len(self.indices)

    def is_packed(self, world_count: int, count_per_world: int) -> bool:
        """Return whether selected rows form one contiguous range across all view axes."""
        if not self.is_contiguous:
            return False
        count = self.selected_value_count
        if count == 0:
            return True
        if count_per_world > 1 and self.stride_within_worlds != count:
            return False
        return world_count <= 1 or self.stride_between_worlds == count_per_world * count

    def __str__(self):
        indices = self.indices if self.indices is not None else self.slice
        if self._model_value_indices is not None:
            rows = f"    model_indices: shape {self._model_value_indices.shape}\n"
        elif self._model_starts is not None:
            rows = f"    model_starts: shape {self._model_starts.shape}\n    indices: {indices}\n"
        else:
            rows = (
                f"    offset: {self.offset}\n    stride_between_worlds: {self.stride_between_worlds}\n"
                f"    stride_within_worlds: {self.stride_within_worlds}\n    indices: {indices}\n"
            )
        return f"FrequencyLayout(\n{rows})"


def get_name_from_label(label: str):
    """Return the leaf component of a hierarchical label.

    Args:
        label: Slash-delimited label string (e.g. ``"robot/link1"``).

    Returns:
        The final path component of the label.
    """
    return label.rsplit("/", maxsplit=1)[-1]


def find_matching_ids(
    pattern: str | list[str] | re.Pattern[str] | list[int],
    labels: list[str],
    world_ids,
    world_count: int,
) -> tuple[list[list[int]], list[int]]:
    matching_ids = match_labels(labels, pattern)

    if isinstance(pattern, list) and pattern and isinstance(pattern[0], int):
        # Views derive their layouts from model order. String patterns already produce this order.
        for idx in range(1, len(matching_ids)):
            if matching_ids[idx] <= matching_ids[idx - 1]:
                raise ValueError("Selection indices must be unique and in ascending order")
        if matching_ids[0] < 0 or matching_ids[-1] >= len(labels):
            raise ValueError(f"Selection indices must be in range [0, {len(labels)})")

    grouped_ids = [[] for _ in range(world_count)]  # ids grouped by world (exclude world -1)
    global_ids = []  # ids in world -1
    for idx in matching_ids:
        world = world_ids[idx]
        if world == -1:
            global_ids.append(idx)
        elif world >= 0 and world < world_count:
            grouped_ids[world].append(idx)
        else:
            raise ValueError(f"World index out of range: {world}")
    return grouped_ids, global_ids


def match_labels(labels: list[str], pattern: str | list[str] | re.Pattern[str] | list[int]) -> list[int]:
    """Find indices of elements in ``labels`` that match ``pattern``.

    See :ref:`label-matching` for the pattern syntax accepted across Newton APIs.

    Args:
        labels: List of label strings to match against.
        pattern: Glob string, list of glob strings, compiled string regular expression,
            or list of integer indices. Regular expressions use full matching. Integer
            indices are returned as-is.

    Returns:
        Unique list of matching indices, or ``pattern`` itself for ``list[int]``.

    Raises:
        TypeError: If the selector type is unsupported or list elements are not all
            strings or all integers.
    """
    if isinstance(pattern, str):
        return [idx for idx, label in enumerate(labels) if fnmatch(label, pattern)]

    if isinstance(pattern, re.Pattern):
        return [idx for idx, label in enumerate(labels) if pattern.fullmatch(label) is not None]

    if not isinstance(pattern, list):
        raise TypeError(
            "Expected a glob string, list of glob strings, compiled string pattern, "
            f"or list of int indices, got: {type(pattern)}"
        )

    if len(pattern) == 0:
        return pattern

    validation_failure = False

    if isinstance(pattern[0], int):
        # fast path for list[int]
        for item in pattern:
            if not isinstance(item, int):
                validation_failure = True
                break
        if not validation_failure:
            return pattern
    elif all(isinstance(item, str) for item in pattern):
        return [idx for idx, label in enumerate(labels) if any(fnmatch(label, item) for item in pattern)]

    types = {type(item).__name__ for item in pattern}
    raise TypeError(f"Expected a list of str patterns or a list of int indices, got: {', '.join(sorted(types))}")


def all_equal(values):
    return all(x == values[0] for x in values)


def _uniform_value(values):
    """Return the common value of a NumPy array as a Python scalar, or ``None`` if values differ."""
    return values[0].item() if np.all(values == values[0]) else None


def _ragged_arange(starts, counts):
    """Return the group and value of each entry in the concatenated ranges ``[start, start + count)``."""
    groups = np.repeat(np.arange(len(counts)), counts)
    return groups, np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(len(groups))


def _select_positions(positions, selected):
    """Map template positions to their index in ``selected``, or -1 if not selected."""
    if selected is None:
        return positions
    lookup = np.full(max(int(positions.max(initial=-1)), max(selected, default=-1)) + 1, -1)
    lookup[selected] = np.arange(len(selected))
    return lookup[positions]


def _check_layout(
    slots, offsets, owners, origins, world_count, count_per_world, device, homogeneous, explicit_values=False
):
    """Check one frequency of every selected articulation against the first one.

    Each articulation (slot) must select the same number of values, with the same offsets from its
    origin and the same owning joint or link. Origins that are not uniformly strided, within or between
    worlds, yield a layout with explicit model indices, or, with ``homogeneous``, make the frequency
    unavailable.

    With ``explicit_values``, matching counts and owners suffice: when the offsets differ between
    articulations or the origins are irregular within worlds, the layout records the absolute row
    of every selected value instead. With ``homogeneous``, these rows must repeat in every world at a
    uniform stride; otherwise the frequency is unavailable.

    Returns:
        The layout, or ``None`` with the reason it is unavailable, and whether selected counts match.
    """
    slot_count = len(origins)
    counts = np.bincount(slots, minlength=slot_count)
    count = int(counts[0])
    failed = counts != count
    uniform_count = not failed.any()
    reasons = [] if uniform_count else ["selected count differs between articulations"]
    offset_mismatch = False
    if uniform_count:
        slot_offsets = offsets.reshape(slot_count, count)
        owner_mismatch = (owners.reshape(slot_count, count) != owners[:count]).any(axis=1)
        offset_mismatch = (slot_offsets != slot_offsets[0]).any(axis=1)
        failed = owner_mismatch if explicit_values else owner_mismatch | offset_mismatch
        offset_mismatch = bool(offset_mismatch.any())
        if failed.any():
            reasons.append("selected values or their owners differ between articulations")
    # rows can be addressed one value at a time when only their offsets or origins are irregular
    index_values = explicit_values and not reasons
    grid = origins.reshape(world_count, count_per_world)
    between = int(grid[1, 0] - grid[0, 0]) if world_count > 1 else 0
    within = int(grid[0, 1] - grid[0, 0]) if count_per_world > 1 else 0
    model_starts = None
    model_indices = None
    if count:
        within_offsets = within * np.arange(count_per_world)
        misplaced = grid != grid[0, 0] + between * np.arange(world_count)[:, None] + within_offsets
        regular_within = np.array_equal(grid - grid[:, :1], np.broadcast_to(within_offsets, grid.shape))
        if index_values and (offset_mismatch or not regular_within):
            # e.g. shapes of other bodies interleaved differently between the selected ones
            model_indices = (origins[:, None] + offsets.reshape(slot_count, count)).reshape(
                world_count, count_per_world, count
            )
            if homogeneous:
                periodic = model_indices == model_indices[0] + between * np.arange(world_count)[:, None, None]
                irregular_worlds = ~periodic.all(axis=(1, 2))
                if irregular_worlds.any():
                    reasons.append("selected rows differ between worlds")
                    failed |= np.repeat(irregular_worlds, count_per_world)
        elif misplaced.any():
            if not homogeneous:
                # irregular origins (e.g. other articulations between or among the selected ones):
                # address every articulation's rows through explicit model indices
                model_starts = grid
            else:
                reasons.append("start indices are not uniformly strided")
                failed |= misplaced.ravel()
    if reasons:
        world, articulation = divmod(int(np.argmax(failed)), count_per_world)
        return None, f"{'; '.join(reasons)} (first at world {world}, articulation {articulation})", uniform_count
    offsets = offsets[:count].tolist()
    extent = offsets[-1] + 1 if offsets else 0
    # Size-1 axes are never stepped, but Warp only reports packed strides as contiguous.
    if count_per_world == 1:
        within = extent
    if world_count == 1:
        between = within * count_per_world
    layout = FrequencyLayout(
        int(grid[0, 0]),
        between,
        within,
        extent,
        offsets,
        device,
        model_starts=model_starts,
        model_indices=model_indices,
    )
    return layout, None, True


def _validate_layouts(
    model,
    articulation_ids,
    articulation_start,
    articulation_end,
    joint_articulation,
    joint_child,
    joint_q_start,
    joint_qd_start,
    shape_body,
    selected_joints,
    selected_links,
    include_loop_closing_joints,
    homogeneous,
):
    """Check each frequency layout of the selected articulations independently.

    ``articulation_ids`` has shape ``(world_count, count_per_world)``. ``selected_joints`` and
    ``selected_links`` are template positions, or ``None`` to select all
    positions of every articulation. Links are the children of the joints an articulation owns.
    With ``homogeneous``, layouts must repeat in every world at a uniform stride.

    Returns:
        The :func:`_check_layout` result for each built-in frequency and for the root joint,
        coordinates, and DOFs (keys ``"root_joint"``, ``"root_coord"``, and ``"root_dof"``).
    """
    world_count, count_per_world = articulation_ids.shape
    ids = articulation_ids.ravel()
    slot_count = len(ids)
    begins = articulation_start[ids]
    ends = articulation_start[ids + 1] if include_loop_closing_joints else articulation_end[ids]
    zeros = np.zeros(slot_count, dtype=int)

    def check(slots, offsets, owners, origins, explicit_values=False):
        return _check_layout(
            slots, offsets, owners, origins, world_count, count_per_world, model.device, homogeneous, explicit_values
        )

    def selected_origins(slots, rows, fallback):
        """Return each slot's first selected row, retaining its fallback when no rows are selected."""
        origins = np.asarray(fallback).copy()
        if len(rows):
            sentinel = np.iinfo(origins.dtype).max
            candidates = np.full(slot_count, sentinel, dtype=origins.dtype)
            np.minimum.at(candidates, slots, rows)
            present = candidates != sentinel
            origins[present] = candidates[present]
        return origins

    slots, positions = _ragged_arange(zeros, ends - begins)
    owners = _select_positions(positions, selected_joints)
    selected = owners >= 0
    slots, positions, owners = slots[selected], positions[selected], owners[selected]
    results = {AttributeFrequency.JOINT: check(slots, positions, owners, begins)}
    joints = begins[slots] + positions
    for frequency, starts in (
        (AttributeFrequency.JOINT_DOF, joint_qd_start),
        (AttributeFrequency.JOINT_COORD, joint_q_start),
    ):
        entries, rows = _ragged_arange(starts[joints], starts[joints + 1] - starts[joints])
        value_slots = slots[entries]
        origins = selected_origins(value_slots, rows, starts[begins])
        results[frequency] = check(value_slots, rows - origins[value_slots], owners[entries], origins)

    root_slots = np.arange(slot_count)
    root_origins = selected_origins(root_slots, begins, begins)
    results["root_joint"] = check(root_slots, begins - root_origins, zeros, root_origins)
    for key, starts in (("root_coord", joint_q_start), ("root_dof", joint_qd_start)):
        fallback = starts[begins]
        entries, rows = _ragged_arange(fallback, starts[begins + 1] - fallback)
        origins = selected_origins(entries, rows, fallback)
        results[key] = check(entries, rows - origins[entries], np.zeros_like(entries), origins)

    slot_of = np.full(len(articulation_start), -1)
    slot_of[ids] = np.arange(slot_count)
    owned = np.flatnonzero((joint_articulation >= 0) & (joint_child >= 0))
    owned = owned[slot_of[joint_articulation[owned]] >= 0]
    keys = np.sort(slot_of[joint_articulation[owned]] * model.body_count + joint_child[owned])
    link_slots, links = np.divmod(keys[np.diff(keys, prepend=-1) != 0], model.body_count)
    counts = np.bincount(link_slots, minlength=slot_count)
    link_origins = np.full(slot_count, model.body_count)
    np.minimum.at(link_origins, link_slots, links)
    owners = _select_positions(np.arange(len(links)) - (np.cumsum(counts) - counts)[link_slots], selected_links)
    selected = owners >= 0
    selected_link_slots = link_slots[selected]
    selected_link_rows = links[selected]
    selected_link_origins = selected_origins(selected_link_slots, selected_link_rows, link_origins)
    results[AttributeFrequency.BODY] = check(
        selected_link_slots,
        selected_link_rows - selected_link_origins[selected_link_slots],
        owners[selected],
        selected_link_origins,
    )

    # shapes belong to the articulation that owns their link and are ordered by ID within it; other
    # shapes may be interleaved between them differently in each articulation, so matching shape counts
    # and owning links suffice and irregular rows are addressed one by one
    link_slot = np.full(model.body_count, -1)
    link_slot[links] = link_slots
    link_owner = np.full(model.body_count, -1)
    link_owner[links[selected]] = owners[selected]
    shapes = np.flatnonzero(shape_body >= 0)
    shapes = shapes[link_slot[shape_body[shapes]] >= 0]
    shapes = shapes[np.argsort(link_slot[shape_body[shapes]], kind="stable")]
    shape_slots = link_slot[shape_body[shapes]]
    shape_origins = np.full(slot_count, model.shape_count)
    np.minimum.at(shape_origins, shape_slots, shapes)
    owners = link_owner[shape_body[shapes]]
    selected = owners >= 0
    selected_shape_slots = shape_slots[selected]
    selected_shapes = shapes[selected]
    selected_shape_origins = selected_origins(selected_shape_slots, selected_shapes, shape_origins)
    results[AttributeFrequency.SHAPE] = check(
        selected_shape_slots,
        selected_shapes - selected_shape_origins[selected_shape_slots],
        owners[selected],
        selected_shape_origins,
        explicit_values=True,
    )
    return results


def is_contiguous_slice(indices):
    n = len(indices)
    if n > 1:
        for i in range(1, n):
            if indices[i] != indices[i - 1] + 1:
                return False
    return True


class ArticulationView:
    """
    ArticulationView provides a flexible interface for selecting and manipulating
    subsets of articulations and their joints, links, and shapes within a Model.
    It supports pattern-based selection, inclusion/exclusion filters, and convenient
    attribute access and modification for simulation and control. By default,
    construction fails when any selected data cannot share one batched layout. Shapes
    interleaved with or appended after other shapes share one through explicit model indices
    when every match has the same shape count and owning links and the rows repeat in every world.
    Set ``homogeneous=False`` to keep using the data that does share a layout.

    With ``homogeneous=False``, public metadata is ``None`` when it cannot
    describe every selected articulation consistently:

    - A frequency count and its corresponding names and labels are ``None`` when
      selected counts differ.
    - ``joint_dof_counts``, ``joint_coord_counts``, and ``link_shapes`` are ``None``
      when one of the layouts needed for that relationship is unavailable.
    - A ``*_contiguous`` flag is ``None`` when its frequency layout is unavailable;
      otherwise it reports whether the selected rows form one contiguous range across
      all selected articulations and worlds.
    - ``root_joint_type``, ``is_fixed_base``, and ``is_floating_base`` are ``None``
      when that root metadata differs. Non-``None`` root metadata does not guarantee
      root access when the root coordinate or DOF layout differs.
    - A value in ``custom_frequency_counts`` and ``custom_frequency_labels`` is
      ``None`` when custom row counts differ. The corresponding tendon compatibility
      aliases follow those values.

    This is useful in RL and batched simulation workflows where a single policy or
    control routine operates on many parallel environments with consistent tensor shapes.

    Custom frequencies that declare articulation ownership through
    :class:`~newton.ModelBuilder.CustomFrequency` are exposed through the same
    :meth:`get_attribute` and :meth:`set_attribute` interface as built-in frequencies.

    Methods that select articulations with a mask support per-world Boolean masks
    with shape ``(world_count,)`` and per-articulation Boolean masks with shape
    ``(world_count, count_per_world)``. Per-world masks select all articulations
    in each selected world. :meth:`set_actuator_parameter` accepts only the
    per-world layout. Masks provided as Warp arrays must be on the view's device.

    With ``homogeneous=False``, the view's world axis holds only the model worlds that contain matching
    articulations, in model order, so worlds holding other articulations are skipped
    (``is_sparse``). ``world_ids`` maps each view world to its model world, and
    masks and returned arrays use the view's world axis. When the selected articulations'
    rows are not regularly spaced within or between worlds, for example when other
    articulations sit between them, the affected attributes are addressed through explicit
    absolute model indices (``uses_explicit_model_indices``).

    Getters may return a copy instead of a view of the source array, for example when a joint or link filter leaves
    gaps in the selection or rows are addressed through explicit model indices. Write changes back with the matching
    setter.

    Example:

    .. code-block:: python

        import re

        import newton

        view = newton.selection.ArticulationView(model, pattern="robot*")
        q = view.get_dof_positions(state)
        q_np = q.numpy()
        q_np[..., 0] = 0.0
        view.set_dof_positions(state, q_np)

        regex_view = newton.selection.ArticulationView(
            model,
            pattern=re.compile(r"/World/envs/env_[0-9]+/Robot_(A|B|C)"),
            include_links=re.compile(r"(LF|RF)_FOOT"),
        )

    The ``pattern``, ``include_joints``, ``exclude_joints``, ``include_links``,
    and ``exclude_links`` parameters accept label patterns or integer indices — see
    :ref:`label-matching`. ``pattern`` is matched against full articulation labels.
    Joint and link filters are matched against the final path component of each label.
    Their matches select template positions in every articulation, so a different
    joint or link order can select different labels in later articulations.

    Args:
        model: The model containing the articulations.
        pattern: Glob pattern, list of glob patterns, compiled regular-expression pattern,
            or list of absolute articulation indices. Regular expressions use full matching.
            Indices must be unique and in ascending order.
        include_joints: Glob pattern, list of glob patterns, compiled regular-expression
            pattern, or list of joint indices to include. Integer indices must be in
            ascending order.
        exclude_joints: Glob pattern, list of glob patterns, compiled regular-expression
            pattern, or list of joint indices to exclude.
        include_links: Glob pattern, list of glob patterns, compiled regular-expression
            pattern, or list of link indices to include. Integer indices must be in
            ascending order.
        exclude_links: Glob pattern, list of glob patterns, compiled regular-expression
            pattern, or list of link indices to exclude.
        include_joint_types: List of joint types to include.
        exclude_joint_types: List of joint types to exclude.
        include_loop_closing_joints: If True, include converted loop-closing joints.
        homogeneous: If True, require matches in every world, the same layout of every frequency
            for every match, and a fixed stride between worlds. Shapes interleaved with or appended
            after other shapes are addressed through explicit model indices when every match has the
            same shape count and owning links and the rows repeat in every world. If False, allow sparse
            views and irregular layouts, and make frequencies whose layout differs between matches unavailable.
        allow_partial_layouts: Deprecated; use ``homogeneous=False`` instead. If True,
            construct the view when only some selected data has a common layout. Access
            to data without a common layout raises :class:`AttributeError`. If given, it overrides
            ``homogeneous`` with ``not allow_partial_layouts``; combining ``allow_partial_layouts=False`` with
            ``homogeneous=False`` raises :class:`ValueError`.
        verbose: If True, logs selection summary.

    .. deprecated:: 1.8
        ``allow_partial_layouts`` is deprecated. Use ``homogeneous=False`` instead,
        which allows both sparse views and access to individual frequencies that share
        a common layout, when others don't.
    """

    def __init__(
        self,
        model: Model,
        pattern: str | list[str] | re.Pattern[str] | list[int],
        *,
        include_joints: str | list[str] | re.Pattern[str] | list[int] | None = None,
        exclude_joints: str | list[str] | re.Pattern[str] | list[int] | None = None,
        include_links: str | list[str] | re.Pattern[str] | list[int] | None = None,
        exclude_links: str | list[str] | re.Pattern[str] | list[int] | None = None,
        include_joint_types: list[int] | None = None,
        exclude_joint_types: list[int] | None = None,
        include_loop_closing_joints: bool = False,
        homogeneous: bool = True,
        verbose: bool | None = None,
        allow_partial_layouts: bool | None = None,
    ):
        if allow_partial_layouts is not None:
            warnings.warn(
                "`allow_partial_layouts` is deprecated. Use `homogeneous` instead.",
                NewtonDeprecationWarning,
                stacklevel=2,
            )
            if not homogeneous and not allow_partial_layouts:
                raise ValueError("`homogeneous=False` implies `allow_partial_layouts=True`.")
            homogeneous = not allow_partial_layouts
            del allow_partial_layouts

        self.model = model
        self.device = model.device
        # Per-view caches. Sources and actuators are held weakly, so the view does not keep them alive.
        self._attribute_array_cache = weakref.WeakKeyDictionary()
        self._actuator_dof_mapping_cache = weakref.WeakKeyDictionary()

        if verbose is None:
            verbose = wp.config.log_level <= wp.LOG_DEBUG

        for parameter_name, indices in (("include_joints", include_joints), ("include_links", include_links)):
            if (
                isinstance(indices, list)
                and all(isinstance(index, int) for index in indices)
                and any(indices[i] < indices[i - 1] for i in range(1, len(indices)))
            ):
                raise ValueError(f"ArticulationView({parameter_name}=...) indices must be in ascending order")

        # FIXME: avoid/reduce this readback?
        model_articulation_start = model.articulation_start.numpy()
        model_articulation_end = model.articulation_end.numpy()
        model_articulation_world = model.articulation_world.numpy()
        model_joint_type = model.joint_type.numpy()
        model_joint_child = model.joint_child.numpy()
        model_joint_q_start = model.joint_q_start.numpy()
        model_joint_qd_start = model.joint_qd_start.numpy()
        model_joint_articulation = model.joint_articulation.numpy()
        model_shape_body = model.shape_body.numpy()

        # get articulation ids grouped by world
        articulation_ids, global_articulation_ids = find_matching_ids(
            pattern, model.articulation_label, model_articulation_world, model.world_count
        )

        # The view's world axis holds only the worlds that contain matching articulations, in model order;
        # ``world_ids`` maps it back to model worlds. Worlds holding other articulations are skipped.
        articulation_count = sum(len(ids) for ids in articulation_ids)
        selected_world_ids = [world_id for world_id, ids in enumerate(articulation_ids) if ids]

        # can't mix global and per-world articulations in the same view
        if articulation_count > 0 and global_articulation_ids:
            raise ValueError(
                f"Articulation pattern '{pattern}' matches global and per-world articulations, which is currently not supported"
            )

        # handle scenes with only global articulations
        if articulation_count == 0 and global_articulation_ids:
            articulation_count = len(global_articulation_ids)
            selected_world_ids = [-1]
            articulation_ids = [global_articulation_ids]
        else:
            articulation_ids = [articulation_ids[world_id] for world_id in selected_world_ids]

        if articulation_count == 0:
            raise KeyError(f"No articulations matching pattern '{pattern}'")

        is_sparse = selected_world_ids not in ([-1], list(range(model.world_count)))
        if homogeneous and is_sparse:
            raise ValueError(f"Articulation pattern '{pattern}' does not match articulations in every world")

        counts_per_world = [len(ids) for ids in articulation_ids]
        if not all_equal(counts_per_world):
            raise ValueError("Varying articulation counts per selected world are not supported")

        world_count = len(selected_world_ids)
        count_per_world = counts_per_world[0]

        # use the first articulation as a "template"
        arti_0 = articulation_ids[0][0]

        arti_joint_ids = []
        arti_joint_names = []
        arti_joint_types = []
        arti_link_ids = []
        arti_link_names = []
        arti_link_labels = []
        arti_joint_labels = []
        arti_shape_ids = []
        arti_shape_names = []
        arti_shape_labels = []

        # gather joint info
        arti_joint_begin = int(model_articulation_start[arti_0])
        if include_loop_closing_joints:
            arti_joint_end = int(model_articulation_start[arti_0 + 1])
        else:
            arti_joint_end = int(model_articulation_end[arti_0])
        arti_joint_count = arti_joint_end - arti_joint_begin
        arti_joint_dof_begin = int(model_joint_qd_start[arti_joint_begin])
        arti_joint_coord_begin = int(model_joint_q_start[arti_joint_begin])
        for joint_id in range(arti_joint_begin, arti_joint_end):
            # joint_id = arti_joint_begin + idx
            arti_joint_ids.append(joint_id)
            arti_joint_labels.append(model.joint_label[joint_id])
            arti_joint_names.append(get_name_from_label(model.joint_label[joint_id]))
            arti_joint_types.append(model_joint_type[joint_id])
            if model_joint_articulation[joint_id] == arti_0:
                arti_link_ids.append(int(model_joint_child[joint_id]))

        # use link order as they appear in the model
        arti_link_ids = sorted(set(arti_link_ids))
        arti_link_count = len(arti_link_ids)
        for link_id in arti_link_ids:
            arti_link_labels.append(model.body_label[link_id])
            arti_link_names.append(get_name_from_label(model.body_label[link_id]))
            arti_shape_ids.extend(model.body_shapes[link_id])

        # use shape order as they appear in the model
        shape_id_to_index = {}
        for shape_idx, shape_id in enumerate(sorted(arti_shape_ids)):
            shape_id_to_index[shape_id] = shape_idx
            arti_shape_labels.append(model.shape_label[shape_id])
            arti_shape_names.append(get_name_from_label(model.shape_label[shape_id]))

        joint_dof_offset = arti_joint_dof_begin
        joint_coord_offset = arti_joint_coord_begin

        # create joint inclusion set
        if include_joints is None and include_joint_types is None:
            joint_include_indices = set(range(arti_joint_count))
        else:
            joint_include_indices = set()
            if include_joints is not None:
                matching_joint_indices = match_labels(arti_joint_names, include_joints)
                for index in matching_joint_indices:
                    if index < 0 or index >= arti_joint_count:
                        raise ValueError(
                            f"include_joints indices must be in range [0, {arti_joint_count}), got {index}"
                        )
                joint_include_indices.update(matching_joint_indices)
            if include_joint_types is not None:
                for idx in range(arti_joint_count):
                    if arti_joint_types[idx] in include_joint_types:
                        joint_include_indices.add(idx)

        # create joint exclusion set
        joint_exclude_indices = set()
        if exclude_joints is not None:
            joint_exclude_indices.update(
                idx for idx in match_labels(arti_joint_names, exclude_joints) if 0 <= idx < arti_joint_count
            )
        if exclude_joint_types is not None:
            for idx in range(arti_joint_count):
                if arti_joint_types[idx] in exclude_joint_types:
                    joint_exclude_indices.add(idx)

        # create link inclusion set
        if include_links is None:
            link_include_indices = set(range(arti_link_count))
        else:
            matching_link_indices = match_labels(arti_link_names, include_links)
            for index in matching_link_indices:
                if index < 0 or index >= arti_link_count:
                    raise ValueError(f"include_links indices must be in range [0, {arti_link_count}), got {index}")
            link_include_indices = set(matching_link_indices)

        # create link exclusion set
        link_exclude_indices = set()
        if exclude_links is not None:
            link_exclude_indices.update(
                idx for idx in match_labels(arti_link_names, exclude_links) if 0 <= idx < arti_link_count
            )

        # compute selected indices
        selected_joint_indices = sorted(joint_include_indices - joint_exclude_indices)
        selected_link_indices = sorted(link_include_indices - link_exclude_indices)
        # without filters, every joint and link of each articulation is selected, not only template positions
        all_joints = include_joints is None and include_joint_types is None and not joint_exclude_indices
        all_links = include_links is None and not link_exclude_indices

        self.joint_names: list[str] | None = []
        self.joint_labels: list[str] | None = []
        self.joint_dof_names: list[str] | None = []
        self.joint_dof_counts: list[int] | None = []
        self.joint_coord_names: list[str] | None = []
        self.joint_coord_counts: list[int] | None = []
        self.link_names: list[str] | None = []
        self.link_labels: list[str] | None = []
        self.link_shapes: list[list[int]] | None = []
        self.shape_names: list[str] | None = []
        self.shape_labels: list[str] | None = []

        # populate info for selected joints and dofs
        selected_joint_dof_indices = []
        selected_joint_coord_indices = []
        for joint_idx in selected_joint_indices:
            joint_id = arti_joint_ids[joint_idx]
            joint_name = arti_joint_names[joint_idx]
            self.joint_names.append(joint_name)
            self.joint_labels.append(arti_joint_labels[joint_idx])
            # joint dofs
            dof_begin = int(model_joint_qd_start[joint_id])
            dof_end = int(model_joint_qd_start[joint_id + 1])
            dof_count = dof_end - dof_begin
            self.joint_dof_counts.append(dof_count)
            if dof_count == 1:
                self.joint_dof_names.append(joint_name)
                selected_joint_dof_indices.append(dof_begin - joint_dof_offset)
            elif dof_count > 1:
                for dof in range(dof_count):
                    self.joint_dof_names.append(f"{joint_name}:{dof}")
                    selected_joint_dof_indices.append(dof_begin + dof - joint_dof_offset)
            # joint coords
            coord_begin = int(model_joint_q_start[joint_id])
            coord_end = int(model_joint_q_start[joint_id + 1])
            coord_count = coord_end - coord_begin
            self.joint_coord_counts.append(coord_count)
            if coord_count == 1:
                self.joint_coord_names.append(joint_name)
                selected_joint_coord_indices.append(coord_begin - joint_coord_offset)
            elif coord_count > 1:
                for coord in range(coord_count):
                    self.joint_coord_names.append(f"{joint_name}:{coord}")
                    selected_joint_coord_indices.append(coord_begin + coord - joint_coord_offset)

        # populate info for selected links and shapes
        selected_shape_indices = []
        shape_link_idx = {}  # map arti_shape_idx to local link index in the view
        for link_idx, arti_link_idx in enumerate(selected_link_indices):
            body_id = arti_link_ids[arti_link_idx]
            self.link_names.append(arti_link_names[arti_link_idx])
            self.link_labels.append(arti_link_labels[arti_link_idx])
            shape_ids = model.body_shapes[body_id]
            for shape_id in shape_ids:
                arti_shape_idx = shape_id_to_index[shape_id]
                selected_shape_indices.append(arti_shape_idx)
                shape_link_idx[arti_shape_idx] = link_idx
            self.link_shapes.append([])

        selected_shape_indices = sorted(selected_shape_indices)
        for shape_idx, arti_shape_idx in enumerate(selected_shape_indices):
            self.shape_names.append(arti_shape_names[arti_shape_idx])
            self.shape_labels.append(arti_shape_labels[arti_shape_idx])
            link_idx = shape_link_idx[arti_shape_idx]
            self.link_shapes[link_idx].append(shape_idx)

        # selection counts
        self.count = articulation_count
        self.world_count = world_count
        self.count_per_world = count_per_world
        self.joint_count: int | None = len(selected_joint_indices)
        self.joint_dof_count: int | None = len(selected_joint_dof_indices)
        self.joint_coord_count: int | None = len(selected_joint_coord_indices)
        self.link_count: int | None = len(selected_link_indices)
        self.shape_count: int | None = len(selected_shape_indices)

        # TODO: document the layout conventions and requirements
        #
        # |ooXXXoXXXoXXXooo|ooXXXoXXXoXXXooo|ooXXXoXXXoXXXooo|ooXXXoXXXoXXXooo|
        # |  ^   ^   ^     |  ^   ^   ^     |  ^   ^   ^     |  ^   ^   ^     |
        #
        articulation_id_grid = np.asarray(articulation_ids)
        validations = _validate_layouts(
            model,
            articulation_id_grid,
            model_articulation_start,
            model_articulation_end,
            model_joint_articulation,
            model_joint_child,
            model_joint_q_start,
            model_joint_qd_start,
            model_shape_body,
            None if all_joints else selected_joint_indices,
            None if all_links else selected_link_indices,
            include_loop_closing_joints,
            homogeneous,
        )
        frequencies = (
            AttributeFrequency.JOINT,
            AttributeFrequency.JOINT_DOF,
            AttributeFrequency.JOINT_COORD,
            AttributeFrequency.BODY,
            AttributeFrequency.SHAPE,
        )
        self.frequency_layouts = {f: validations[f][0] for f in frequencies if validations[f][0] is not None}
        self._unavailable_reasons = {f: validations[f][1] for f in frequencies if validations[f][1] is not None}

        root_ids = model_articulation_start[articulation_id_grid.ravel()]
        end_ids = model_articulation_end[articulation_id_grid.ravel()]
        self._eval_joint_count = int(np.max(end_ids - root_ids))
        self._eval_dof_count = int(np.max(model_joint_qd_start[end_ids] - model_joint_qd_start[root_ids]))
        root_types = model_joint_type[root_ids]
        root_is_fixed = model_joint_qd_start[root_ids + 1] == model_joint_qd_start[root_ids]
        root_is_floating = np.isin(root_types, (JointType.FREE, JointType.DISTANCE))
        # fixed base means that all linear and angular degrees of freedom are locked at the root
        self.is_fixed_base: bool | None = _uniform_value(root_is_fixed)
        # floating base means that all linear and angular degrees of freedom are unlocked at the root
        # (though there might be constraints like distance)
        self.is_floating_base: bool | None = _uniform_value(root_is_floating)
        self.root_joint_type: int | None = _uniform_value(root_types)
        # root transforms and velocities, addressed through the root joint's own layout
        root_keys = ("root_coord", "root_dof") if self.is_floating_base else ("root_joint",)
        self._root_layouts = [validations[key][0] for key in root_keys]
        if self.is_floating_base is None:
            self._root_unavailable_reason = "selected articulations use different root behavior"
        else:
            self._root_unavailable_reason = "; ".join(validations[k][1] for k in root_keys if validations[k][1]) or None

        if homogeneous:
            for frequency, reason in self._unavailable_reasons.items():
                raise ValueError(f"Articulation {frequency.name} layout is unavailable: {reason}")
            if self._root_unavailable_reason or self.root_joint_type is None or self.is_fixed_base is None:
                reason = self._root_unavailable_reason or "root metadata differs"
                raise ValueError(f"Articulation root layout is unavailable: {reason}")

        # counts and names are unknown where selected counts differ, relationships where either layout is unavailable
        for frequency, names in (
            (AttributeFrequency.JOINT, ("joint_count", "joint_names", "joint_labels")),
            (AttributeFrequency.JOINT_DOF, ("joint_dof_count", "joint_dof_names")),
            (AttributeFrequency.JOINT_COORD, ("joint_coord_count", "joint_coord_names")),
            (AttributeFrequency.BODY, ("link_count", "link_names", "link_labels")),
            (AttributeFrequency.SHAPE, ("shape_count", "shape_names", "shape_labels")),
        ):
            if not validations[frequency][2]:
                for name in names:
                    setattr(self, name, None)
        for name, related in (
            ("joint_dof_counts", (AttributeFrequency.JOINT, AttributeFrequency.JOINT_DOF)),
            ("joint_coord_counts", (AttributeFrequency.JOINT, AttributeFrequency.JOINT_COORD)),
            ("link_shapes", (AttributeFrequency.BODY, AttributeFrequency.SHAPE)),
        ):
            if not all(frequency in self.frequency_layouts for frequency in related):
                setattr(self, name, None)

        # Build layouts for every custom frequency that declares per-row
        # articulation ownership on the model.
        self.custom_frequency_counts: dict[str, int | None] = {}
        self.custom_frequency_labels: dict[str, list[str] | None] = {}
        slot_ids = np.asarray(articulation_ids).ravel()
        for frequency, owner_array in model.custom_frequency_articulation.items():
            # each selected articulation's rows, in row order: one sort over all rows instead of a loop
            owners = owner_array.numpy()
            owned = np.flatnonzero(owners >= 0)
            if owned.size == 0:
                self.custom_frequency_counts[frequency] = 0
                self.custom_frequency_labels[frequency] = []
                continue
            grouped = owned[np.argsort(owners[owned], kind="stable")]
            owner_ids, group_starts, group_counts = np.unique(owners[grouped], return_index=True, return_counts=True)
            group = np.searchsorted(owner_ids, slot_ids).clip(max=max(len(owner_ids) - 1, 0))
            found = owner_ids[group] == slot_ids if len(owner_ids) else np.zeros(len(slot_ids), dtype=bool)
            slot_counts = np.where(found, group_counts[group] if len(owner_ids) else 0, 0)
            if not np.all(slot_counts == slot_counts[0]):
                row_counts = slot_counts.reshape(world_count, count_per_world).tolist()
                reason = f"Articulations have different row counts for custom frequency '{frequency}': {row_counts}"
                if homogeneous:
                    raise ValueError(reason)
                self._unavailable_reasons[frequency] = reason
                self.custom_frequency_counts[frequency] = None
                self.custom_frequency_labels[frequency] = None
                continue

            value_count = int(slot_counts[0])
            self.custom_frequency_counts[frequency] = value_count
            self.custom_frequency_labels[frequency] = []
            if value_count == 0:
                continue

            rows = grouped[group_starts[group][:, None] + np.arange(value_count)]
            template_rows = rows[0]
            offset = int(template_rows[0])
            selected_indices = (template_rows - offset).tolist()
            # The addressable extent includes gaps between selected rows.
            value_extent = int(template_rows[-1]) - offset + 1
            starts = rows[:, 0].reshape(world_count, count_per_world)
            reason = None
            model_starts = None

            if count_per_world > 1:
                inner_strides = np.diff(starts, axis=1)
                if np.any(inner_strides != inner_strides[0, 0]):
                    if homogeneous:
                        reason = (
                            f"Custom frequency '{frequency}' has non-uniform strides within worlds, "
                            "which requires `homogeneous=False`"
                        )
                    else:
                        # irregular articulation origins are addressed through explicit model indices
                        model_starts = starts.tolist()
                inner_stride = int(inner_strides[0, 0])
            else:
                inner_stride = value_extent

            if world_count > 1:
                outer_strides = np.diff(starts[:, 0])
                if np.any(outer_strides != outer_strides[0]):
                    if homogeneous:
                        reason = (
                            f"Custom frequency '{frequency}' has non-uniform strides between worlds, "
                            "which requires `homogeneous=False`"
                        )
                    else:
                        # irregular world origins are addressed through explicit model indices
                        model_starts = starts.tolist()
                outer_stride = int(outer_strides[0])
            else:
                outer_stride = inner_stride * count_per_world

            if np.any(rows - rows[:, :1] != rows[0] - offset):
                reason = f"Custom frequency '{frequency}' has inconsistent row ordering between articulations"

            if reason is None:
                self.frequency_layouts[frequency] = FrequencyLayout(
                    offset,
                    outer_stride,
                    inner_stride,
                    value_extent,
                    selected_indices,
                    self.device,
                    model_starts=model_starts,
                )
            elif not homogeneous:
                self._unavailable_reasons[frequency] = reason
            else:
                raise ValueError(reason)

            label_key = model.custom_frequency_label_attributes.get(frequency)
            if label_key is not None:
                labels = model
                for component in label_key.split(":"):
                    labels = getattr(labels, component)
                self.custom_frequency_labels[frequency] = [get_name_from_label(labels[row]) for row in template_rows]

        # Compatibility aliases backed by the generic custom-frequency metadata.
        self.tendon_count: int | None = self.custom_frequency_counts.get("mujoco:tendon", 0)
        self.tendon_names: list[str] | None = self.custom_frequency_labels.get("mujoco:tendon", [])

        def is_contiguous(frequency):
            layout = self.frequency_layouts.get(frequency)
            return layout.is_packed(self.world_count, self.count_per_world) if layout is not None else None

        self.joints_contiguous: bool | None = is_contiguous(AttributeFrequency.JOINT)
        self.joint_dofs_contiguous: bool | None = is_contiguous(AttributeFrequency.JOINT_DOF)
        self.joint_coords_contiguous: bool | None = is_contiguous(AttributeFrequency.JOINT_COORD)
        self.links_contiguous: bool | None = is_contiguous(AttributeFrequency.BODY)
        self.shapes_contiguous: bool | None = is_contiguous(AttributeFrequency.SHAPE)

        # articulation ids grouped by world
        self.articulation_ids = wp.array(articulation_id_grid, dtype=int, device=self.device)
        self._articulation_ids_flat = self.articulation_ids.reshape((-1,))
        #: Model world of each view world, or -1 for a view of global articulations.
        self.world_ids: wp.array[int] = wp.array(selected_world_ids, dtype=int, device=self.device)
        #: Whether the view skips model worlds that contain no matching articulation.
        self.is_sparse: bool = is_sparse
        #: Whether any layout gathers and scatters through explicit model indices instead of strided views.
        self.uses_explicit_model_indices: bool = any(
            layout is not None and layout.uses_explicit_model_indices
            for layout in (*self.frequency_layouts.values(), *self._root_layouts)
        )
        # copy the explicit indices used by the getters and setters to the device now, outside any graph capture
        for layout in self.frequency_layouts.values():
            if layout.uses_explicit_model_indices:
                layout.get_model_indices()
        if self._root_unavailable_reason is None:
            if self.is_floating_base:
                root_slices = ((self._root_layouts[0], Slice(0, 7)), (self._root_layouts[-1], Slice(0, 6)))
            else:
                root_slices = ((self._root_layouts[0], 0), (self._root_layouts[0], Slice(0, 1)))
            for layout, root_slice in root_slices:
                if layout.uses_explicit_model_indices:
                    layout.get_model_indices(root_slice)

        # default mask includes all articulations in all worlds
        self.full_mask = wp.full(world_count, True, dtype=bool, device=self.device)

        # create articulation mask
        self.articulation_mask = wp.zeros(model.articulation_count, dtype=bool, device=self.device)
        wp.launch(
            set_model_articulation_mask_per_world_kernel,
            dim=self.articulation_ids.shape,
            inputs=[self.full_mask, self.articulation_ids, self.articulation_mask],
            device=self.device,
        )

        if verbose:
            lines = [
                f"Articulation '{pattern}': {self.count}",
                f"  Link count:     {self.link_count} ({'' if self.links_contiguous else 'non-'}contiguous)",
                f"  Shape count:    {self.shape_count} ({'' if self.shapes_contiguous else 'non-'}contiguous)",
                f"  Joint count:    {self.joint_count} ({'' if self.joints_contiguous else 'non-'}contiguous)",
                f"  DOF count:      {self.joint_dof_count} ({'' if self.joint_dofs_contiguous else 'non-'}contiguous)",
                f"  Fixed base?     {self.is_fixed_base}",
                f"  Floating base?  {self.is_floating_base}",
                "Link names:",
                f"  {self.link_names}",
                "Joint names:",
                f"  {self.joint_names}",
                "Joint DOF names:",
                f"  {self.joint_dof_names}",
                "Shapes:",
            ]
            for link_idx in range(len(self.link_shapes or [])):
                shape_names = [self.shape_names[shape_idx] for shape_idx in self.link_shapes[link_idx]]
                lines.append(f"  Link '{self.link_names[link_idx]}': {shape_names}")
            logger.info("%s", "\n".join(lines))

    @property
    def body_names(self):
        """Alias for `link_names`."""
        return self.link_names

    @property
    def body_shapes(self):
        """Alias for `link_shapes`."""
        return self.link_shapes

    @property
    def body_labels(self):
        """Alias for `link_labels`."""
        return self.link_labels

    # ========================================================================================
    # Generic attribute API

    def _resolve_attribute(
        self, name: str, source: Model | State | Control | SolverBase.Observables
    ) -> tuple[wp.array, str]:
        """Return the array currently stored on ``source`` under ``name`` and its frequency name."""
        is_observable = isinstance(source, SolverBase.Observables)
        if is_observable and source.model is not self.model:
            raise ValueError("Solver observables and ArticulationView must use the same model.")
        # handle namespaced attributes like "mujoco.tendon_stiffness"
        # Note: the user-facing API uses dots (e.g., "mujoco.tendon_stiffness")
        # but internally attributes are stored with colons (e.g., "mujoco:tendon_stiffness")
        if "." in name:
            parts = name.split(".")
            attrib = source
            for part in parts:
                attrib = getattr(attrib, part)
            # Convert dot notation to colon notation for frequency lookup
            frequency_name = ":".join(parts)
        else:
            attrib = getattr(source, name)
            frequency_name = name
        if is_observable and attrib is None:
            raise ValueError(f"Observable '{name}' was not requested from the solver.")
        assert isinstance(attrib, wp.array)
        return attrib, frequency_name

    def _get_attribute_array(
        self,
        name: str,
        source: Model | State | Control | SolverBase.Observables,
        _slice: Slice | int | None = None,
        layout=None,
    ):
        """Return the cached reshaped array of ``source.<name>``, rebuilding it if the source array was replaced.

        Entries are keyed weakly on ``source``, so they are dropped with the source and with the view.
        An entry is reused only while ``source.<name>`` and its gradient are the arrays it was built from.
        An array built during graph capture is used by that graph alone, since its staging storage
        exists only once the graph runs.
        """
        source_array, _ = self._resolve_attribute(name, source)
        source_grad = source_array.grad if source_array.requires_grad else None
        # native slices are unhashable before Python 3.12
        slice_key = (_slice.start, _slice.stop, _slice.step) if isinstance(_slice, slice) else _slice
        key = (name, slice_key, layout)
        try:
            entries = self._attribute_array_cache.get(source)
            if entries is None:
                entries = self._attribute_array_cache[source] = {}
        except TypeError:
            # the source cannot be weakly referenced; build an uncached array
            return self._create_attribute_array(name, source, _slice, layout)
        entry = entries.get(key)
        if entry is not None and entry[1] is source_array and entry[2] is source_grad:
            return entry[0]
        attrib = self._create_attribute_array(name, source, _slice, layout)
        if not wp.get_device(self.device).is_capturing:
            entries[key] = (attrib, source_array, source_grad)
        return attrib

    def _create_attribute_array(
        self,
        name: str,
        source: Model | State | Control | SolverBase.Observables,
        _slice: Slice | int | None = None,
        layout=None,
    ):
        attrib, frequency_name = self._resolve_attribute(name, source)

        # get frequency info
        frequency_source = source if isinstance(source, SolverBase.Observables) else self.model
        frequency = frequency_source.get_attribute_frequency(frequency_name)
        if frequency in (AttributeFrequency.CONTACT, AttributeFrequency.CONTACT_RIGID, AttributeFrequency.CONTACT_SOFT):
            raise AttributeError(
                f"Attribute '{name}' has dynamic contact frequency '{frequency.name}'; "
                "ArticulationView requires stable articulation ownership. "
                "Filter using Contacts endpoints or reduce to a BODY-frequency observable first."
            )

        if layout is None and frequency in self._unavailable_reasons:
            raise AttributeError(f"Attribute '{name}' is unavailable: {self._unavailable_reasons[frequency]}")
        if layout is None and isinstance(frequency, str):
            layout = self.frequency_layouts.get(frequency)
            if layout is None:
                if frequency in self.model.custom_frequency_articulation:
                    raise AttributeError(
                        f"Attribute '{name}' has frequency '{frequency}' but no rows were found "
                        "in the selected articulations"
                    )
                raise AttributeError(
                    f"Attribute '{name}' has custom frequency '{frequency}', which does not declare "
                    "articulation ownership"
                )
        elif layout is None:
            layout = self.frequency_layouts.get(frequency)
            if layout is None:
                raise AttributeError(
                    f"Unable to determine the layout of frequency '{frequency.name}' for attribute '{name}'"
                )

        value_stride = attrib.strides[0]
        is_indexed = layout.indices is not None

        # handle custom slice
        if isinstance(_slice, Slice):
            _slice = _slice.get()
        elif not isinstance(_slice, (NoneType, int, slice)):
            raise ValueError(f"Invalid slice type: expected slice or int, got {type(_slice)}")

        # Rows that one pointer and regular strides cannot address are gathered into a staging array,
        # and written back by scattering through the absolute row map (see _get/_set_attribute_values).
        if layout.uses_explicit_model_indices:
            trailing_shape = attrib.shape[1:]
            if len(trailing_shape) > 1:
                raise NotImplementedError(
                    f"Attributes with {len(trailing_shape)} trailing axes are not supported for layouts with "
                    "explicit model indices"
                )
            model_indices = layout.get_model_indices(_slice)
            staging = wp.empty(
                (*model_indices.shape, *trailing_shape),
                dtype=attrib.dtype,
                device=attrib.device,
                requires_grad=attrib.requires_grad,
            )
            if attrib.ptr is None or staging.size == 0:
                staging.ptr = None
                return staging
            staging._explicit_source = attrib
            staging._explicit_model_indices = model_indices
            return staging

        if _slice is None:
            value_slice = layout.indices if is_indexed else layout.slice
            value_count = layout.value_count
        else:
            value_slice = _slice
            value_count = 1 if isinstance(_slice, int) else _slice.stop - _slice.start

        # trailing dimensions for multidimensional attributes
        trailing_shape = attrib.shape[1:]
        trailing_strides = attrib.strides[1:]
        trailing_slices = [slice(s) for s in trailing_shape]

        shape = (self.world_count, self.count_per_world, value_count, *trailing_shape)
        strides = (
            layout.stride_between_worlds * value_stride,
            layout.stride_within_worlds * value_stride,
            value_stride,
            *trailing_strides,
        )
        slices = (slice(self.world_count), slice(self.count_per_world), value_slice, *trailing_slices)

        # early out for empty selections and empty source arrays (e.g. articulations with only fixed joints)
        if value_count == 0 or attrib.ptr is None:
            result = wp.empty(shape, dtype=attrib.dtype, device=attrib.device)
            result.ptr = None
            return result

        # construct reshaped attribute array, preserving grad connectivity
        source_array = attrib
        source_grad = attrib.grad if attrib.requires_grad else None
        grad_view = None
        if source_grad is not None:
            grad_stride = source_grad.strides[0]
            grad_view = wp.array(
                ptr=int(source_grad.ptr) + layout.offset * grad_stride,
                dtype=source_grad.dtype,
                shape=shape,
                strides=(
                    layout.stride_between_worlds * grad_stride,
                    layout.stride_within_worlds * grad_stride,
                    grad_stride,
                    *source_grad.strides[1:],
                ),
                device=source_grad.device,
                copy=False,
            )
            grad_view._ref = source_grad

        attrib = wp.array(
            ptr=int(attrib.ptr) + layout.offset * value_stride,
            dtype=attrib.dtype,
            shape=shape,
            strides=strides,
            device=attrib.device,
            copy=False,
            grad=grad_view,
        )
        attrib._ref = source_array

        # apply selection (slices or indices)
        pre_indexed = attrib
        attrib = attrib[slices]

        if is_indexed:
            attrib._staging_array = wp.empty_like(attrib)
            if grad_view is not None:
                attrib._staging_array.requires_grad = True
                attrib._gather_src = pre_indexed
                attrib._gather_indices = layout.indices
        else:
            # fixup for empty slices - FIXME: this should be handled by Warp, above
            if attrib.size == 0:
                attrib.ptr = None

        return attrib

    def _get_attribute_values(
        self,
        name: str,
        source: Model | State | Control | SolverBase.Observables,
        _slice: slice | None = None,
        layout=None,
    ):
        attrib = self._get_attribute_array(name, source, _slice=_slice, layout=layout)
        if hasattr(attrib, "_explicit_source"):
            src = attrib._explicit_source
            indices = attrib._explicit_model_indices
            wp.launch(
                _EXPLICIT_GATHER_KERNELS[(indices.ndim, src.ndim)],
                dim=attrib.shape,
                inputs=[src, indices],
                outputs=[attrib],
                device=self.device,
            )
            return attrib
        if hasattr(attrib, "_staging_array"):
            if hasattr(attrib, "_gather_src"):
                kernel = _gather_indexed_4d_kernel if attrib.ndim == 4 else _gather_indexed_3d_kernel
                wp.launch(
                    kernel,
                    dim=attrib._staging_array.shape,
                    inputs=[attrib._gather_src, attrib._gather_indices],
                    outputs=[attrib._staging_array],
                    device=self.device,
                )
                src_grad = attrib._gather_src.grad
                dst_grad = attrib._staging_array.grad
                if src_grad is not None and dst_grad is not None:
                    grad_slices = tuple(attrib._gather_indices if d == 2 else slice(None) for d in range(src_grad.ndim))
                    wp.copy(dst_grad, src_grad[grad_slices])
            else:
                wp.copy(attrib._staging_array, attrib)
            return attrib._staging_array
        return attrib

    def _set_attribute_values(
        self,
        name: str,
        target: Model | State | Control | SolverBase.Observables,
        values,
        mask=None,
        _slice: slice | None = None,
        layout=None,
    ):
        attrib = self._get_attribute_array(name, target, _slice=_slice, layout=layout)

        if not is_array(values) or values.dtype != attrib.dtype:
            values = wp.array(values, dtype=attrib.dtype, shape=attrib.shape, device=self.device, copy=False)
        assert values.shape == attrib.shape
        assert values.dtype == attrib.dtype

        # staging arrays of explicit layouts are copies: scatter through their absolute row map
        if hasattr(attrib, "_explicit_source"):
            mask = self.full_mask if mask is None else self._resolve_mask(mask)
            indices = attrib._explicit_model_indices
            dst = attrib._explicit_source
            wp.launch(
                _EXPLICIT_SCATTER_KERNELS[(indices.ndim, dst.ndim, mask.ndim)],
                dim=attrib.shape,
                inputs=[values, indices, mask],
                outputs=[dst],
                device=self.device,
            )
            return

        # early out for in-place modifications
        if isinstance(attrib, wp.array) and isinstance(values, wp.array):
            if values.ptr == attrib.ptr:
                return
        if isinstance(attrib, wp.indexedarray) and isinstance(values, wp.indexedarray):
            if values.data.ptr == attrib.data.ptr:
                return

        # get mask
        if mask is None:
            mask = self.full_mask
        else:
            mask = self._resolve_mask(mask)

        # launch appropriate kernel based on attribute dimensionality
        # TODO: cache concrete overload per attribute?
        if mask.ndim == 1:
            if attrib.ndim == 3:
                wp.launch(
                    set_articulation_attribute_3d_per_world_kernel,
                    dim=attrib.shape,
                    inputs=[mask, values, attrib],
                    device=self.device,
                )
            elif attrib.ndim == 4:
                wp.launch(
                    set_articulation_attribute_4d_per_world_kernel,
                    dim=attrib.shape,
                    inputs=[mask, values, attrib],
                    device=self.device,
                )
            else:
                raise NotImplementedError(f"Unsupported attribute with ndim={attrib.ndim}")
        else:  # mask.ndim == 2
            if attrib.ndim == 3:
                wp.launch(
                    set_articulation_attribute_3d_kernel,
                    dim=attrib.shape,
                    inputs=[mask, values, attrib],
                    device=self.device,
                )
            elif attrib.ndim == 4:
                wp.launch(
                    set_articulation_attribute_4d_kernel,
                    dim=attrib.shape,
                    inputs=[mask, values, attrib],
                    device=self.device,
                )
            else:
                raise NotImplementedError(f"Unsupported attribute with ndim={attrib.ndim}")

    def get_attribute(self, name: str, source: Model | State | Control | SolverBase.Observables):
        """
        Get an attribute from a model, state, control, or solver observable container.

        Args:
            name: The name of the attribute to get.
            source: The source from which to get the attribute.

        Returns:
            array: The attribute values (dtype matches the attribute).

        .. experimental::

            ``SolverBase.Observables`` sources use their declared row frequencies
            and must belong to this view's model. Dynamic contact frequencies
            are not supported; they need endpoint-based filtering or reduction.
        """
        return self._get_attribute_values(name, source)

    def set_attribute(
        self,
        name: str,
        target: Model | State | Control | SolverBase.Observables,
        values: wp.array[Any],
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
    ) -> None:
        """
        Set an attribute in the target (Model, State, or Control).

        Args:
            name: The name of the attribute to set.
            target: The target where to set the attribute.
            values: The values to set for the attribute.
            mask: Mask of articulations in this ArticulationView (all by default).

        .. note::
            When setting attributes on the Model, it may be necessary to inform the solver about
            such changes by calling :meth:`newton.solvers.SolverBase.notify_model_changed` after finished
            setting Model attributes.
        """
        self._set_attribute_values(name, target, values, mask=mask)

    # ========================================================================================
    # Convenience wrappers to align with legacy tensor API

    def _root_layout(self, index: int) -> FrequencyLayout:
        if self._root_unavailable_reason is not None:
            raise AttributeError(f"Root access is unavailable: {self._root_unavailable_reason}")
        return self._root_layouts[index]

    def get_root_transforms(self, source: Model | State):
        """
        Get the root transforms of the articulations.

        Args:
            source: Where to get the root transforms (Model or State).

        Returns:
            array: The root transforms (dtype=wp.transform).
        """
        layout = self._root_layout(0)
        if self.is_floating_base:
            attrib = self._get_attribute_values("joint_q", source, _slice=Slice(0, 7), layout=layout)
        else:
            attrib = self._get_attribute_values("joint_X_p", self.model, _slice=0, layout=layout)

        if attrib.dtype is wp.transform:
            return attrib
        else:
            return wp.array(attrib, dtype=wp.transform, device=self.device, copy=False)

    def set_root_transforms(
        self,
        target: Model | State,
        values: wp.array[wp.transform],
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
    ) -> None:
        """
        Set the root transforms of the articulations.
        Call :meth:`eval_fk` to apply changes to all articulation links.

        Args:
            target: Where to set the root transforms (Model or State).
            values: The root transforms to set (dtype=wp.transform).
            mask: Mask of articulations in this ArticulationView (all by default).
        """
        layout = self._root_layout(0)
        if self.is_floating_base:
            self._set_attribute_values("joint_q", target, values, mask=mask, _slice=Slice(0, 7), layout=layout)
        else:
            if is_array(values):
                # add the value axis; the strided array returned by get_root_transforms() must be copied first
                values = (values if values.is_contiguous else wp.clone(values)).reshape((*values.shape, 1))
            self._set_attribute_values("joint_X_p", self.model, values, mask=mask, _slice=Slice(0, 1), layout=layout)

    def get_root_velocities(self, source: Model | State):
        """
        Get the root velocities of the articulations.

        Args:
            source: Where to get the root velocities (Model or State).

        Returns:
            array: The root velocities (dtype=wp.spatial_vector).
        """
        layout = self._root_layout(-1)
        if self.is_floating_base:
            attrib = self._get_attribute_values("joint_qd", source, _slice=Slice(0, 6), layout=layout)
        else:
            # FIXME? Non-floating articulations have no root velocities.
            return None

        if attrib.dtype is wp.spatial_vector:
            return attrib
        else:
            return wp.array(attrib, dtype=wp.spatial_vector, device=self.device, copy=False)

    def set_root_velocities(
        self,
        target: Model | State,
        values: wp.array[wp.spatial_vector],
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
    ) -> None:
        """
        Set the root velocities of the articulations.

        Args:
            target: Where to set the root velocities (Model or State).
            values: The root velocities to set (dtype=wp.spatial_vector).
            mask: Mask of articulations in this ArticulationView (all by default).
        """
        layout = self._root_layout(-1)
        if self.is_floating_base:
            self._set_attribute_values("joint_qd", target, values, mask=mask, _slice=Slice(0, 6), layout=layout)
        else:
            return  # no-op

    def get_link_transforms(self, source: Model | State):
        """
        Get the world-space transforms of all links in the selected articulations.

        Args:
            source: The source from which to retrieve the link transforms.

        Returns:
            array: The link transforms (dtype=wp.transform).
        """
        return self._get_attribute_values("body_q", source)

    def get_link_velocities(self, source: Model | State):
        """
        Get the world-space spatial velocities of all links in the selected articulations.

        The returned ``body_qd`` values follow Newton's public convention:
        ``(v_com_world, omega_world)``.

        Args:
            source: The source from which to retrieve the link velocities.

        Returns:
            array: The link velocities (dtype=wp.spatial_vector).
        """
        return self._get_attribute_values("body_qd", source)

    def get_dof_positions(self, source: Model | State):
        """
        Get the joint coordinate positions (DoF positions) for the selected articulations.

        Args:
            source: The source from which to retrieve the DoF positions.

        Returns:
            array: The joint coordinate positions (dtype=float).
        """
        return self._get_attribute_values("joint_q", source)

    def set_dof_positions(
        self,
        target: Model | State,
        values: wp.array[float],
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
    ) -> None:
        """
        Set the joint coordinate positions (DoF positions) for the selected articulations.

        Args:
            target: The target where to set the DoF positions.
            values: The values to set (dtype=float).
            mask: Mask of articulations in this ArticulationView (all by default).
        """
        self._set_attribute_values("joint_q", target, values, mask=mask)

    def get_dof_velocities(self, source: Model | State):
        """
        Get the joint coordinate velocities (DoF velocities) for the selected articulations.

        Args:
            source: The source from which to retrieve the DoF velocities.

        Returns:
            array: The joint coordinate velocities (dtype=float).
        """
        return self._get_attribute_values("joint_qd", source)

    def set_dof_velocities(
        self,
        target: Model | State,
        values: wp.array[float],
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
    ) -> None:
        """
        Set the joint coordinate velocities (DoF velocities) for the selected articulations.

        Args:
            target: The target where to set the DoF velocities.
            values: The values to set (dtype=float).
            mask: Mask of articulations in this ArticulationView (all by default).
        """
        self._set_attribute_values("joint_qd", target, values, mask=mask)

    def get_dof_forces(self, source: Control):
        """
        Get the joint forces (DoF forces) for the selected articulations.

        Args:
            source: The source from which to retrieve the DoF forces.

        Returns:
            array: The joint forces (dtype=float).
        """
        return self._get_attribute_values("joint_f", source)

    def set_dof_forces(
        self,
        target: Control,
        values: wp.array[float],
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
    ) -> None:
        """
        Set the joint forces (DoF forces) for the selected articulations.

        Args:
            target: The target where to set the DoF forces.
            values: The values to set (dtype=float).
            mask: Mask of articulations in this ArticulationView (all by default).
        """
        self._set_attribute_values("joint_f", target, values, mask=mask)

    # ========================================================================================
    # Utilities

    def _resolve_world_mask(self, mask):
        if mask is None:
            return self.full_mask
        if isinstance(mask, wp.array):
            if mask.dtype is not wp.bool:
                raise ValueError(f"Expected Boolean mask, got dtype {mask.dtype}")
            if mask.shape != (self.world_count,):
                raise ValueError(f"Expected mask shape ({self.world_count},), got {mask.shape}")
            if mask.device != self.device:
                raise ValueError(f"Expected mask on device {self.device}, got {mask.device}")
            return mask

        try:
            return wp.array(mask, dtype=bool, shape=(self.world_count,), device=self.device, copy=False)
        except Exception as error:
            raise ValueError(f"Expected Boolean mask with shape ({self.world_count},)") from error

    def _resolve_mask(self, mask):
        # accept 1D and 2D Boolean masks
        if isinstance(mask, wp.array):
            expected_shapes = {
                (self.world_count,),
                (self.world_count, self.count_per_world),
            }
            if mask.dtype is not wp.bool:
                raise ValueError(f"Expected Boolean mask, got dtype {mask.dtype}")
            if mask.shape not in expected_shapes:
                raise ValueError(
                    f"Expected Boolean mask with shape "
                    f"({self.world_count}, {self.count_per_world}) or ({self.world_count},), got {mask.shape}"
                )
            if mask.device != self.device:
                raise ValueError(f"Expected mask on device {self.device}, got {mask.device}")
            return mask
        else:
            # try interpreting as a 1D world mask
            try:
                return wp.array(mask, dtype=bool, shape=self.world_count, device=self.device, copy=False)
            except Exception:
                pass
            # try interpreting as a 2D (world, arti) mask
            try:
                return wp.array(
                    mask, dtype=bool, shape=(self.world_count, self.count_per_world), device=self.device, copy=False
                )
            except Exception:
                pass

        # no match
        raise ValueError(
            f"Expected Boolean mask with shape ({self.world_count}, {self.count_per_world}) or ({self.world_count},)"
        )

    def get_model_articulation_mask(self, mask: wp.array[bool] | wp.array2d[bool] | None = None) -> wp.array[bool]:
        """
        Get Model articulation mask from a mask in this ArticulationView.

        Args:
            mask: Mask of articulations in this ArticulationView (all by default).
        """
        if mask is None:
            return self.articulation_mask
        else:
            mask = self._resolve_mask(mask)
            articulation_mask = wp.zeros(self.model.articulation_count, dtype=bool, device=self.device)
            if mask.ndim == 1:
                wp.launch(
                    set_model_articulation_mask_per_world_kernel,
                    dim=self.articulation_ids.shape,
                    inputs=[mask, self.articulation_ids, articulation_mask],
                    device=self.device,
                )
            else:
                wp.launch(
                    set_model_articulation_mask_kernel,
                    dim=self.articulation_ids.shape,
                    inputs=[mask, self.articulation_ids, articulation_mask],
                    device=self.device,
                )
            return articulation_mask

    def eval_fk(
        self,
        target: Model | State,
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
        *,
        joint_mask: wp.array[bool] | None = None,
    ) -> None:
        """
        Evaluates forward kinematics given the joint coordinates and updates the body information.

        The written ``target.body_qd`` values follow Newton's public body-twist
        convention ``(v_com_world, omega_world)``.

        Args:
            target: The target where to evaluate forward kinematics (Model or State).
            mask: Mask of articulations in this ArticulationView (all by default).
            joint_mask: Optional model-wide joint write mask on ``model.device``, shape [model.joint_count].
                Uses model joint indices, not view indices, and intersects with this view's articulation mask.
                This allows the same branch selection to be reused with :func:`newton.eval_fk` and across views.
                See :func:`newton.eval_fk` for branch-editing and state-preservation semantics.
        """
        # translate view mask to Model articulation mask
        articulation_mask = self.get_model_articulation_mask(mask=mask)
        eval_fk(self.model, target.joint_q, target.joint_qd, target, mask=articulation_mask, joint_mask=joint_mask)

    def view_jacobian_shape(self) -> tuple[int, int, int]:
        """Return the shape of the Jacobian with ``view_layout=True``.

        Rows are in world-major view order. The trailing dimensions cover selected
        articulation tree joints, including fixed joints, regardless of joint or link
        filters. Loop-closing joints are excluded even when the view includes them.
        Heterogeneous views are padded only to their own largest articulation.
        """
        return (self.count, 6 * self._eval_joint_count, self._eval_dof_count)

    def view_mass_matrix_shape(self) -> tuple[int, int, int]:
        """Return the view-layout mass matrix shape, excluding loop-closing joint DOFs."""
        return (self.count, self._eval_dof_count, self._eval_dof_count)

    def eval_jacobian(self, state: State, J=None, joint_S_s=None, mask=None, *, view_layout: bool = False):
        """Evaluate spatial Jacobian for articulations in this view.

        Computes the spatial Jacobian J that maps joint velocities to spatial
        velocities of each link in world frame, matching ``state.body_qd`` under
        Newton's public COM/world body-twist convention.

        Args:
            state: The state containing body transforms (body_q).
            J: Optional output array for the Jacobian, shape (articulation_count, max_links*6, max_dofs),
               or :meth:`view_jacobian_shape` if ``view_layout`` is True. If None, allocates internally.
            joint_S_s: Optional pre-allocated temp array for motion subspaces.
            mask: Optional mask of articulations in this ArticulationView (all by default).
            view_layout: If True, return only selected articulations in world-major view order.
               Joint and link filters do not restrict the matrix channels. Loop-closing joint
               DOFs are excluded, even when included in the view. Masked rows are zero.

        Returns:
            The Jacobian array J, or None if the model has no articulations.
        """
        articulation_mask = self.get_model_articulation_mask(mask=mask)
        if not view_layout:
            return eval_jacobian(self.model, state, J, joint_S_s=joint_S_s, mask=articulation_mask)
        shape = self.view_jacobian_shape()
        if J is None:
            J = wp.empty(shape, dtype=float, device=self.device)
        elif J.shape != shape:
            raise ValueError(f"view-layout J has shape {J.shape}, expected {shape}")
        return eval_jacobian(
            self.model,
            state,
            J,
            joint_S_s=joint_S_s,
            mask=articulation_mask,
            indices=self._articulation_ids_flat,
        )

    def eval_mass_matrix(
        self,
        state: State,
        H=None,
        J=None,
        body_I_s=None,
        joint_S_s=None,
        mask=None,
        *,
        include_armature=True,
        view_layout: bool = False,
    ):
        """Evaluate generalized mass matrix for articulations in this view.

        Computes the generalized mass matrix H = J^T * M * J, where J is the spatial
        Jacobian and M is the block-diagonal spatial mass matrix. The resulting
        matrix is consistent with kinetic energy computed from COM-referenced
        body twists. :attr:`~newton.Model.joint_armature` is added to the
        diagonal. See :func:`~newton.eval_mass_matrix`.

        Args:
            state: The state containing body transforms (body_q).
            H: Optional output array for mass matrix, shape (articulation_count, max_dofs, max_dofs),
               or :meth:`view_mass_matrix_shape` if ``view_layout`` is True. If None, allocates internally.
            J: Optional pre-computed Jacobian, in the same layout as ``H``. If None,
               see :func:`~newton.eval_mass_matrix`.
            body_I_s: Optional pre-allocated temp array for spatial inertias.
            joint_S_s: Optional pre-allocated temp array for motion subspaces.
            mask: Optional mask of articulations in this ArticulationView (all by default).
            include_armature: Deprecated in Newton 1.8. If True (default), add
               :attr:`~newton.Model.joint_armature` to the diagonal. Passing
               False returns the rigid-body matrix and emits a
               :class:`NewtonDeprecationWarning`. This argument will be removed in a
               future minor release.
            view_layout: If True, use the view layout described by :meth:`view_jacobian_shape`.
               Joint and link filters do not restrict the matrix channels. Loop-closing joint
               DOFs are excluded, even when included in the view. Masked rows are zero.

        Returns:
            The mass matrix array H, or None if the model has no articulations.
        """
        if not include_armature:
            warnings.warn(
                _INCLUDE_ARMATURE_DEPRECATION_MSG.format(name="ArticulationView.eval_mass_matrix()"),
                NewtonDeprecationWarning,
                stacklevel=2,
            )
        articulation_mask = self.get_model_articulation_mask(mask=mask)
        articulation_ids = None
        jacobian_shape = None
        if view_layout:
            articulation_ids = self._articulation_ids_flat
            jacobian_shape = self.view_jacobian_shape()
            shape = self.view_mass_matrix_shape()
            if H is None:
                H = wp.empty(shape, dtype=float, device=self.device)
            elif H.shape != shape:
                raise ValueError(f"view-layout H has shape {H.shape}, expected {shape}")
            if J is not None and J.shape != jacobian_shape:
                raise ValueError(f"view-layout J has shape {J.shape}, expected {jacobian_shape}")
        return _eval_mass_matrix(
            self.model,
            state,
            H,
            J=J,
            body_I_s=body_I_s,
            joint_S_s=joint_S_s,
            mask=articulation_mask,
            articulation_ids=articulation_ids,
            jacobian_shape=jacobian_shape,
            include_armature=include_armature,
        )

    def eval_inverse_dynamics_passive(
        self,
        state: State,
        *,
        mass_matrix: wp.array3d[wp.float32] | None = None,
        gravity_force: wp.array[wp.float32] | None = None,
        coriolis_force: wp.array[wp.float32] | None = None,
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
    ) -> None:
        """Compute passive inverse-dynamics quantities for this view.

        Forwards to :func:`~newton.eval_inverse_dynamics_passive` with an
        articulation mask derived from this view and the optional view-local
        ``mask``. Each non-``None`` output is computed; entries belonging to
        articulations outside the selection are zero.

        .. experimental::

        Args:
            state: The state containing the current generalized
                coordinates and velocities. ``state.body_q`` must
                already reflect ``state.joint_q``.
            mass_matrix: Optional output, shape
                ``(model.articulation_count,
                model.max_dofs_per_articulation,
                model.max_dofs_per_articulation)``, dtype float. Entry units
                depend on the row and column DOF types: [kg] for two
                translational DOFs, [kg·m] for mixed translational/rotational
                DOFs, and [kg·m²] for two rotational DOFs.
            gravity_force: Optional gravity-force output [N or N·m, depending
                on joint type], shape ``(model.joint_dof_count,)``, dtype float.
            coriolis_force: Optional Coriolis + centrifugal-force output [N or
                N·m, depending on joint type], shape
                ``(model.joint_dof_count,)``, dtype float.
            mask: Optional mask of articulations in this
                ArticulationView (all by default). Either 1-D
                ``[world_count]`` selecting whole worlds or 2-D
                ``[world_count, count_per_world]`` selecting individual
                articulations per world.
        """
        articulation_mask = self.get_model_articulation_mask(mask=mask)
        eval_inverse_dynamics_passive(
            self.model,
            state,
            mass_matrix=mass_matrix,
            gravity_force=gravity_force,
            coriolis_force=coriolis_force,
            mask=articulation_mask,
        )

    def eval_inverse_dynamics_force(
        self,
        state: State,
        *,
        mass_matrix: wp.array3d[wp.float32],
        joint_qdd: wp.array[wp.float32],
        coriolis_force: wp.array[wp.float32],
        gravity_force: wp.array[wp.float32],
        joint_f: wp.array[wp.float32],
        mask: wp.array[bool] | wp.array2d[bool] | None = None,
    ) -> None:
        """Compute inverse-dynamics joint forces for articulations in this view.

        Entries outside this view or the optional sub-selection are zeroed.

        .. experimental::

        Args:
            state: State providing body transforms consistent with the
                supplied mass matrix and bias forces.
            mass_matrix: Joint-space mass matrix, shape
                ``(model.articulation_count,
                model.max_dofs_per_articulation,
                model.max_dofs_per_articulation)``, dtype float. Entry units
                depend on the row and column DOF types: [kg] for two
                translational DOFs, [kg·m] for mixed translational/rotational
                DOFs, and [kg·m²] for two rotational DOFs.
            joint_qdd: Generalized joint accelerations [m/s² or rad/s²,
                depending on joint type], shape
                ``(model.joint_dof_count,)``, dtype float.
            coriolis_force: Coriolis + centrifugal force [N or N·m, depending
                on joint type], shape ``(model.joint_dof_count,)``, dtype float.
            gravity_force: Gravity force [N or N·m, depending on joint type],
                shape ``(model.joint_dof_count,)``, dtype float.
            joint_f: Output generalized joint force :math:`\tau` [N or N·m,
                depending on joint type], shape ``(model.joint_dof_count,)``,
                dtype float. Uses the same layout and convention as
                :attr:`~newton.Control.joint_f`.
            mask: Optional mask of articulations in this ArticulationView.
                Either 1-D ``[world_count]`` or 2-D
                ``[world_count, count_per_world]``.
        """
        articulation_mask = self.get_model_articulation_mask(mask=mask)
        eval_inverse_dynamics_force(
            self.model,
            state,
            mass_matrix=mass_matrix,
            joint_qdd=joint_qdd,
            coriolis_force=coriolis_force,
            gravity_force=gravity_force,
            joint_f=joint_f,
            mask=articulation_mask,
        )

    # ========================================================================================
    # Actuator parameter access

    def _get_actuator_dof_mapping(self, actuator: Actuator):
        """Return the DOF mapping for ``actuator``, cached when it is built outside graph capture.

        The cache belongs to the view and holds actuators weakly. A mapping built during graph
        capture is initialized only when that graph runs, so it is used by that graph alone.
        """
        # views that borrow the actuator methods may not define the cache
        cache = getattr(self, "_actuator_dof_mapping_cache", None)
        if cache is None:
            cache = self._actuator_dof_mapping_cache = weakref.WeakKeyDictionary()
        try:
            mapping = cache.get(actuator)
        except TypeError:
            # the actuator cannot be weakly referenced; build an uncached mapping
            cache = None
            mapping = None
        if mapping is None:
            mapping = self._create_actuator_dof_mapping(actuator)
            if cache is not None and not wp.get_device(self.device).is_capturing:
                cache[actuator] = mapping
        return mapping

    def _create_actuator_dof_mapping(self, actuator: Actuator):
        """
        Build mapping from view DOF positions to actuator parameter indices.

        The mapping matches absolute model DOF indices, so it holds for every layout, including
        sparse world selections, explicit model indices, and actuators whose entries are not
        ordered as equal per-world blocks. It is built with device kernels only (a lookup from model
        DOF to actuator entry, then a gather over the view's DOF rows), so a first access may run
        during CUDA graph capture when the device's memory pool is enabled.

        Note:
            Maps each actuator to the DOF of its first joint.

        Returns array of shape (world_count * dofs_per_world,) where each element is:
        - actuator parameter index if that DOF is actuated
        - -1 if that DOF is not actuated by this actuator
        """
        # views that borrow the actuator methods may store the device as an alias string
        device = wp.get_device(self.device)
        dof_layout = self.frequency_layouts.get(AttributeFrequency.JOINT_DOF)
        if dof_layout is None:
            reason = getattr(self, "_unavailable_reasons", {}).get(
                AttributeFrequency.JOINT_DOF, "the view has no DOF layout"
            )
            raise AttributeError(f"Actuator parameter access is unavailable: {reason}")
        mapping_shape = (self.world_count, self.count_per_world, dof_layout.selected_value_count)

        if self.world_count * self.count_per_world * dof_layout.selected_value_count == 0:
            return wp.empty(0, dtype=int, device=device)

        if device.is_cuda and wp.get_stream(device).is_capturing and not wp.is_mempool_enabled(device):
            raise RuntimeError(
                "Building the view's DOF mapping for this actuator allocates device memory, which requires "
                "the CUDA memory pool during graph capture. Enable the memory pool, or call "
                "set_actuator_parameter() for this actuator once before capturing it; "
                "get_actuator_parameter() allocates its result on every call and always requires the pool."
            )

        lookup = wp.full(
            dof_layout.max_model_index(self.world_count, self.count_per_world) + 1, -1, dtype=int, device=device
        )
        if actuator.num_actuators > 0:
            wp.launch(
                _build_actuator_dof_lookup_kernel,
                dim=actuator.num_actuators,
                inputs=[actuator._indices[0]],
                outputs=[lookup],
                device=device,
            )

        mapping = wp.empty(mapping_shape, dtype=int, device=device)
        if dof_layout.uses_explicit_model_indices:
            # prepared at view construction; raises a clear error if a borrowing view did not prepare it
            wp.launch(
                _map_explicit_dofs_to_actuator_kernel,
                dim=mapping_shape,
                inputs=[lookup, dof_layout.get_model_indices()],
                outputs=[mapping],
                device=device,
            )
        else:
            use_local_indices = dof_layout.indices is not None
            wp.launch(
                _map_regular_dofs_to_actuator_kernel,
                dim=mapping_shape,
                inputs=[
                    lookup,
                    dof_layout.offset,
                    dof_layout.stride_between_worlds,
                    dof_layout.stride_within_worlds,
                    0 if use_local_indices else dof_layout.slice.start,
                    dof_layout.indices,
                    int(use_local_indices),
                ],
                outputs=[mapping],
                device=device,
            )
        return mapping.flatten()

    def get_actuator_parameter(self, actuator: Actuator, component: Any, name: str):
        """Read an actuator-component parameter for every DOF in this view.

        The returned array covers all DOFs selected by the view (one column
        per DOF, one row per world).  Each actuator maps to the first DOF of
        its joints, which contains the corresponding value gathered from
        ``component.<name>``; all other
        DOFs, including further joints of an actuator with a transmission,
        are left at zero.  If several actuators of *actuator* share that
        first DOF, the one with the highest index wins.

        The first eager :meth:`get_actuator_parameter` or :meth:`set_actuator_parameter` call for
        an actuator builds the view's DOF mapping for it with device kernels and caches it. A call
        captured in a CUDA graph before then builds a mapping that only that graph uses: it
        requires the device's memory pool, and every replay rebuilds it. Call either method once
        before capturing to keep the build out of the graph. This method allocates its result on
        every call, so capturing it always requires the memory pool.

        Args:
            actuator: Actuator instance whose DOF indices determine which
                view DOFs are considered actuated.
            component: The component that owns the parameter — a
                :class:`~newton.actuators.ActuatorControlBase`,
                :class:`~newton.actuators.ClampingBase`,
                :class:`~newton.actuators.MotorDC`, or
                :class:`~newton.actuators.CommandInterfaceDelay` instance.
            name: Attribute name on *component* (e.g. ``"kp"``, ``"max_effort"``,
                ``"delay_steps"``).

        Returns:
            Parameter values shaped ``(world_count, dofs_per_world)`` where
            ``dofs_per_world`` is the total number of DOFs in the view (not
            just the actuated subset).

        Raises:
            ValueError: The parameter does not hold one entry per actuator,
                e.g. the per-joint ``gear`` of a
                :class:`~newton.actuators.TransmissionFixed`.
        """
        mapping = self._get_actuator_dof_mapping(actuator)
        if len(mapping) == 0:
            return wp.empty((self.world_count, 0), dtype=float, device=self.device)

        src = getattr(component, name)
        _check_actuator_parameter_shape(actuator, component, name, src)
        dofs_per_world = len(mapping) // self.world_count

        dst = wp.zeros(len(mapping), dtype=src.dtype, device=self.device)
        wp.launch(
            _gather_1d_kernel,
            dim=len(mapping),
            inputs=[src, mapping],
            outputs=[dst],
            device=self.device,
        )
        return dst.reshape((self.world_count, dofs_per_world))

    def set_actuator_parameter(
        self,
        actuator: Actuator,
        component: Any,
        name: str,
        values: wp.array,
        mask=None,
    ) -> None:
        """Write an actuator-component parameter for every DOF in this view.

        *values* must cover all DOFs in the view (one column per DOF, one row
        per world).  Only entries whose DOFs are actually driven by *actuator*
        are written back to ``component.<name>``; the rest are ignored.
        As in :meth:`get_actuator_parameter`, each actuator maps to the first
        DOF of its joints, and the actuator with the
        highest index wins if several share it.

        The first eager :meth:`get_actuator_parameter` or :meth:`set_actuator_parameter` call for
        an actuator builds the view's DOF mapping for it with device kernels and caches it. A call
        captured in a CUDA graph before then builds a mapping that only that graph uses: it
        requires the device's memory pool, and every replay rebuilds it. Call either method once
        before capturing to keep the build out of the graph.

        Args:
            actuator: Actuator instance whose DOF indices determine which
                view DOFs are considered actuated.
            component: The component that owns the parameter — a
                :class:`~newton.actuators.ActuatorControlBase`,
                :class:`~newton.actuators.ClampingBase`,
                :class:`~newton.actuators.MotorDC`, or
                :class:`~newton.actuators.CommandInterfaceDelay` instance.
            name: Attribute name on *component* (e.g. ``"kp"``, ``"max_effort"``,
                ``"delay_steps"``).
            values: New parameter values shaped ``(world_count, dofs_per_world)``
                where ``dofs_per_world`` is the total number of DOFs in the view.
            mask: Per-world mask ``(world_count,)``. Only masked worlds are updated.

        Raises:
            ValueError: The parameter does not hold one entry per actuator,
                e.g. the per-joint ``gear`` of a
                :class:`~newton.actuators.TransmissionFixed`.
        """
        mask = self._resolve_world_mask(mask)
        mapping = self._get_actuator_dof_mapping(actuator)
        if len(mapping) == 0:
            return

        dst = getattr(component, name)
        _check_actuator_parameter_shape(actuator, component, name, dst)
        dofs_per_world = len(mapping) // self.world_count
        expected_shape = (self.world_count, dofs_per_world, *dst.shape[1:])

        if not is_array(values):
            values = wp.array(values, dtype=dst.dtype, shape=expected_shape, device=self.device, copy=False)

        if values.shape[:2] != expected_shape[:2]:
            raise ValueError(f"Expected values shape {expected_shape}, got {values.shape}")

        wp.launch(
            _scatter_masked_2d_kernel,
            dim=(self.world_count, dofs_per_world),
            inputs=[values, mapping, mask, dofs_per_world],
            outputs=[dst],
            device=self.device,
        )


@wp.kernel
def _gather_object_kernel(
    src: wp.array[Any],
    starts: wp.array[wp.int32],
    out: wp.array2d[Any],
):
    object_index, i = wp.tid()
    out[object_index, i] = src[starts[object_index] + i]


_gather_object_float_kernel = wp.overload(
    _gather_object_kernel, {"src": wp.array[wp.float32], "out": wp.array2d[wp.float32]}
)
_gather_object_vec3_kernel = wp.overload(_gather_object_kernel, {"src": wp.array[wp.vec3], "out": wp.array2d[wp.vec3]})
_gather_object_transform_kernel = wp.overload(
    _gather_object_kernel, {"src": wp.array[wp.transform], "out": wp.array2d[wp.transform]}
)
_gather_object_spatial_kernel = wp.overload(
    _gather_object_kernel, {"src": wp.array[wp.spatial_vector], "out": wp.array2d[wp.spatial_vector]}
)


@wp.kernel(enable_backward=False)
def _gather_object_int_kernel(
    src: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    out: wp.array2d[wp.int32],
):
    object_index, i = wp.tid()
    out[object_index, i] = src[starts[object_index] + i]


@wp.kernel(enable_backward=False)
def _mark_object_membership_kernel(indices: wp.array[wp.int32], membership: wp.array[wp.int32]):
    i = indices[wp.tid()]
    if i >= 0 and i < membership.shape[0]:
        wp.atomic_max(membership, i, 1)


@wp.kernel(enable_backward=False)
def _object_membership_to_mask_kernel(membership: wp.array[wp.int32], mask: wp.array[wp.bool]):
    i = wp.tid()
    mask[i] = membership[i] != 0


@wp.kernel
def _scatter_object_kernel(
    values: wp.array2d[Any],
    starts: wp.array[wp.int32],
    mask: wp.array[wp.bool],
    dst: wp.array[Any],
):
    i, j = wp.tid()
    if mask and not mask[i]:
        return
    dst[starts[i] + j] = values[i, j]


_scatter_object_vec3_kernel = wp.overload(
    _scatter_object_kernel, {"values": wp.array2d[wp.vec3], "dst": wp.array[wp.vec3]}
)
_scatter_object_transform_kernel = wp.overload(
    _scatter_object_kernel, {"values": wp.array2d[wp.transform], "dst": wp.array[wp.transform]}
)
_scatter_object_spatial_kernel = wp.overload(
    _scatter_object_kernel, {"values": wp.array2d[wp.spatial_vector], "dst": wp.array[wp.spatial_vector]}
)


class _DeformableViewBase:
    """Share family-filtered selection, element ranges, and state-array access.

    Subclasses name their geometric family and the element ranges it records.
    State accessors come from the particle and body state mixins.
    """

    _family: ClassVar[Literal["curve", "surface", "volume", "point_set"]]
    """Geometric family whose ``Model`` labels, worlds, and ranges this view selects."""
    _range_attributes: ClassVar[tuple[tuple[str, str], ...]]
    """Pairs of element kind and the infix of its ``Model.<family>_<infix>_start/end`` range arrays."""

    def __init__(
        self,
        model: Model,
        pattern: str | list[str] | re.Pattern[str] | list[int],
        *,
        verbose: bool | None = None,
    ) -> None:
        family = self._family
        self.model = model
        self.device = model.device

        if verbose is None:
            verbose = wp.config.log_level <= wp.LOG_DEBUG

        labels = getattr(model, f"{family}_label")
        object_worlds = getattr(model, f"{family}_world").numpy().tolist()

        object_ids, global_object_ids = find_matching_ids(pattern, labels, object_worlds, model.world_count)

        # Keep every model world in the partition, including worlds without a
        # match. Equal adjacent offsets make empty worlds explicit to consumers.
        counts_per_world = [len(ids) for ids in object_ids]
        object_count = sum(counts_per_world)

        # Global deformable objects have no real model-world rows, so mixing them would make
        # the flat selection's world partition ambiguous.
        if object_count > 0 and global_object_ids:
            raise ValueError(
                f"Deformable pattern '{pattern}' matches global and per-world deformable objects, which is not supported"
            )

        if object_count == 0 and global_object_ids:
            object_count = len(global_object_ids)
            counts_per_world = [object_count]
            object_ids = [global_object_ids]

        if object_count == 0:
            raise KeyError(f"{type(self).__name__}: No {family} deformable objects matching pattern '{pattern}'")

        self.count = object_count
        """Number of selected deformable objects across all worlds."""
        self.count_per_world = counts_per_world[0] if all_equal(counts_per_world) else None
        """Selected deformable objects per model world, or None when the counts vary.

        Empty model worlds count as zero, so counts of ``[1, 0, 1]`` give ``None``.
        A global-only selection has one partition and returns :attr:`count`.
        """
        flat_ids = [i for ids in object_ids for i in ids]
        self.family = family
        """Geometric family selected by this view."""
        self.labels = [labels[i] for i in flat_ids]
        """Label of each selected deformable object, ordered world by world."""
        self.worlds = [object_worlds[i] for i in flat_ids]
        """Read-only Python list of model world indices, one per selected deformable object.

        :attr:`worlds_device` holds the same mapping on the model's device.
        Both are created with the view; editing either does not update the other.
        """
        deformable_object_boundaries = [0]
        for count in counts_per_world:
            deformable_object_boundaries.append(deformable_object_boundaries[-1] + count)
        self._deformable_object_boundaries = deformable_object_boundaries
        self.deformable_object_boundaries: wp.array[wp.int32] = wp.array(
            deformable_object_boundaries, dtype=wp.int32, device=self.device
        )
        """Device-side deformable-object boundaries by world.

        There is one boundary per model world plus a final end boundary.
        A global-only selection has two boundaries.

        World ``i`` spans selected deformable object indices from ``deformable_object_boundaries[i]`` to
        ``deformable_object_boundaries[i + 1]``, excluding the end. The final entry is the
        selected deformable object count. Treat this array as read-only. See :meth:`deformable_object_ranges`
        for the corresponding Python ranges and the global-only case.
        """
        self.worlds_device: wp.array[wp.int32] = wp.array(self.worlds, dtype=wp.int32, device=self.device)
        """Read-only device copy of :attr:`worlds`, shape ``(count,)``.

        Created on the model's device with the view. Each entry is the model world
        of that selected deformable object, or -1 for a global object.
        """

        # Element ranges are always available; only rectangular operations require homogeneity.
        self._mask_membership = wp.empty(self.count, dtype=wp.int32, device=self.device)
        self._ranges: dict[str, list[tuple[int, int]]] = {}
        self._starts: dict[str, wp.array[wp.int32]] = {}
        self._counts: dict[str, int | None] = {}
        self._required_lengths: dict[str, int] = {}
        # Key by the container, not the array: cached array views retain their backing arrays.
        self._attribute_arrays = weakref.WeakKeyDictionary()
        self._kinds = tuple(kind for kind, _attribute in self._range_attributes)
        for kind, attribute in self._range_attributes:
            starts = getattr(model, f"{family}_{attribute}_start").numpy()
            ends = getattr(model, f"{family}_{attribute}_end").numpy()
            kind_ranges = [(int(starts[i]), int(ends[i])) for i in flat_ids]
            sizes = {end - start for start, end in kind_ranges}
            self._counts[kind] = sizes.pop() if len(sizes) == 1 else None
            self._ranges[kind] = kind_ranges
            self._required_lengths[kind] = max((end for _start, end in kind_ranges), default=0)
            self._starts[kind] = wp.array([start for start, _end in kind_ranges], dtype=wp.int32, device=self.device)

        if verbose:
            elements = ", ".join(
                f"{self._counts[k] if self._counts[k] is not None else 'ragged'} {k}(s)" for k in self._kinds
            )
            logger.info(
                "%s '%s' (%s): %s deformable object(s) x [%s]",
                type(self).__name__,
                pattern,
                family,
                self.count,
                elements,
            )

    # raw ranges -------------------------------------------------------------

    def deformable_object_ranges(self) -> list[tuple[int, int]]:
        """Return one range of selected deformable-object indices per world.

        Each ``(start, end)`` pair slices :attr:`labels` or rows of batched state
        returned by this view. Use ``deformable_object_ranges()[world_id]`` to
        look up a world. The end is excluded. Empty worlds have equal start and
        end values. These are selected deformable object indices, not the simulation element
        indices returned by :meth:`ranges`.

        A global-only selection has one range, ``(0, count)``, and its
        :attr:`worlds_device` entries are all ``-1``. This single range is not indexed by a
        model world ID.

        Returns:
            One range per model world, including empty worlds, or one range for
            a global-only selection.
        """
        boundaries = self._deformable_object_boundaries
        return [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]

    def element_count(
        self,
        kind: AttributeFrequency | Literal["body", "joint", "particle", "triangle", "edge", "tetrahedron"],
    ) -> int | None:
        """Elements of ``kind`` per selected deformable object, or ``None`` when counts differ.

        Current rods record ``body``/``joint`` ranges, triangle surfaces record
        ``particle``/``triangle``/``edge`` ranges, tetrahedral volumes record
        ``particle``/``tetrahedron`` ranges, and point sets record ``particle``
        ranges. Batched reads and writes require a
        common count; :meth:`ranges` remains available when counts differ.
        ``particle_count`` and ``body_count`` are convenience properties for
        this query on their corresponding state element kinds.

        Args:
            kind: Element kind recorded by every selected deformable object: a
                :class:`~newton.Model.AttributeFrequency` member such as ``PARTICLE``
                or its lowercase name.

        Returns:
            Common number of elements per selected deformable object, or ``None``.

        Raises:
            TypeError: If ``kind`` is not an AttributeFrequency member or a string.
            ValueError: If the selected deformable objects do not record ``kind``.
        """
        return self._counts[self._validate_kind(kind)]

    def ranges(
        self,
        kind: AttributeFrequency | Literal["body", "joint", "particle", "triangle", "edge", "tetrahedron"],
    ) -> list[tuple[int, int]]:
        """``[start, end)`` element ranges of the selected deformable objects, in selection order.

        For consumers that need each deformable object's raw slice of the flat model arrays, e.g. to
        hand per-instance offsets to a renderer sync or to custom kernels. See
        :meth:`element_count` for the valid ``kind`` values.

        Native and USD curves include their construction-time root joints.
        After fixed-joint collapse, only surviving bodies and joints are exposed.
        A welded USD graph is one deformable object with the whole graph's
        body and joint ranges. Its per-curve import maps are separate and keep
        empty joint lists. See :ref:`deformable-objects-welded-usd-graphs`.

        Args:
            kind: Element kind recorded by every selected deformable object: a
                :class:`~newton.Model.AttributeFrequency` member or its lowercase name.

        Returns:
            One ``[start, end)`` range per selected deformable object.

        Raises:
            TypeError: If ``kind`` is not an AttributeFrequency member or a string.
            ValueError: If the selected deformable objects do not record ``kind``.
        """
        kind = self._validate_kind(kind)
        return list(self._ranges[kind])

    def starts(
        self,
        kind: AttributeFrequency | Literal["body", "joint", "particle", "triangle", "edge", "tetrahedron"],
    ) -> wp.array[wp.int32]:
        """Device-side element-range starts of the selected deformable objects, shape ``(count,)``.

        Together with :meth:`element_count` this drives custom kernels over the
        selection without a host round-trip; the view's own gather/scatter kernels use
        the same array. Treat the returned internal array as read-only.

        Args:
            kind: Element kind recorded by every selected deformable object: a
                :class:`~newton.Model.AttributeFrequency` member or its lowercase name.

        Returns:
            Device array containing one start index per selected deformable object.

        Raises:
            TypeError: If ``kind`` is not an AttributeFrequency member or a string.
            ValueError: If the selected deformable objects do not record ``kind``.
        """
        kind = self._validate_kind(kind)
        return self._starts[kind]

    # generic gather/scatter -------------------------------------------------

    def _validate_kind(self, kind: AttributeFrequency | str) -> str:
        """Return the element kind as the lowercase name used by the view's range tables."""
        if isinstance(kind, AttributeFrequency):
            kind = kind.name.lower()
        elif not isinstance(kind, str):
            raise TypeError("kind must be a Model.AttributeFrequency member or its lowercase name")
        if kind not in self._kinds:
            raise ValueError(
                f"Selected {self.family} deformable objects record {', '.join(self._kinds)} elements, not {kind!r}"
            )
        return kind

    def _element_count(self, kind: AttributeFrequency | str) -> int:
        kind = self._validate_kind(kind)
        count = self._counts[kind]
        if count is None:
            sizes = sorted({end - start for start, end in self._ranges[kind]})
            raise ValueError(
                f"Varying {kind} counts per {self.family} deformable object cannot form a batched array "
                f"(got {sizes}); use ranges({kind!r}) and direct slices instead"
            )
        return count

    def _validate_state_array(self, kind: str, array: wp.array[Any], dtype: Any) -> None:
        if not isinstance(array, wp.array) or array.ndim != 1:
            raise ValueError("Expected a one-dimensional Warp state array")
        if not wp.types.types_equal(array.dtype, dtype):
            raise ValueError(f"Expected state array dtype {dtype.__name__}, got {array.dtype.__name__}")
        if array.device != self.device:
            raise ValueError(f"Expected state array on device {self.device}, got {array.device}")
        required = self._required_lengths[kind]
        if array.shape[0] < required:
            raise ValueError(f"Expected state array with at least {required} {kind} elements, got {array.shape[0]}")

    def _get_attribute_array(self, kind: str, name: str, source: Model | State) -> tuple[wp.array2d[Any], bool]:
        """Cache per source container and follow its current data and gradient arrays."""
        src = getattr(source, name)
        src_grad = src.grad if src.requires_grad else None
        key = (kind, name)
        try:
            entries = self._attribute_arrays.get(source)
            if entries is None:
                entries = self._attribute_arrays[source] = {}
        except TypeError:
            # Match ArticulationView for containers that cannot be weakly referenced.
            return self._create_attribute_array(kind, src)
        entry = entries.get(key)
        if entry is not None and entry[1] is src and entry[2] is src_grad:
            return entry[0]
        result = self._create_attribute_array(kind, src)
        # Captured allocations belong to their graph, not the ordinary getter cache.
        if not wp.get_device(self.device).is_capturing:
            entries[key] = (result, src, src_grad)
        return result

    def _create_attribute_array(self, kind: str, src: wp.array[Any]) -> tuple[wp.array2d[Any], bool]:
        """Return the read buffer and whether it needs a gather on each read."""
        count = self._element_count(kind)
        shape = (self.count, count)
        if count == 0:
            return wp.empty(shape, dtype=src.dtype, device=src.device, requires_grad=src.requires_grad), False

        starts = [start for start, _end in self._ranges[kind]]

        def make_view(data: wp.array[Any], start: int, row_count: int, row_stride: int):
            value_stride = data.strides[0]
            result = wp.array(
                ptr=int(data.ptr) + start * value_stride,
                dtype=data.dtype,
                shape=(row_count, count),
                strides=(row_stride * value_stride, value_stride),
                device=data.device,
                copy=False,
            )
            result._ref = data
            return result

        row_stride = count if self.count == 1 else starts[1] - starts[0]
        if all(start == starts[0] + row * row_stride for row, start in enumerate(starts)):
            grad = None if src.grad is None else make_view(src.grad, starts[0], self.count, row_stride)
            result = make_view(src, starts[0], self.count, row_stride)
            result.grad = grad
            return result, False

        return wp.empty(shape, dtype=src.dtype, device=src.device, requires_grad=src.requires_grad), True

    def _gather(
        self,
        kind: str,
        name: str,
        source: Model | State,
        kernel: Any,
        dtype: Any,
    ) -> wp.array2d[Any]:
        count = self._element_count(kind)
        src = getattr(source, name)
        self._validate_state_array(kind, src, dtype)
        out, needs_gather = self._get_attribute_array(kind, name, source)
        if needs_gather:
            wp.launch(kernel, dim=(self.count, count), inputs=[src, self._starts[kind], out], device=self.device)
        return out

    def set_mask_from_indices(
        self,
        mask: wp.array[wp.bool],
        deformable_object_indices: Any,
    ) -> None:
        """Replace a caller-owned mask with the selected deformable objects.

        Indices refer to rows of this view, not model-global IDs. Their order
        does not reorder values passed to setters. Repeats select an object
        once. An empty selector clears the mask. Device inputs need no host
        copy or temporary allocation and can change between CUDA graph replays.

        Args:
            mask: Output Boolean array with shape ``(count,)`` on the view's
                device. Non-overlapping strided arrays are supported.
            deformable_object_indices: Host integer sequence outside capture,
                or a one-dimensional ``int32`` Warp array on the view's device.
                Invalid host indices raise; invalid device indices are ignored,
                so fixed-capacity device selectors may use ``-1`` for unused entries.

        Raises:
            TypeError: If the output is not a Warp array or a host index is not
                an integer. Booleans are not indices.
            ValueError: If shapes, dtypes, devices, host bounds, or output strides
                are invalid. Validation failures leave the output unchanged.
            RuntimeError: If host indices are passed during CUDA capture.
        """
        if not isinstance(mask, wp.array):
            raise TypeError("Expected mask to be a caller-owned Warp array")
        self._resolve_mask(mask)
        if self.count > 1 and abs(mask.strides[0]) < type_size_in_bytes(wp.bool):
            raise ValueError("Output mask entries must not overlap")
        indices = deformable_object_indices
        if isinstance(indices, wp.array):
            if indices.ndim != 1 or indices.dtype is not wp.int32:
                raise ValueError("Expected deformable_object_indices to be a one-dimensional int32 array")
            if indices.device != self.device:
                raise ValueError(f"Expected deformable_object_indices on device {self.device}, got {indices.device}")
        else:
            if self.device.is_capturing:
                raise RuntimeError("Create indices as a Warp array on the view's device before CUDA capture")
            validated = []
            for value in indices:
                if isinstance(value, (bool, np.bool_)):
                    raise TypeError("deformable_object_indices entries must be integers, not booleans")
                index = operator.index(value)
                if not 0 <= index < self.count:
                    raise ValueError(f"deformable_object_indices entries must be in [0, {self.count})")
                validated.append(index)
            indices = wp.array(validated, dtype=wp.int32, device=self.device)

        # Atomic integer marking handles duplicate indices safely. Backward reads
        # the caller's Boolean mask, never this reusable conversion scratch.
        self._mask_membership.zero_()
        wp.launch(
            _mark_object_membership_kernel,
            dim=indices.size,
            inputs=[indices],
            outputs=[self._mask_membership],
            device=self.device,
            record_tape=False,
        )
        wp.launch(
            _object_membership_to_mask_kernel,
            dim=self.count,
            inputs=[self._mask_membership],
            outputs=[mask],
            device=self.device,
            record_tape=False,
        )

    def _resolve_mask(self, mask: Any) -> wp.array[wp.bool] | None:
        if mask is None:
            return None
        if not isinstance(mask, wp.array):
            if self.device.is_capturing:
                raise RuntimeError("Create mask as a Warp array on the view's device before CUDA capture")
            mask = np.asarray(mask)
            if mask.dtype != np.bool_:
                raise ValueError("Expected Boolean mask")
            mask = wp.array(mask, dtype=wp.bool, device=self.device)
        if mask.dtype is not wp.bool:
            raise ValueError(f"Expected Boolean mask, got dtype {mask.dtype}")
        if mask.shape != (self.count,):
            raise ValueError(f"Expected mask shape ({self.count},), got {mask.shape}")
        if mask.device != self.device:
            raise ValueError(f"Expected mask on device {self.device}, got {mask.device}")
        return mask

    def _scatter(
        self,
        kind: str,
        values: Any,
        kernel: Any,
        dst: wp.array[Any],
        dtype: Any,
        mask: Any = None,
    ) -> None:
        count = self._element_count(kind)
        self._validate_state_array(kind, dst, dtype)
        if self.device.is_capturing and not isinstance(values, wp.array):
            raise RuntimeError("Create values as a Warp array on the view's device before CUDA capture")
        if values is None:
            raise ValueError("Expected values, got None")
        expected_shape = (self.count, count)
        if not isinstance(values, wp.array):
            expected_host_shape = (*expected_shape, type_size(dtype))
            try:
                values = np.asarray(values, dtype=np.float32).reshape(expected_host_shape)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Expected numeric values that can be reshaped to {expected_host_shape}") from error
            values = wp.array(values, dtype=dtype, shape=expected_shape, device=self.device)
        if values.shape != expected_shape:
            raise ValueError(f"Expected values shape {expected_shape}, got {values.shape}")
        if not wp.types.types_equal(values.dtype, dtype):
            raise ValueError(f"Expected values dtype {dtype.__name__}, got {values.dtype.__name__}")
        if values.device != self.device:
            raise ValueError(f"Expected values on device {self.device}, got {values.device}")
        mask = self._resolve_mask(mask)
        if self.count and count and values.size and dst.size:
            # Strided getters may alias the target even when their pointers differ.
            # Reject overlap without a device readback or a hidden copy.
            def byte_bounds(array):
                offsets = [(size - 1) * stride for size, stride in zip(array.shape, array.strides, strict=True)]
                return (
                    array.ptr + sum(min(0, offset) for offset in offsets),
                    array.ptr + sum(max(0, offset) for offset in offsets) + type_size_in_bytes(array.dtype),
                )

            values_start, values_end = byte_bounds(values)
            dst_start, dst_end = byte_bounds(dst)
            if values_start < dst_end and dst_start < values_end:
                raise ValueError("values must not overlap the target state array; use wp.clone() to copy them first")
        wp.launch(
            kernel,
            dim=(self.count, count),
            inputs=[values, self._starts[kind], mask],
            outputs=[dst],
            device=self.device,
        )


class _ParticleStateMixin:
    """Read and write particle state for deformable views whose family records particle ranges.

    Combine with :class:`_DeformableViewBase`, which provides the selection and
    the gather/scatter helpers used here.
    """

    @property
    def particle_count(self) -> int | None:
        """Particles per selected deformable object, or ``None`` when counts differ."""
        return self._counts["particle"]

    def get_particle_inv_masses(self, source: Model) -> wp.array2d[wp.float32]:
        """Return particle inverse masses [1/kg] for the selected deformable objects.

        The result shares Model storage or uses a reusable read buffer. Use
        ``wp.clone()`` to save an independent snapshot; do not edit the result.

        Args:
            source: Model whose particle numbering matches this view.
                This property is not stored on State.

        Returns:
            Inverse masses with shape ``(count, particle_count)``.

        Raises:
            AttributeError: If the source does not provide particle inverse masses.
            ValueError: If particle counts differ or the source array's rank,
                dtype, device, or length is incompatible with the selection.
        """
        return self._gather("particle", "particle_inv_mass", source, _gather_object_float_kernel, wp.float32)

    def get_particle_flags(self, source: Model) -> wp.array2d[wp.int32]:
        """Return :class:`~newton.ParticleFlags` bitmasks for the selected deformable objects.

        The result shares Model storage or uses a reusable read buffer. Use
        ``wp.clone()`` to save an independent snapshot; do not edit the result.

        Args:
            source: Model whose particle numbering matches this view.
                This property is not stored on State.

        Returns:
            Integer bitmasks with shape ``(count, particle_count)``.

        Raises:
            AttributeError: If the source does not provide particle flags.
            ValueError: If particle counts differ or the source array's rank,
                dtype, device, or length is incompatible with the selection.
        """
        return self._gather("particle", "particle_flags", source, _gather_object_int_kernel, wp.int32)

    def get_particle_positions(
        self,
        source: Model | State,
    ) -> wp.array2d[wp.vec3]:
        """Return particle positions [m] for the selected deformable objects.

        Args:
            source: Model initial state or simulation state to read.

        Returns:
            Particle positions with shape ``(count, particle_count)``.

        Raises:
            ValueError: If particle counts differ or the source array's rank,
                dtype, device, or length is incompatible with the selection.
        """
        return self._gather("particle", "particle_q", source, _gather_object_vec3_kernel, wp.vec3)

    def set_particle_positions(
        self,
        target: Model | State,
        values: Any,
        *,
        mask: Any = None,
    ) -> None:
        """Write particle positions for the masked deformable objects.

        Values stay in view order, including rows that are masked off. Keep
        values and masks unchanged until backward completes when using a tape.
        Preallocated device inputs require no temporary arrays during capture.

        Args:
            target: Model initial state or simulation state to update.
            values: Particle positions [m], shape
                ``(count, particle_count)``. Must not share storage
                with the target array; clone live getter results before writing.
                Host inputs are reshaped with a final axis of length 3. None is invalid.
            mask: Boolean array of shape ``(count,)`` on the view's device, or
                a host Boolean sequence outside capture. True updates that
                selected deformable object. None updates the whole selection.

        Raises:
            ValueError: If element counts, array shapes/dtypes/devices, mask,
                target capacity, or non-overlap requirements are not satisfied.
            RuntimeError: If host values or a host mask are passed during CUDA capture.
        """
        self._scatter("particle", values, _scatter_object_vec3_kernel, target.particle_q, wp.vec3, mask)

    def get_particle_velocities(
        self,
        source: Model | State,
    ) -> wp.array2d[wp.vec3]:
        """Return particle velocities [m/s] for the selected deformable objects.

        Args:
            source: Model initial state or simulation state to read.

        Returns:
            Particle velocities with shape ``(count, particle_count)``.

        Raises:
            ValueError: If particle counts differ or the source array's rank,
                dtype, device, or length is incompatible with the selection.
        """
        return self._gather("particle", "particle_qd", source, _gather_object_vec3_kernel, wp.vec3)

    def set_particle_velocities(
        self,
        target: Model | State,
        values: Any,
        *,
        mask: Any = None,
    ) -> None:
        """Write particle velocities for the masked deformable objects.

        Values stay in view order, including rows that are masked off. Keep
        values and masks unchanged until backward completes when using a tape.
        Preallocated device inputs require no temporary arrays during capture.

        Args:
            target: Model initial state or simulation state to update.
            values: Particle velocities [m/s], shape
                ``(count, particle_count)``. Must not share storage
                with the target array; clone live getter results before writing.
                Host inputs are reshaped with a final axis of length 3. None is invalid.
            mask: Boolean array of shape ``(count,)`` on the view's device, or
                a host Boolean sequence outside capture. True updates that
                selected deformable object. None updates the whole selection.

        Raises:
            ValueError: If element counts, array shapes/dtypes/devices, mask,
                target capacity, or non-overlap requirements are not satisfied.
            RuntimeError: If host values or a host mask are passed during CUDA capture.
        """
        self._scatter("particle", values, _scatter_object_vec3_kernel, target.particle_qd, wp.vec3, mask)


class _BodyStateMixin:
    """Read and write body state for deformable views whose family records body ranges.

    Combine with :class:`_DeformableViewBase`, which provides the selection and
    the gather/scatter helpers used here.
    """

    @property
    def body_count(self) -> int | None:
        """Bodies per selected deformable object, or ``None`` when counts differ."""
        return self._counts["body"]

    def get_body_transforms(
        self,
        source: Model | State,
    ) -> wp.array2d[wp.transform]:
        """Body transforms, shape ``(count, body_count)``.

        Each transform contains a world-space translation [m] and a unitless
        quaternion.

        Args:
            source: Model initial state or simulation state to read.

        Returns:
            Body transforms with shape ``(count, body_count)``.

        Raises:
            ValueError: If body counts differ or the source array's rank,
                dtype, device, or length is incompatible with the selection.
        """
        return self._gather("body", "body_q", source, _gather_object_transform_kernel, wp.transform)

    def set_body_transforms(
        self,
        target: Model | State,
        values: Any,
        *,
        mask: Any = None,
    ) -> None:
        """Write body transforms for the masked deformable objects.

        Values stay in view order, including rows that are masked off. Keep
        values and masks unchanged until backward completes when using a tape.
        Preallocated device inputs require no temporary arrays during capture.

        Args:
            target: Model initial state or simulation state to update.
            values: Body transforms with world-space translation [m] and a unitless quaternion, shape
                ``(count, body_count)``. Must not share storage
                with the target array; clone live getter results before writing.
                Host inputs are reshaped with a final axis of length 7. None is invalid.
            mask: Boolean array of shape ``(count,)`` on the view's device, or
                a host Boolean sequence outside capture. True updates that
                selected deformable object. None updates the whole selection.

        Raises:
            ValueError: If element counts, array shapes/dtypes/devices, mask,
                target capacity, or non-overlap requirements are not satisfied.
            RuntimeError: If host values or a host mask are passed during CUDA capture.
        """
        self._scatter("body", values, _scatter_object_transform_kernel, target.body_q, wp.transform, mask)

    def get_body_velocities(
        self,
        source: Model | State,
    ) -> wp.array2d[wp.spatial_vector]:
        """Body velocities, shape ``(count, body_count)``.

        Each value follows ``(v_com_world, omega_world)``: linear velocity [m/s]
        followed by angular velocity [rad/s].

        Args:
            source: Model initial state or simulation state to read.

        Returns:
            Body velocities with shape ``(count, body_count)``.

        Raises:
            ValueError: If body counts differ or the source array's rank,
                dtype, device, or length is incompatible with the selection.
        """
        return self._gather("body", "body_qd", source, _gather_object_spatial_kernel, wp.spatial_vector)

    def set_body_velocities(
        self,
        target: Model | State,
        values: Any,
        *,
        mask: Any = None,
    ) -> None:
        """Write body velocities for the masked deformable objects.

        Values stay in view order, including rows that are masked off. Keep
        values and masks unchanged until backward completes when using a tape.
        Preallocated device inputs require no temporary arrays during capture.

        Args:
            target: Model initial state or simulation state to update.
            values: Body velocities in (v_com_world, omega_world) order [m/s, rad/s], shape
                ``(count, body_count)``. Must not share storage
                with the target array; clone live getter results before writing.
                Host inputs are reshaped with a final axis of length 6. None is invalid.
            mask: Boolean array of shape ``(count,)`` on the view's device, or
                a host Boolean sequence outside capture. True updates that
                selected deformable object. None updates the whole selection.

        Raises:
            ValueError: If element counts, array shapes/dtypes/devices, mask,
                target capacity, or non-overlap requirements are not satisfied.
            RuntimeError: If host values or a host mask are passed during CUDA capture.
        """
        self._scatter("body", values, _scatter_object_spatial_kernel, target.body_qd, wp.spatial_vector, mask)


class DeformableCurveView(_BodyStateMixin, _DeformableViewBase):
    """Select curves by label and read or update their segment body state.

    .. experimental::

       This API may change while deformable selection is developed.

    Currently supports rod-backed curves with body and joint ranges. The family
    describes geometry, not a solver: particle-based curves are not supported yet.
    Matching surfaces, volumes, and point sets are excluded from the selection.

    After fixed-joint collapse, the view describes the curve's surviving segment
    bodies and joints. Curves with no remaining bodies are omitted. Use
    :meth:`~newton.ModelBuilder.collapse_fixed_joints` with ``joints_to_keep``
    to preserve the original segment layout.

    See :ref:`deformable-selection` for world layout, getter-result lifetime,
    masked writes, and CUDA graph capture.

    Args:
        model: Model containing the finalized deformable objects.
        pattern: Label glob, list of label globs, compiled regular expression,
            or unique ascending indices into :attr:`~newton.Model.curve_label`.
        verbose: If True, log a short selection summary. If None, follow Warp's
            logging level.
    """

    _family = "curve"
    _range_attributes = (("body", "body"), ("joint", "joint"))


class DeformableSurfaceView(_ParticleStateMixin, _DeformableViewBase):
    """Select surfaces by label and read or update their particle state.

    .. experimental::

       This API may change while deformable selection is developed.

    Currently supports triangle surfaces with particle, triangle, and edge ranges.
    Particle getters also read inverse masses and flags from the Model.
    The family describes geometry, not a solver. Matching curves, volumes, and
    point sets are excluded from the selection.

    See :ref:`deformable-selection` for world layout, getter-result lifetime,
    masked writes, and CUDA graph capture.

    Args:
        model: Model containing the finalized deformable objects.
        pattern: Label glob, list of label globs, compiled regular expression,
            or unique ascending indices into :attr:`~newton.Model.surface_label`.
        verbose: If True, log a short selection summary. If None, follow Warp's
            logging level.
    """

    _family = "surface"
    _range_attributes = (("particle", "particle"), ("triangle", "tri"), ("edge", "edge"))


class DeformableVolumeView(_ParticleStateMixin, _DeformableViewBase):
    """Select volumes by label and read or update their particle state.

    .. experimental::

       This API may change while deformable selection is developed.

    Currently supports tetrahedral volumes with particle and tetrahedron ranges.
    Particle getters also read inverse masses and flags from the Model.
    The family describes geometry, not a solver. Particle-only objects such as
    MPM materials are point sets; use :class:`DeformablePointSetView` for them.
    Matching curves, surfaces, and point sets are excluded from the selection.

    See :ref:`deformable-selection` for world layout, getter-result lifetime,
    masked writes, and CUDA graph capture.

    Args:
        model: Model containing the finalized deformable objects.
        pattern: Label glob, list of label globs, compiled regular expression,
            or unique ascending indices into :attr:`~newton.Model.volume_label`.
        verbose: If True, log a short selection summary. If None, follow Warp's
            logging level.
    """

    _family = "volume"
    _range_attributes = (("particle", "particle"), ("tetrahedron", "tet"))


class DeformablePointSetView(_ParticleStateMixin, _DeformableViewBase):
    """Select point sets by label and read or update their particle state.

    .. experimental::

       This API may change while deformable selection is developed.

    Point sets are particle-only deformable objects, such as granular, snow, or
    fluid materials, with particle ranges and no connectivity. They are recorded
    by :meth:`~newton.ModelBuilder.add_particle_grid`, by
    :meth:`~newton.ModelBuilder.add_particles` with a ``label``, and by USD
    simulation ``Points`` imports. Particle getters also read inverse masses and
    flags from the Model. Solver-owned per-particle state, such as MPM
    deformation history, is not covered by the view's accessors; use
    :meth:`ranges` to address it. Matching curves, surfaces, and volumes are
    excluded from the selection.

    See :ref:`deformable-selection` for world layout, getter-result lifetime,
    masked writes, and CUDA graph capture.

    Args:
        model: Model containing the finalized deformable objects.
        pattern: Label glob, list of label globs, compiled regular expression,
            or unique ascending indices into :attr:`~newton.Model.point_set_label`.
        verbose: If True, log a short selection summary. If None, follow Warp's
            logging level.
    """

    _family = "point_set"
    _range_attributes = (("particle", "particle"),)
