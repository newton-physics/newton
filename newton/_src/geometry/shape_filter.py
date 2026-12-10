# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .flags import ShapeFlags

if TYPE_CHECKING:
    from ..sim import Model

ShapeSelector = str | list[str] | re.Pattern[str] | list[int]
"""Label glob, list of globs, compiled regex, or list of shape indices."""

SHAPE_GROUP_MAX_COUNT = 32
"""Maximum number of shape groups, one bit of :attr:`Model.shape_groups` each."""


@dataclass(frozen=True, kw_only=True)
class ShapeFilter:
    """Shapes matching every criterion that is set, for queries such as ray casts; see :ref:`shape-filtering`."""

    flags: ShapeFlags | int | None = None
    """Accept shapes with any of these :class:`~newton.ShapeFlags`; ``None`` accepts any.

    Transparent shapes are not ``VISIBLE``; variant rows (:meth:`~newton.ModelBuilder.add_body_variants`)
    are selected from the flags of all their variants.
    """

    groups: Sequence[str] | None = None
    """Accept shapes in any of these groups; ``None`` accepts any."""

    shapes: ShapeSelector | None = None
    """Accept shapes matching this label or index selector; ``None`` accepts any."""

    exclude_groups: Sequence[str] = ()
    """Reject shapes in any of these groups."""

    exclude_shapes: ShapeSelector | None = None
    """Reject shapes matching this label or index selector."""

    def __post_init__(self) -> None:
        # Tuples keep filters hashable.
        for name in ("groups", "exclude_groups"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise TypeError(f"ShapeFilter.{name} expects a sequence of group names, got the string {value!r}.")
            if value is not None:
                object.__setattr__(self, name, tuple(value))
        for name in ("shapes", "exclude_shapes"):
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))

    def select(self, model: Model) -> np.ndarray:
        """Return the sorted indices of the shapes of ``model`` this filter selects."""
        mask = _shape_filter_mask(
            self,
            flags=model._shape_filter_flags(),
            groups=model.shape_groups.numpy() if model.shape_groups is not None else None,
            labels=model.shape_label,
            group_names=model.shape_group_names,
        )
        return np.flatnonzero(mask).astype(np.int32)


def _shape_group_bits(names: Sequence[str], group_names: Sequence[str]) -> int:
    """Bit mask of ``names`` within ``group_names``."""
    bits = 0
    for name in names:
        try:
            bits |= 1 << group_names.index(name)
        except ValueError:
            known = ", ".join(repr(group) for group in group_names) or "none"
            raise ValueError(f"Unknown shape group {name!r}; known shape groups: {known}.") from None
    return bits


def _shape_selector_mask(selector: ShapeSelector, labels: Sequence[str]) -> np.ndarray:
    """Host mask of the shapes matching ``selector``."""
    from ..utils.selection import match_labels  # noqa: PLC0415

    mask = np.zeros(len(labels), dtype=bool)
    if isinstance(selector, tuple):
        selector = list(selector)
    indices = np.asarray(match_labels(labels if isinstance(labels, list) else list(labels), selector), dtype=np.int64)
    if len(indices) and (indices.min() < 0 or indices.max() >= len(labels)):
        raise IndexError(f"Shape index out of range [0, {len(labels)}) in shape selector.")
    mask[indices] = True
    return mask


def _shape_filter_mask(
    shape_filter: ShapeFilter,
    *,
    flags: np.ndarray,
    groups: np.ndarray | None,
    labels: Sequence[str],
    group_names: Sequence[str],
) -> np.ndarray:
    """Host mask of the shapes ``shape_filter`` selects."""
    flags = np.asarray(flags, dtype=np.int64)
    groups = np.zeros(len(flags), dtype=np.int64) if groups is None else np.asarray(groups, dtype=np.int64)
    mask = np.ones(len(flags), dtype=bool)
    if shape_filter.flags is not None:
        mask &= (flags & int(shape_filter.flags)) != 0
    if shape_filter.groups is not None:
        mask &= (groups & _shape_group_bits(shape_filter.groups, group_names)) != 0
    if shape_filter.exclude_groups:
        mask &= (groups & _shape_group_bits(shape_filter.exclude_groups, group_names)) == 0
    if shape_filter.shapes is not None:
        mask &= _shape_selector_mask(shape_filter.shapes, labels)
    if shape_filter.exclude_shapes is not None:
        mask &= ~_shape_selector_mask(shape_filter.exclude_shapes, labels)
    return mask
