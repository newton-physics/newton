# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Resolution of shape groups (:meth:`ModelBuilder.add_shape_group`) into the shapes they hold."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..geometry.flags import ShapeFlags

ShapeSelector = str | list[str] | re.Pattern[str] | list[int]
"""Label glob, list of globs, compiled regex, or list of shape indices; see :ref:`label-matching`."""


@dataclass(frozen=True)
class ShapeGroupRule:
    """Criteria of a group defined by :meth:`ModelBuilder.add_shape_group`; a shape must match every one set."""

    shapes: ShapeSelector | None
    """Shapes the group may hold, or ``None`` for any."""
    flags: int
    """:class:`~newton.ShapeFlags` a shape needs any of, or ``0`` for any."""
    groups: tuple[str, ...] | None
    """Groups a shape needs to be in any of, or ``None`` for any."""
    exclude_groups: tuple[str, ...]
    """Groups whose shapes are left out."""
    exclude_shapes: ShapeSelector | None
    """Shapes left out."""

    @property
    def references(self) -> tuple[str, ...]:
        """Groups the rule depends on."""
        return (*(self.groups or ()), *self.exclude_groups)


@dataclass(frozen=True)
class ShapeGroup:
    """Resolved shape group of a :class:`~newton.Model`."""

    shapes: np.ndarray
    """Sorted indices of the group's shapes, int32."""
    variants: np.ndarray
    """Sorted indices of the variant shapes in the group, int32; a variant row is skipped while the shape it holds is not one."""


def validate_shape_group_names(names: Sequence[str] | None, what: str) -> tuple[str, ...]:
    """``names`` as a tuple without repeats, after checking that they are non-empty strings."""
    if not names:
        return ()
    if isinstance(names, str):
        raise TypeError(f"{what} expects a sequence of shape group names, got the string {names!r}.")
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{what}: shape group names must be non-empty strings, got {name!r}.")
    return tuple(dict.fromkeys(names))


def query_shape_flags(flags: np.ndarray, opacity: np.ndarray | None, variant_rows: np.ndarray) -> np.ndarray:
    """Shape flags as shape queries see them: fully transparent shapes, except variant rows, are not visible."""
    if opacity is None or len(opacity) == 0:
        return flags
    transparent = np.asarray(opacity) <= 0.0
    transparent[variant_rows] = False
    return np.where(transparent, flags & ~int(ShapeFlags.VISIBLE), flags)


def check_shape_selector(selector: ShapeSelector) -> None:
    """Raise if ``selector`` is not a valid shape selector."""
    from ..utils.selection import match_labels  # noqa: PLC0415

    match_labels([], selector)


def _selector_mask(selector: ShapeSelector, labels: Sequence[str]) -> np.ndarray:
    from ..utils.selection import match_labels  # noqa: PLC0415

    indices = np.asarray(match_labels(labels, selector), dtype=np.int64)
    if len(indices) and (indices.min() < 0 or indices.max() >= len(labels)):
        raise IndexError(f"Shape index out of range [0, {len(labels)}) in shape group selector.")
    mask = np.zeros(len(labels), dtype=bool)
    mask[indices] = True
    return mask


def resolve_shape_groups(
    shape_groups: Sequence[tuple[str, ...]],
    rules: Mapping[str, ShapeGroupRule],
    *,
    labels: Sequence[str],
    flags: np.ndarray,
) -> dict[str, np.ndarray]:
    """Membership mask of each group: the shapes assigned to it and those matching its rule.

    Args:
        shape_groups: Names of the groups each shape is assigned to.
        rules: Rule of each group defined by criteria.
        labels: Shape labels.
        flags: Shape flags as seen by queries; see :func:`query_shape_flags`.

    Raises:
        ValueError: If a rule names an unknown group.
    """
    shape_count = len(shape_groups)
    # Shapes share few distinct group tuples, so test names per tuple rather than per shape.
    codes: dict[tuple[str, ...], int] = {}
    shape_code = np.fromiter((codes.setdefault(g, len(codes)) for g in shape_groups), np.int32, shape_count)
    known = dict.fromkeys([*(name for groups in codes for name in groups), *rules])
    resolved: dict[str, np.ndarray] = {}

    def resolve(name: str) -> np.ndarray:
        mask = resolved.get(name)
        if mask is not None:
            return mask
        if name not in known:
            names = ", ".join(repr(group) for group in known) or "none"
            raise ValueError(f"Unknown shape group {name!r}; known shape groups: {names}.")
        mask = np.fromiter((name in groups for groups in codes), bool, len(codes))[shape_code]
        rule = rules.get(name)
        if rule is not None:
            matched = np.ones(shape_count, dtype=bool)
            if rule.shapes is not None:
                matched &= _selector_mask(rule.shapes, labels)
            if rule.flags:
                matched &= (flags & rule.flags) != 0
            if rule.groups is not None:
                matched &= np.logical_or.reduce([resolve(group) for group in rule.groups], initial=False)
            for group in rule.exclude_groups:
                matched &= ~resolve(group)
            if rule.exclude_shapes is not None:
                matched &= ~_selector_mask(rule.exclude_shapes, labels)
            mask |= matched
        resolved[name] = mask
        return mask

    for name in known:
        resolve(name)
    return resolved
