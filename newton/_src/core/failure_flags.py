# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared device-side runtime failure-flag clearing and host checking helpers."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntFlag

import numpy as np
import warp as wp

from ..exceptions import NewtonWarning
from ..utils.deprecation import external_stacklevel


@dataclass(frozen=True)
class FailureFlagSpec:
    """Metadata describing one bit in a component's ``failure_flags`` bitmask.

    Attributes:
        flag: Single-bit :class:`enum.IntFlag` member in ``1 .. (1 << 31)``.
        message: Human-readable description naming the cause and remedy.
        raises: When ``True``, :func:`check_failure_flags` raises
            :class:`RuntimeError` even with ``strict=False``; when ``False``,
            it emits :class:`~newton.NewtonWarning` unless ``strict=True``.
    """

    flag: IntFlag
    message: str
    raises: bool = False

    def __post_init__(self) -> None:
        value = int(self.flag)
        if value <= 0 or value >= (1 << 32):
            raise ValueError(f"FailureFlagSpec.flag must fit in uint32 (1 .. 0xffffffff), got {value!r}.")


@wp.kernel(enable_backward=False)
def _clear_failure_flags_masked_kernel(
    failure_flags: wp.array[wp.uint32],
    world_mask: wp.array[wp.bool],
):
    tid = wp.tid()
    if world_mask[tid]:
        failure_flags[tid] = wp.uint32(0)


def clear_failure_flags(
    failure_flags: wp.array[wp.uint32],
    world_mask: wp.array[wp.bool] | None = None,
) -> None:
    """Clear latched failure flags for all worlds or for worlds selected by ``world_mask``."""
    if world_mask is None:
        failure_flags.zero_()
        return
    wp.launch(
        kernel=_clear_failure_flags_masked_kernel,
        dim=failure_flags.shape[0],
        inputs=[failure_flags, world_mask],
        device=failure_flags.device,
        record_tape=False,
    )


def _format_world_slots(slots: np.ndarray, world_count: int) -> str:
    """Format flagged world-slot indices into a concise human-readable string."""
    if world_count == 0:
        return "global world -1"
    if slots.size == world_count + 1:
        return "all worlds"
    has_global = bool(slots.size and slots[-1] == world_count)
    local = slots[:-1] if has_global else slots
    parts: list[str] = []
    if local.size == 1:
        parts.append(f"world {int(local[0])}")
    elif local.size > 1:
        preview = local[:16].tolist()
        if local.size > 16:
            parts.append(f"worlds {preview} ({local.size} worlds total)")
        else:
            parts.append(f"worlds {preview}")
    if has_global:
        parts.append("global world -1")
    return " and ".join(parts)


def check_failure_flags(
    failure_flags: wp.array[wp.uint32],
    specs: Sequence[FailureFlagSpec],
    *,
    owner_name: str,
    strict: bool = False,
    clear: bool = False,
) -> None:
    """Warn or raise on the host if any failures were recorded in ``failure_flags``.

    Args:
        failure_flags: Per-world ``wp.uint32`` bitmask of shape ``(world_count + 1,)``.
        specs: Flag metadata describing each known bit's message and default behavior.
        owner_name: Component name included in warnings and exceptions.
        strict: When ``True``, raise :class:`RuntimeError` for any set flag instead
            of emitting :class:`~newton.NewtonWarning` for warning-only flags.
        clear: When ``True``, zero ``failure_flags`` after reading it.

    Raises:
        RuntimeError: If called during graph capture, if a flag configured to
            raise by default is set, or if ``strict=True`` and any flag is set.
    """
    if failure_flags.device.is_capturing:
        raise RuntimeError(f"{owner_name}.check_failures() must run outside graph capture.")

    flags = failure_flags.numpy()
    if flags.size == 0:
        if clear:
            failure_flags.zero_()
        return
    combined = int(np.bitwise_or.reduce(flags))
    if combined == 0:
        if clear:
            failure_flags.zero_()
        return

    world_count = int(flags.shape[0]) - 1
    known_mask = 0
    raise_details: list[str] = []
    warn_details: list[str] = []
    for spec in specs:
        bit = int(spec.flag)
        known_mask |= bit
        if not (combined & bit):
            continue
        slots = np.flatnonzero(flags & np.uint32(bit))
        where = _format_world_slots(slots, world_count)
        entry = f"{spec.flag.name} ({where}): {spec.message}"
        if strict or spec.raises:
            raise_details.append(entry)
        else:
            warn_details.append(entry)

    unknown = combined & ~known_mask
    if unknown:
        slots = np.flatnonzero(flags & np.uint32(unknown))
        where = _format_world_slots(slots, world_count)
        entry = f"UNKNOWN(0x{unknown:x}) ({where}): unrecognized failure flag bit(s) set."
        if strict:
            raise_details.append(entry)
        else:
            warn_details.append(entry)

    if clear:
        failure_flags.zero_()

    if raise_details:
        all_details = [*raise_details, *warn_details]
        raise RuntimeError(f"{owner_name} reported runtime failure(s): {'; '.join(all_details)}")

    if warn_details:
        warnings.warn(
            f"{owner_name} reported runtime failure(s): {'; '.join(warn_details)}",
            NewtonWarning,
            stacklevel=external_stacklevel(),
        )
