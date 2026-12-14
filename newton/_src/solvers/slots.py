# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device allocation of prebuilt template instances between simulation steps."""

import numpy as np
import warp as wp

from ..geometry.utils import _scan_scratch_size, scan_with_total

_FREE = wp.constant(0)
_ACTIVE = wp.constant(1)
_REMOVED = wp.constant(2)


@wp.struct
class SlotPool:
    """Device view of a template pool. Use separate launches for allocation, initialization and release."""

    start: int
    state: wp.array[int]
    available: wp.array[int]
    count: wp.array[int]
    cursor: wp.array[int]


@wp.func
def acquire(pool: SlotPool) -> int:
    """Reserve a row until release. Return -1 on exhaustion. Concurrent requests have unspecified order."""
    i = wp.atomic_add(pool.cursor, 0, 1)
    if i >= pool.count[0]:
        return -1
    slot = pool.available[i]
    pool.state[slot] = _ACTIVE
    return slot + pool.start


@wp.func
def release(pool: SlotPool, row: int) -> bool:
    """Remove a row at commit. Return false for invalid or already released rows."""
    slot = row - pool.start
    if slot < 0 or slot >= pool.state.shape[0]:
        return False
    return wp.atomic_cas(pool.state, slot, _ACTIVE, _REMOVED) == _ACTIVE


@wp.kernel(enable_backward=False)
def _publish(pool: SlotPool, active: wp.array[bool], free: wp.array[int]):
    i = wp.tid()
    live = pool.state[i] == _ACTIVE
    active[pool.start + i] = live
    free[i] = int(not live)
    if not live:
        pool.state[i] = _FREE


@wp.kernel(enable_backward=False)
def _rebuild(pool: SlotPool, free: wp.array[int], prefix: wp.array[int]):
    i = wp.tid()
    if free[i] != 0:
        pool.available[prefix[i]] = i


class TemplatePool:
    """Manage a contiguous range of initially inactive, homogeneous model rows.

    Pass :attr:`data` to Warp kernels that call :func:`acquire` or :func:`release`.
    Commit once before collision and apply the resulting mask to the solver.
    Initialize acquired state and control entries before use. A released index
    may be reused after commit. Discard all references to it on release.

    Args:
        start: First managed row.
        capacity: Number of reserved instances.
        device: Device of the model.
    """

    def __init__(self, start: int, capacity: int, device):
        if start < 0 or capacity < 1 or start + capacity > np.iinfo(np.int32).max:
            raise ValueError("Expected a nonempty, nonnegative int32 row range")
        pool = SlotPool()
        pool.start = start
        pool.state = wp.zeros(capacity, dtype=int, device=device)
        pool.available = wp.array(np.arange(capacity, dtype=np.int32), device=device)
        pool.count = wp.array([capacity], dtype=int, device=device)
        pool.cursor = wp.zeros(1, dtype=int, device=device)
        self.data = pool
        self._length = wp.clone(pool.count)
        self._free = wp.empty_like(pool.state)
        self._prefix = wp.empty_like(pool.state)
        self._scratch = wp.zeros(_scan_scratch_size(capacity, pool.state.device), dtype=wp.int64, device=device)

    def commit(self, active: wp.array[wp.bool]) -> None:
        """Publish activity for managed rows in a model-wide mask and rebuild the free list in row order."""
        pool = self.data
        n = len(pool.state)
        device = pool.state.device
        if active.device != device or active.dtype != wp.bool or active.ndim != 1 or len(active) < pool.start + n:
            raise ValueError("Expected a boolean mask covering all reserved rows on the pool device")
        wp.launch(_publish, dim=n, inputs=[pool, active, self._free], device=device)
        scan_with_total(self._free, self._prefix, self._length, pool.count, self._scratch)
        wp.launch(_rebuild, dim=n, inputs=[pool, self._free, self._prefix], device=device)
        pool.cursor.zero_()
