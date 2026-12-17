# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device allocation of prebuilt template instances between simulation steps.

.. experimental::
"""

import operator

import numpy as np
import warp as wp

from ..geometry.utils import _scan_scratch_size, scan_with_total

__all__ = ["SlotHandle", "SlotPool", "TemplatePool", "acquire", "acquire_many", "is_live", "release"]


@wp.struct
class SlotHandle:
    """Pool-local reference to one allocation. A negative row indicates exhaustion."""

    row: int
    generation: wp.int64


@wp.struct
class SlotPool:
    """Device view of a template pool. Use separate launches for allocation, initialization and release."""

    start: int
    generation: wp.array[wp.int64]
    available: wp.array[int]
    count: wp.array[int]
    cursor: wp.array[int]


@wp.func
def _claim(pool: SlotPool, i: int) -> SlotHandle:
    handle = SlotHandle()
    handle.row = -1
    if i >= 0:
        slot = pool.available[i]
        handle.row = pool.start + slot
        # Odd generations are live. Only one claimant owns this free-list entry.
        handle.generation = pool.generation[slot] + wp.int64(1)
        pool.generation[slot] = handle.generation
    return handle


@wp.func
def _reserve(pool: SlotPool, count: int) -> int:
    start = wp.atomic_add(pool.cursor, 0, 0)
    last = pool.count[0] - count
    while start <= last:
        observed = wp.atomic_cas(pool.cursor, 0, start, start + count)
        if observed == start:
            return start
        start = observed
    return -1


@wp.func
def acquire(pool: SlotPool) -> SlotHandle:
    """Reserve a row. Concurrent requests have unspecified order."""
    return _claim(pool, _reserve(pool, 1))


@wp.func
def acquire_many(pool: SlotPool, count: int, handles: wp.array[SlotHandle], offset: int) -> bool:
    """Acquire a group in one pool or leave both the pool and output unchanged."""
    if offset < 0 or count <= 0 or count > handles.shape[0] - offset:
        return False
    start = _reserve(pool, count)
    if start < 0:
        return False
    for i in range(count):
        handles[offset + i] = _claim(pool, start + i)
    return True


@wp.func
def is_live(pool: SlotPool, handle: SlotHandle) -> bool:
    """Check a retained reference against its original pool before accessing the row."""
    slot = handle.row - pool.start
    if slot < 0 or slot >= pool.generation.shape[0] or handle.generation % wp.int64(2) != wp.int64(1):
        return False
    return pool.generation[slot] == handle.generation


@wp.func
def release(pool: SlotPool, handle: SlotHandle) -> bool:
    """Schedule removal at commit. Reject stale, invalid and duplicate releases."""
    slot = handle.row - pool.start
    g = handle.generation
    if slot < 0 or slot >= pool.generation.shape[0] or g % wp.int64(2) != wp.int64(1):
        return False
    return wp.atomic_cas(pool.generation, slot, g, g + wp.int64(1)) == g


@wp.kernel(enable_backward=False)
def _publish(pool: SlotPool, active: wp.array[bool], free: wp.array[int]):
    i = wp.tid()
    live = pool.generation[i] % wp.int64(2) == wp.int64(1)
    active[pool.start + i] = live
    free[i] = int(not live)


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
    may be reused after commit. Keep the handle for release and use :func:`is_live`
    before accessing a retained handle. Use handles only with their original pool.

    Args:
        start: First managed row.
        capacity: Number of reserved instances.
        device: Device of the model.
    """

    def __init__(self, start: int, capacity: int, device):
        if isinstance(start, (bool, np.bool_)) or isinstance(capacity, (bool, np.bool_)):
            raise TypeError("start and capacity must be integers, not booleans")
        start, capacity = operator.index(start), operator.index(capacity)
        if start < 0 or capacity < 1 or start + capacity > np.iinfo(np.int32).max:
            raise ValueError("Expected a nonempty, nonnegative int32 row range")
        pool = SlotPool()
        pool.start = start
        pool.generation = wp.zeros(capacity, dtype=wp.int64, device=device)
        pool.available = wp.array(np.arange(capacity, dtype=np.int32), device=device)
        pool.count = wp.array([capacity], dtype=int, device=device)
        pool.cursor = wp.zeros(1, dtype=int, device=device)
        self.data = pool
        self._length = wp.clone(pool.count)
        self._free = wp.empty_like(pool.available)
        self._prefix = wp.empty_like(pool.available)
        self._scratch = wp.zeros(_scan_scratch_size(capacity, pool.generation.device), dtype=wp.int64, device=device)

    def commit(self, active: wp.array[wp.bool]) -> None:
        """Publish activity for managed rows in a model-wide mask and rebuild the free list in row order."""
        pool = self.data
        n = len(pool.generation)
        device = pool.generation.device
        if active.device != device or active.dtype != wp.bool or active.ndim != 1 or len(active) < pool.start + n:
            raise ValueError("Expected a boolean mask covering all reserved rows on the pool device")
        wp.launch(_publish, dim=n, inputs=[pool, active, self._free], device=device)
        scan_with_total(self._free, self._prefix, self._length, pool.count, self._scratch)
        wp.launch(_rebuild, dim=n, inputs=[pool, self._free, self._prefix], device=device)
        pool.cursor.zero_()
