# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise shared constraint scheduling, islands and runtime slot allocation."""

import itertools
import unittest

import numpy as np
import warp as wp

from newton._src.solvers.constraint_schedule import (
    WorldRowSchedule,
    color_constraints,
    get_constraint_coloring_kernel,
    island_color_runs,
    launch_color_passes,
    mark_endpoint_conflicts,
    reserve_rows,
    wide_color_blocks,
)
from newton._src.solvers.grid_coloring import GridColoring
from newton._src.solvers.islands import IslandRuns, constraint_islands
from newton.solvers.experimental import slots


@wp.kernel(enable_backward=False)
def _reserve(counters: wp.array[int], starts: wp.array[int]):
    i = wp.tid()
    if i % 5 != 0:
        starts[i] = reserve_rows(counters, i % 3, 1 + 2 * (i % 2))


@wp.kernel(enable_backward=False)
def _claim(pool: slots.SlotPool, rows: wp.array[slots.SlotHandle]):
    i = wp.tid()
    rows[i] = slots.acquire(pool)


@wp.kernel(enable_backward=False)
def _remove(pool: slots.SlotPool, handles: wp.array[slots.SlotHandle], result: wp.array[bool]):
    for i in range(3):
        if handles[i].row == 1:
            result[0] = slots.release(pool, handles[i])
            result[1] = slots.release(pool, handles[i])
            result[2] = slots.is_live(pool, handles[i])


class TestSolverScheduling(unittest.TestCase):
    def test_schedule_bounds(self):
        """Reject invalid color, world and slot ranges before allocating buffers."""
        with self.assertRaises(ValueError):
            island_color_runs([[0]], max_colors=0)
        with self.assertRaises(ValueError):
            GridColoring(1, 2, 0, "cpu")
        with self.assertRaises(ValueError):
            WorldRowSchedule(np.array([np.iinfo(np.int64).max]), 1, "cpu")
        with self.assertRaises(TypeError):
            slots.TemplatePool(False, 1, "cpu")
        with self.assertRaises(TypeError):
            slots.TemplatePool(0, True, "cpu")

    def test_island_color_runs(self):
        """Fuse equal lane assignments only when a single lane owns each island."""
        colors = [(1, 2), (1, 2), (2, 1), (1, 1), (1, 1), (1,), (1,), (1,)]
        self.assertEqual(island_color_runs(colors), [(0, 2, 2), (4, 2, 1), (6, 2, 1), (8, 2, 1), (10, 1, 3)])
        self.assertEqual(island_color_runs([]), [])
        self.assertEqual(island_color_runs([[1, 2]] * 5, max_colors=4), [(0, 2, 4), (8, 2, 1)])

    def test_unordered_reservations(self):
        """Mixed widths and counters must partition the rows even in partially active warps."""
        for device in wp.get_devices():
            counters = wp.zeros(3, dtype=int, device=device)
            starts = wp.empty(79, dtype=int, device=device)
            wp.launch(_reserve, dim=len(starts), inputs=[counters, starts], device=device)
            rows = [[], [], []]
            for i, start in enumerate(starts.numpy()):
                if i % 5 != 0:
                    rows[i % 3].extend(range(start, start + 1 + 2 * (i % 2)))
            for indices, count in zip(rows, counters.numpy(), strict=True):
                self.assertEqual(sorted(indices), list(range(count)))

    def test_world_row_schedule(self):
        """Replay with changing counts, unassigned elements and empty worlds."""
        worlds = np.tile([2, 0, 2, -1], 540)
        worlds[0] = 3
        for device in wp.get_devices():
            plan = WorldRowSchedule(worlds, 4, device)
            counters = wp.zeros(4, dtype=int, device=device)
            cursor = wp.zeros(len(worlds), dtype=int, device=device)
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    plan.reserve(counters, cursor)
            for n in (3, 5):
                expected = np.arange(len(worlds), dtype=np.int32) % n
                total = np.arange(4, dtype=np.int32)
                counters.assign(total)
                cursor.assign(expected)
                for i, world in enumerate(worlds):
                    if world >= 0:
                        count = expected[i]
                        expected[i] = total[world]
                        total[world] += count
                if device.is_cuda:
                    wp.capture_launch(capture.graph)
                else:
                    plan.reserve(counters, cursor)
                np.testing.assert_array_equal(cursor.numpy(), expected)
                np.testing.assert_array_equal(counters.numpy(), total)

    def test_multibody_resources(self):
        """Color disjoint writes independently within a single connected component."""
        resources = [(1, 2, 3), (-1, 4), (3, 4, 5), (-1, 6), (5, 6, 7, 8)]
        self.assertEqual(color_constraints(resources), [[0, 1, 3], [2], [4]])
        self.assertEqual(constraint_islands(resources), dict.fromkeys(range(1, 9), 1))

    def test_endpoint_conflicts(self):
        """Count two endpoints in the same tree once per job."""
        for device in wp.get_devices():
            with self.subTest(device=device):
                jobs, left, right, owner = [
                    wp.array(a, dtype=int, device=device) for a in ([0, 1], [0, -1], [1, 1], [0, 0])
                ]
                enabled = wp.ones(2, dtype=bool, device=device)
                for count in (1, 2):
                    claimed = wp.zeros(1, dtype=int, device=device)
                    conflict = wp.zeros(1, dtype=int, device=device)
                    wp.launch(
                        mark_endpoint_conflicts,
                        dim=count,
                        inputs=[0, jobs, left, right, owner, enabled, enabled],
                        outputs=[claimed, conflict],
                        device=device,
                    )
                    self.assertEqual(conflict.numpy()[0], count - 1)

    def test_endpoint_islands(self):
        """Components must remain deterministic and separate across color boundaries."""
        rng = np.random.default_rng(365)
        sizes = (1, 1536, 1, 1, 1024, 512, 1)
        count = sum(sizes)
        nodes = 2048
        ids = rng.permutation(count).astype(np.int32)
        edges = rng.integers(0, nodes, (count, 2), dtype=np.int32)
        edges[::4, 0] = -1
        edges[1::5, 0] = 0
        batches = []
        expected = []
        start = 0
        for n in sizes:
            if n > 1:
                batches.append((start, n))
            pairs = edges[ids[start : start + n]]
            roots = constraint_islands(pairs)
            groups = {}
            for i, (_, right) in enumerate(pairs, start):
                groups.setdefault(roots[right], []).append(i)
            expected.extend((group[0], job) for group in groups.values() for job in group)
            start += n
        for device in wp.get_devices():
            with self.subTest(device=device):
                schedule = IslandRuns(count, nodes, device)
                inputs = [wp.array(a, dtype=int, device=device) for a in (ids, edges[:, 0], edges[:, 1])]
                schedule.build(*inputs, batches)
                keys = schedule.keys.numpy()[:count]
                order = schedule.order.numpy()[:count]
                np.testing.assert_array_equal(np.column_stack((keys >> 32, order)), expected)

    def test_pool(self):
        """Check pool capacity, delayed recycling and stale handle rejection."""
        with self.assertRaises(ValueError):
            slots.TemplatePool(np.int32(2**31 - 1), np.int32(1), "cpu")
        for device in wp.get_devices():
            with self.subTest(device=device):
                pool = slots.TemplatePool(np.int32(1), np.int32(2), device)
                active = wp.ones(3, dtype=bool, device=device)
                rows = wp.empty(3, dtype=slots.SlotHandle, device=device)
                next_row = wp.empty(1, dtype=slots.SlotHandle, device=device)
                result = wp.empty(3, dtype=bool, device=device)
                pool.commit(active)
                np.testing.assert_array_equal(active.numpy(), [True, False, False])
                wp.launch(_claim, dim=3, inputs=[pool.data, rows], device=device)
                np.testing.assert_array_equal(np.sort(rows.numpy()["row"]), [-1, 1, 2])
                wp.launch(_remove, dim=1, inputs=[pool.data, rows, result], device=device)
                np.testing.assert_array_equal(result.numpy(), [True, False, False])
                wp.launch(_claim, dim=1, inputs=[pool.data, next_row], device=device)
                self.assertEqual(next_row.numpy()["row"][0], -1)
                self.assertEqual(pool.data.cursor.numpy()[0], 2)
                pool.commit(active)
                np.testing.assert_array_equal(active.numpy(), [True, False, True])
                wp.launch(_claim, dim=1, inputs=[pool.data, next_row], device=device)
                self.assertEqual(next_row.numpy()["row"][0], 1)
                # Neither a duplicate release nor a stale handle may remove the new occupant.
                wp.launch(_remove, dim=1, inputs=[pool.data, rows, result], device=device)
                np.testing.assert_array_equal(result.numpy(), False)
                pool.commit(active)
                np.testing.assert_array_equal(active.numpy(), True)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_dynamic_coloring(self):
        """Match the reference coloring as endpoint assignments and row widths change."""
        device = wp.get_device("cuda:0")
        n = 1536
        stride = 2048
        entries = 514
        kernel = get_constraint_coloring_kernel(stride, entries, 256, stride, device.arch)

        def ints(size):
            return wp.zeros(size, dtype=int, device=device)

        count = wp.array([n], dtype=int, device=device)
        order, colors, slots, rows, offsets, sorted_ids = [
            ints(size) for size in (stride, stride, stride, stride, entries, stride)
        ]
        previous = wp.zeros(stride + 1, dtype=wp.vec4i, device=device)
        masks = ints(16 * stride)
        rng = np.random.default_rng(42)
        for shift, width in ((0, 1), (0, 1), (0, 3), (0, 3), (1, 1), (1, 1), (2, 1), (2, 1)):
            ids = np.arange(n, dtype=np.int32)
            a = ids % 512
            b = 512 + (ids + shift * (ids // 512)) % 512
            if shift == 2:
                b[:600] = 1024
            perm = rng.permutation(n)
            widths = np.ones(n, dtype=np.int32)
            widths[::8] = width
            inputs = [wp.array(arr[perm], dtype=int, device=device) for arr in (ids, a, b, widths)]
            wp.launch_tiled(
                kernel,
                dim=[1],
                inputs=[1, count, *inputs, masks, order, colors, slots, rows, offsets, sorted_ids, previous],
                block_dim=256,
                device=device,
            )
            expected = color_constraints(zip(a.tolist(), b.tolist(), strict=True))
            reference = np.empty(n, dtype=int)
            for color, group in enumerate(expected):
                reference[group] = min(color, entries - 2)
            np.testing.assert_array_equal(colors.numpy()[:n], reference[perm])
            np.testing.assert_array_equal(sorted_ids.numpy()[:n], np.argsort(reference, kind="stable"))
            np.testing.assert_array_equal(np.diff(offsets.numpy()), np.bincount(reference, minlength=entries - 1))
            packed = sorted_ids.numpy()[:n]
            starts = np.cumsum(widths[packed]) - widths[packed]
            np.testing.assert_array_equal(slots.numpy()[packed], starts)
            np.testing.assert_array_equal(rows.numpy()[:n], starts)

    def test_color_dispatch(self):
        """A solver can supply any launch payload, including a single ordered tail."""
        calls = []
        passes = ("wide", "regular", "tail")

        def launch(entry, color):
            calls.append((entry, color))

        launch_color_passes(passes, launch)
        self.assertEqual(calls, [("wide", 0), ("regular", 1), ("tail", 2)])
        calls.clear()
        launch_color_passes(("tail",), launch)
        self.assertEqual(calls, [("tail", 0)])
        calls.clear()
        launch_color_passes(passes, launch, compact_limit=1, tail_start=3)
        self.assertEqual(calls, [("wide", 0), ("regular", 1), ("regular", 2), ("tail", 3)])

    def test_wide_color_blocks(self):
        """Give variable-length jobs more blocks while keeping overflow serial."""
        regular = wide_color_blocks(16384, block_size=32, parallel_colors=8)
        skewed = wide_color_blocks(16384, block_size=32, parallel_colors=8, variable_colors=4)
        self.assertEqual(regular, (512,) * 8 + (1,))
        self.assertGreater(skewed[0], regular[0])
        self.assertEqual(skewed[4:], regular[4:])
        dense = wide_color_blocks(16384, block_size=32, parallel_colors=8, variable_colors=8)
        self.assertEqual(dense, (skewed[0],) * 8 + (1,))
        self.assertEqual(wide_color_blocks(1024, block_size=32, parallel_colors=0, variable_colors=4), (1,))
        # One resident wave bounds the busiest colors, never below the regular grid.
        capped = wide_color_blocks(16384, block_size=32, parallel_colors=8, variable_colors=4, resident_blocks=3008)
        self.assertEqual(capped, (3008,) * 4 + (512,) * 4 + (1,))
        floor = wide_color_blocks(16384, block_size=32, parallel_colors=8, variable_colors=4, resident_blocks=100)
        self.assertEqual(floor, regular)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_grid_schedule(self):
        """Pack a high-degree graph with a partial final pass and serial overflow."""
        device = wp.get_device("cuda:0")
        # Exercise a partial second pass through the bounded matching grid.
        capacity = max(4096, 512 * device.sm_count + 1)
        # A high-degree node forces both conditional ranges and overflow.
        cap = 160
        rng = np.random.default_rng(713)
        ids = np.arange(capacity, dtype=np.int32)
        a = rng.integers(0, 512, capacity, dtype=np.int32)
        b = rng.integers(512, 1024, capacity, dtype=np.int32)
        b[::3] = -1
        a[:170] = 42
        widths = rng.integers(1, 7, capacity, dtype=np.int32)
        g = GridColoring(capacity, 1024, cap, device, longest_first=True)
        arrays = [wp.array(arr, dtype=int, device=device) for arr in ([capacity], ids, a, b, widths)]
        outputs = [wp.zeros(n, dtype=int, device=device) for n in [capacity, capacity, capacity, cap + 2, capacity]]
        g.build(*arrays, *outputs)
        original = outputs[-1].numpy().copy()
        cutoff = wp.zeros(1, dtype=int, device=device)
        with wp.ScopedCapture(device=device) as capture:
            g.build(*arrays, *outputs)
            g.schedule_tail(24, cutoff.fill_)
        for n in (capacity, 0, 119, capacity):
            perm = rng.permutation(capacity)
            arrays[0].fill_(n)
            for buf, arr in zip(arrays[1:], (ids, a, b, widths), strict=True):
                buf.assign(arr[perm])
            wp.capture_launch(capture.graph)
            colors, slots, starts, offsets, order = [buf.numpy() for buf in outputs]
            self.assertEqual(offsets[0], 0)
            self.assertEqual(offsets[-1], n)
            extended = wp.is_conditional_graph_supported() and n > offsets[64]
            self.assertEqual(cutoff.numpy()[0], 128 if extended else 24)
            if n == capacity:
                np.testing.assert_array_equal(order, original)
                self.assertGreater(n - offsets[-2], 0)
            indices = perm[:n]
            np.testing.assert_array_equal(order[:n], indices[np.lexsort((indices, -widths[indices], colors[:n]))])
            np.testing.assert_array_equal(starts[:n], np.cumsum(widths[order[:n]]) - widths[order[:n]])
            np.testing.assert_array_equal(slots[order[:n]], starts[:n])
            for start, end in itertools.pairwise(offsets[: cap + 1]):
                group = order[start:end]
                nodes = np.concatenate((a[group], b[group]))
                writable = nodes[nodes >= 0]
                self.assertEqual(len(np.unique(writable)), len(writable))

        # Forty colors of independent stars leave 1,024 jobs after color 24
        # even though there is no work at color 64.
        arrays[0].fill_(64 * 40)
        arrays[2].assign(ids % 64)
        arrays[3].fill_(-1)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(outputs[3].numpy()[:41], np.arange(41) * 64)
        self.assertEqual(cutoff.numpy()[0], 64 if wp.is_conditional_graph_supported() else 24)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_island_colors(self):
        """Every writable endpoint sees the same order after the grid prefix, including overflow."""
        device = wp.get_device("cuda:0")
        pairs = [(0, 1), (1, 2), (0, -1), (2, 1), (4, 3), (-1, 3), (5, 4), (3, 4)] * 32
        n = len(pairs)
        a, b = np.asarray(pairs, dtype=np.int32).T
        cap = 80
        g = GridColoring(n, 6, cap, device, island_start=1)
        cutoff = wp.zeros(1, dtype=int, device=device)
        arrays = [wp.array(v, dtype=int, device=device) for v in ([n], np.arange(n), a, b, np.ones(n))]
        outputs = [wp.zeros(k, dtype=int, device=device) for k in (n, n, n, cap + 2, n)]
        g.build(*arrays, *outputs)
        with wp.ScopedCapture(device=device) as capture:
            g.build(*arrays, *outputs)
            g.schedule_tail(1, cutoff.fill_)
        for size in (n, 0, 6, n):
            arrays[0].fill_(size)
            wp.capture_launch(capture.graph)
            offsets, order = [buf.numpy() for buf in outputs[-2:]]
            self.assertEqual(cutoff.numpy()[0], 1)
            if size == n:
                self.assertLess(offsets[-2], n)
            plan = g.islands
            starts, jobs, ends = plan.starts.numpy(), plan.jobs.numpy(), plan.ends.numpy()
            covered = []
            owners = {}
            for root in starts[1 : starts[0] + 1]:
                i = root
                while True:
                    stop = abs(ends[i])
                    self.assertTrue(i < stop <= size)
                    group = jobs[i:stop]
                    covered.extend(group)
                    nodes = [node for job in group for node in pairs[order[job]] if node >= 0]
                    self.assertEqual(len(set(nodes)), len(nodes))
                    for node in nodes:
                        self.assertEqual(owners.setdefault(node, root), root)
                    if ends[i] < 0:
                        break
                    i = stop
            self.assertEqual(sorted(covered), list(range(offsets[1], size)))
            for node in owners:
                visits = [job for job in covered if node in pairs[order[job]]]
                self.assertEqual(visits, sorted(visits))

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_island_order(self):
        """List islands by ascending job count."""
        device = wp.get_device("cuda:0")
        # Interleaved islands of three, one and two jobs.
        pairs = [(2, 3), (0, 1), (6, 7), (3, 4), (7, 8), (4, 5)]
        n = len(pairs)
        a, b = np.asarray(pairs, dtype=np.int32).T
        g = GridColoring(n, 9, 16, device, island_start=0)
        arrays = [wp.array(v, dtype=int, device=device) for v in ([n], np.arange(n), a, b, np.ones(n))]
        outputs = [wp.zeros(k, dtype=int, device=device) for k in (n, n, n, 18, n)]
        g.build(*arrays, *outputs)
        starts, ends = g.islands.starts.numpy(), g.islands.ends.numpy()
        sizes = []
        for start in starts[1 : starts[0] + 1]:
            stop = start
            while ends[stop] >= 0:
                stop = ends[stop]
            sizes.append(-ends[stop] - start)
        self.assertEqual(sizes, [1, 2, 3])

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_adaptive_island_tail(self):
        """Replay the same graph as a star grows past the island budget and shrinks again."""
        if not wp.is_conditional_graph_supported():
            self.skipTest("Requires CUDA conditional graphs")
        device = wp.get_device("cuda:0")
        g = GridColoring(8, 9, 80, device, group_pairs=True, island_start=2, island_limit=4)
        count = wp.zeros(1, dtype=int, device=device)
        ids = wp.array(np.arange(8), dtype=int, device=device)
        inputs = [wp.empty_like(ids) for _ in range(4)]
        outputs = [wp.zeros(n, dtype=int, device=device) for n in (8, 8, 8, 82, 8)]
        calls = wp.zeros(g.colors + 1, dtype=int, device=device)

        def launch(entry, color):
            calls[color : color + 1].fill_(entry)

        with wp.ScopedCapture(device=device) as capture:
            wp.copy(inputs[0], ids)
            inputs[1].fill_(8)
            wp.copy(inputs[2], ids)
            inputs[3].fill_(1)
            g.build(count, *inputs, *outputs, compact=True)
            calls.zero_()
            launch_color_passes((1,) * 6 + (2,), launch, grid=g, compact_limit=6, island_pass=3)
        for size in (6, 7, 0, 8, 5):
            count.fill_(size)
            wp.capture_launch(capture.graph)
            expected = [1, 1, 3, 0, 0, 0, 0] if size <= 6 else [1] * 6 + [2]
            np.testing.assert_array_equal(calls.numpy(), expected + [0] * (len(calls) - len(expected)))

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_compact_grid_schedule(self):
        """A priority-ordered path needs two colors even when bids serialize."""
        device = wp.get_device("cuda:0")
        n = 96
        ids = np.arange(n, dtype=np.int32)
        g = GridColoring(n, n + 1, n, device, longest_first=True)
        arrays = [wp.array(arr, dtype=int, device=device) for arr in ([n], ids, ids, ids + 1, n - ids)]
        outputs = [wp.zeros(size, dtype=int, device=device) for size in (n, n, n, n + 2, n)]
        cutoff = wp.zeros(1, dtype=int, device=device)
        with wp.ScopedCapture(device=device) as capture:
            # Steel can build the schedule inside a device-side recovery branch.
            if wp.is_conditional_graph_supported() and hasattr(wp.utils, "array_scan_temp_storage_size"):
                wp.capture_if(arrays[0], on_true=lambda: g.build(*arrays, *outputs, compact=True))
            else:
                g.build(*arrays, *outputs, compact=True)
            g.schedule_tail(24, cutoff.fill_, compact=True)
        # An eager build must also be safe before the first replay of a cold capture.
        g.build(*arrays, *outputs, compact=True)
        for left, expected in ((ids, ids % 2), (np.zeros_like(ids), ids), (ids, ids % 2)):
            arrays[2].assign(left)
            wp.capture_launch(capture.graph)
            colors, _, _, offsets, order = [a.numpy() for a in outputs]
            # All cases use 96 matching rounds. Only the star still needs
            # the wide prefix after compaction.
            extended = wp.is_conditional_graph_supported() and offsets[64] < n
            self.assertEqual(cutoff.numpy()[0], n if extended else 24)
            np.testing.assert_array_equal(colors, expected)
            np.testing.assert_array_equal(order, np.argsort(expected, kind="stable"))
            np.testing.assert_array_equal(np.diff(offsets), np.bincount(expected, minlength=n + 1))

        # Stop partway down the path. Unmatched neighbors must share the
        # overflow segment, never a regular color with disjoint endpoints.
        g.build(*arrays, *outputs, compact=True, max_rounds=40)
        colors, _, _, offsets, order = [a.numpy() for a in outputs]
        np.testing.assert_array_equal(colors[:40], ids[:40] % 2)
        np.testing.assert_array_equal(colors[40:], n)
        np.testing.assert_array_equal(offsets[-2:], [40, n])
        np.testing.assert_array_equal(order[40:], ids[40:])

        # Both endpoints can contribute different forbidden colors. Check a
        # graph with a read-only endpoint and more than one simultaneous winner.
        rng = np.random.default_rng(7)
        left = rng.integers(-1, 6, n, dtype=np.int32)
        right = rng.integers(6, 12, n, dtype=np.int32)
        arrays[2].assign(left)
        arrays[3].assign(right)
        wp.capture_launch(capture.graph)
        offsets, order = [a.numpy() for a in outputs[-2:]]
        np.testing.assert_array_equal(np.sort(order), ids)
        for start, end in itertools.pairwise(offsets):
            group = order[start:end]
            nodes = np.concatenate((left[group], right[group]))
            writable = nodes[nodes >= 0]
            self.assertEqual(len(np.unique(writable)), len(writable))

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_grouped_schedule(self):
        """Check variable widths, reversed pairs, read-only endpoints, replay and serial overflow."""
        device = wp.get_device("cuda:0")
        cap = 2
        pairs = [(0, 1), (-1, 0), (1, 0), (2, 0), (1, 2), (-1, 0), (0, 1), (0, 1)]
        pairs *= 4
        ids = np.arange(len(pairs), dtype=np.int32)
        left, right = np.array(pairs, dtype=np.int32).T
        widths = np.array([1, 3, 1, 1, 3, 1, 3, 1] * 4, dtype=np.int32)
        g = GridColoring(len(ids), 3, cap, device, group_pairs=True)
        n = wp.zeros(1, dtype=int, device=device)
        inputs = [wp.zeros(len(ids), dtype=int, device=device) for _ in range(4)]
        outputs = [wp.zeros(k, dtype=int, device=device) for k in (len(ids), len(ids), len(ids), cap + 2, len(ids))]
        degree = wp.empty(3, dtype=int, device=device)
        g.build(n, *inputs, *outputs)
        with wp.ScopedCapture(device=device) as capture:
            g.build(n, *inputs, *outputs)
            g.count_tail_degrees(1, outputs[3], inputs[1], inputs[2], degree)
        # Sparse high IDs still need a full sort even when the count is small.
        for perm in (ids, ids[:0], ids[:8], ids[-8:], ids[::2], ids[::-1]):
            n.fill_(len(perm))
            for buf, arr in zip(inputs, (ids, left, right, widths), strict=True):
                buf.assign(np.resize(arr[perm], len(ids)))
            wp.capture_launch(capture.graph)
            _, slots, starts, offsets, order = [a.numpy() for a in outputs]
            members = g.members.numpy()
            unique = sorted({pairs[i] for i in perm})
            self.assertEqual(offsets[-1], len(unique))
            if len(perm) == len(ids):
                self.assertGreater(offsets[-1], offsets[-2])
            row = 0
            expected = np.zeros(3, dtype=np.int32)
            seen = set()
            for k in range(len(unique)):
                self.assertEqual(starts[k], row)
                pair = pairs[members[order[k]]]
                self.assertNotIn(pair, seen)
                seen.add(pair)
                if k >= offsets[1]:
                    for body in pair:
                        if body >= 0:
                            expected[body] += 1
                for item in sorted(i for i in perm if pairs[i] == pair):
                    self.assertEqual(slots[item], row)
                    row += widths[item]
            self.assertEqual(seen, set(unique))
            np.testing.assert_array_equal(degree.numpy(), expected)
