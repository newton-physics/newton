# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Implicit BVH box queries against brute force, including refit and graph replay."""

import unittest

import numpy as np
import warp as wp

from newton._src.geometry.implicit_bvh import (
    ImplicitBvh,
    ImplicitBvhData,
    implicit_bvh_query_aabb,
    implicit_bvh_query_aabb_next,
    implicit_bvh_query_aabb_next_in_subtree,
)

_MAX_HITS = 64


@wp.kernel
def _aabb_hits(
    tree: ImplicitBvhData,
    qlo: wp.array[wp.vec3],
    qhi: wp.array[wp.vec3],
    hits: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
):
    i = wp.tid()
    n = int(0)
    q = implicit_bvh_query_aabb(tree, qlo[i], qhi[i])
    while q.item >= 0:
        if n < _MAX_HITS:
            hits[i, n] = q.item
        n += 1
        q = implicit_bvh_query_aabb_next(tree, q)
    counts[i] = n


@wp.kernel
def _aabb_subtree_hits(
    tree: ImplicitBvhData,
    qlo: wp.array[wp.vec3],
    qhi: wp.array[wp.vec3],
    first_root: int,
    seen: wp.array2d[wp.int32],
):
    i, j = wp.tid()
    q = implicit_bvh_query_aabb(tree, qlo[i], qhi[i])
    root = first_root + j
    q.node = wp.where(tree.item_count > 0, root, 0)
    q = implicit_bvh_query_aabb_next_in_subtree(tree, q, root)
    while q.item >= 0:
        wp.atomic_add(seen, i, q.item, 1)
        q = implicit_bvh_query_aabb_next_in_subtree(tree, q, root)


def _random_boxes(rng, n):
    c = rng.uniform(-3.0, 3.0, (n, 3)).astype(np.float32)
    h = rng.uniform(0.05, 0.6, (n, 3)).astype(np.float32)
    return c - h, c + h


class TestImplicitBvh(unittest.TestCase):
    def setUp(self):
        if not wp.is_cuda_available():
            self.skipTest("CUDA graph capture requires a CUDA device")
        self.device = wp.get_device("cuda:0")

    def _check_all(self, tree, lo_np, hi_np, n, rng):
        device = self.device
        nq = 200
        qlo_np, qhi_np = _random_boxes(rng, nq)
        qlo = wp.array(qlo_np, dtype=wp.vec3, device=device)
        qhi = wp.array(qhi_np, dtype=wp.vec3, device=device)
        hits = wp.full((nq, _MAX_HITS), -1, dtype=wp.int32, device=device)
        counts = wp.zeros(nq, dtype=wp.int32, device=device)
        wp.launch(_aabb_hits, dim=nq, inputs=[tree.data, qlo, qhi, hits, counts], device=device)
        overlap = (qlo_np[:, None] <= hi_np[None, :n]).all(-1) & (lo_np[None, :n] <= qhi_np[:, None]).all(-1)
        np.testing.assert_array_equal(counts.numpy(), overlap.sum(1))
        hits_np = hits.numpy()
        for i in range(nq):
            got = sorted(h for h in hits_np[i] if h >= 0)
            self.assertEqual(got, sorted(np.flatnonzero(overlap[i]).tolist()))

    def test_queries_build_refit_and_graph_replay(self):
        device = self.device
        rng = np.random.default_rng(3)
        n = 300
        lo_np, hi_np = _random_boxes(rng, n)
        lo = wp.array(lo_np, dtype=wp.vec3, device=device)
        hi = wp.array(hi_np, dtype=wp.vec3, device=device)
        tree = ImplicitBvh(n + 37, device=device)
        tree.build(lo, hi)
        self._check_all(tree, lo_np, hi_np, n, rng)

        # A smaller item count reuses the same buffers.
        tree.build(lo, hi, count=n // 2)
        self._check_all(tree, lo_np, hi_np, n // 2, rng)

        # Captured build and refit replay against the current box contents.
        with wp.ScopedCapture(device=device) as build_capture:
            tree.build(lo, hi)
        with wp.ScopedCapture(device=device) as refit_capture:
            tree.refit(lo, hi)
        wp.capture_launch(build_capture.graph)
        self._check_all(tree, lo_np, hi_np, n, rng)
        lo2_np = lo_np + rng.uniform(-0.3, 0.3, (n, 3)).astype(np.float32)
        hi2_np = lo2_np + (hi_np - lo_np)
        lo.assign(lo2_np)
        hi.assign(hi2_np)
        wp.capture_launch(refit_capture.graph)
        self._check_all(tree, lo2_np, hi2_np, n, rng)
        wp.capture_launch(build_capture.graph)
        self._check_all(tree, lo2_np, hi2_np, n, rng)

        # Unsorted build keeps the input order and remains exact.
        tree.build(lo, hi, sort=False)
        # Left-to-right leaf positions map to heap slots across two depths.
        deep = 2 * tree.leaf_base - tree.deep_start
        positions = np.arange(tree.leaf_base)
        slots = (
            np.where(positions < deep, tree.deep_start + positions, tree.leaf_base + positions - deep) - tree.leaf_base
        )
        np.testing.assert_array_equal(tree.leaf_item.numpy()[slots[:n]], np.arange(n))
        self._check_all(tree, lo2_np, hi2_np, n, rng)

    def test_subtree_walks_partition_aabb_hits(self):
        """Walks restricted to the subtrees of one tree level report every hit exactly once."""
        device = self.device
        rng = np.random.default_rng(19)
        for n in (1, 3, 300, 2000):
            lo_np, hi_np = _random_boxes(rng, n)
            tree = ImplicitBvh(n, device=device)
            tree.build(wp.array(lo_np, dtype=wp.vec3, device=device), wp.array(hi_np, dtype=wp.vec3, device=device))
            nq = 64
            qlo_np, qhi_np = _random_boxes(rng, nq)
            overlap = (qlo_np[:, None] <= hi_np[None, :n]).all(-1) & (lo_np[None, :n] <= qhi_np[:, None]).all(-1)
            # Every complete level from the root down, the deepest one holding leaves for small trees.
            depth = 0
            while (1 << depth) <= max(tree.deep_start // 2, 1):
                with self.subTest(n=n, depth=depth):
                    seen = wp.zeros((nq, n), dtype=wp.int32, device=device)
                    level = 1 << depth
                    wp.launch(
                        _aabb_subtree_hits,
                        dim=(nq, level),
                        inputs=[
                            tree.data,
                            wp.array(qlo_np, dtype=wp.vec3, device=device),
                            wp.array(qhi_np, dtype=wp.vec3, device=device),
                            level,
                            seen,
                        ],
                        device=device,
                    )
                    np.testing.assert_array_equal(seen.numpy(), overlap.astype(np.int32))
                depth += 1

    def test_slack_and_clustered(self):
        """Spare leaf slots and clustered boxes stay exact."""
        device = self.device
        rng = np.random.default_rng(11)
        n = 2000
        centers = rng.normal(0.0, 0.4, (n, 3)) + rng.choice([-2.5, 0.0, 2.5], size=(n, 3))
        half = rng.uniform(0.01, 0.2, (n, 3))
        lo_np = (centers - half).astype(np.float32)
        hi_np = (centers + half).astype(np.float32)
        lo = wp.array(lo_np, dtype=wp.vec3, device=device)
        hi = wp.array(hi_np, dtype=wp.vec3, device=device)
        for kwargs in ({}, {"slack": 2.0}, {"power_of_two": True}):
            with self.subTest(**kwargs):
                tree = ImplicitBvh(n, device=device, **kwargs)
                tree.build(lo, hi)
                self.assertEqual(int((tree.leaf_item.numpy() >= 0).sum()), n)
                self._check_all(tree, lo_np, hi_np, n, rng)
                for _ in range(3):
                    tree.refit(lo, hi)
                self._check_all(tree, lo_np, hi_np, n, rng)

    def test_tiny_and_empty_trees(self):
        device = self.device
        rng = np.random.default_rng(5)
        for n in (0, 1, 2, 3):
            lo_np, hi_np = _random_boxes(rng, max(n, 1))
            lo = wp.array(lo_np, dtype=wp.vec3, device=device)
            hi = wp.array(hi_np, dtype=wp.vec3, device=device)
            tree = ImplicitBvh(max(n, 1), device=device)
            tree.build(lo, hi, count=n)
            self._check_all(tree, lo_np, hi_np, n, rng)


if __name__ == "__main__":
    unittest.main()
