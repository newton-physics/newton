# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
import warnings

import newton
from newton._src.utils.topology import topological_sort, topological_sort_undirected


class TestTopology(unittest.TestCase):
    def test_topological_sort_valid_forest_and_empty(self):
        """Sort single trees and multi-root forests in DFS and BFS modes and handle empty inputs."""
        self.assertEqual(topological_sort_undirected([]), ([], []))
        for use_dfs in (True, False):
            with self.assertRaisesRegex(ValueError, "No root"):
                topological_sort([], use_dfs=use_dfs)

            tree = [(-1, 0), (0, 1), (0, 2), (2, 3)]
            expected = [0, 1, 2, 3]
            self.assertEqual(topological_sort(tree, use_dfs=use_dfs), expected)
            self.assertEqual(
                topological_sort(tree, custom_indices=[10, 11, 12, 13], use_dfs=use_dfs),
                [10, 11, 12, 13],
            )

            forest = [("r0", 0), (0, 1), ("r1", 2), (2, 3)]
            self.assertEqual(len(topological_sort(forest, use_dfs=use_dfs)), len(forest))
            with self.assertRaisesRegex(ValueError, "Multiple roots"):
                topological_sort(forest, use_dfs=use_dfs, ensure_single_root=True)

    def test_topological_sort_rejects_disconnected_cycles(self):
        """Reject joint graphs containing a cycle disconnected from any root."""
        cases = [
            ("two_cycle", [(-1, 0), (1, 2), (2, 1)]),
            ("three_cycle", [(-1, 0), (1, 2), (2, 3), (3, 1)]),
            (
                "tree_and_cycle_with_subtree",
                [(-1, 0), (0, 4), (1, 2), (2, 3), (3, 1), (2, 5)],
            ),
            ("string_nodes", [("world", "base"), ("a", "b"), ("b", "a")]),
        ]
        for name, joints in cases:
            for use_dfs in (True, False):
                for ensure_single_root in (False, True):
                    with self.subTest(name=name, use_dfs=use_dfs, ensure_single_root=ensure_single_root):
                        custom = list(range(100, 100 + len(joints)))
                        with self.assertRaisesRegex(ValueError, "cycle"):
                            topological_sort(
                                joints,
                                custom_indices=custom,
                                use_dfs=use_dfs,
                                ensure_single_root=ensure_single_root,
                            )

    def test_topological_sort_undirected_rejects_disconnected_cycles(self):
        """Reject undirected joint graphs containing a disconnected cycle."""
        cases = [
            ("two_cycle", [(-1, 0), (1, 2), (2, 1)]),
            ("three_cycle", [(-1, 0), (1, 2), (2, 3), (3, 1)]),
            (
                "tree_and_cycle_with_subtree",
                [(-1, 0), (0, 4), (1, 2), (2, 3), (3, 1), (2, 5)],
            ),
            ("pure_cycle", [(0, 1), (1, 0)]),
            ("reachable_cycle", [(-1, 0), (0, 1), (1, 0)]),
        ]
        for name, joints in cases:
            for use_dfs in (True, False):
                for ensure_single_root in (False, True):
                    with self.subTest(name=name, use_dfs=use_dfs, ensure_single_root=ensure_single_root):
                        custom = list(range(100, 100 + len(joints)))
                        pattern = (
                            "Multiple roots"
                            if ensure_single_root
                            and name in ("two_cycle", "three_cycle", "tree_and_cycle_with_subtree")
                            else "cycle"
                        )
                        with self.assertRaisesRegex(ValueError, pattern):
                            topological_sort_undirected(
                                joints,
                                custom_indices=custom,
                                use_dfs=use_dfs,
                                ensure_single_root=ensure_single_root,
                            )

    def test_validate_joint_ordering_handles_disconnected_cycle(self):
        """Warn instead of raising IndexError when validating an articulation with a disconnected cycle."""
        builder = newton.ModelBuilder()
        b0 = builder.add_link(mass=1.0)
        b1 = builder.add_link(mass=1.0)
        b2 = builder.add_link(mass=1.0)
        j0 = builder.add_joint_revolute(-1, b0)
        j1 = builder.add_joint_revolute(b1, b2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", newton.NewtonWarning)
            j2 = builder.add_joint_revolute(b2, b1)
        builder.add_articulation([j0, j1, j2])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ordered = builder.validate_joint_ordering()

        self.assertFalse(ordered)
        self.assertTrue(
            any("cycle" in str(w.message).lower() for w in caught),
            f"Expected a cycle warning, got: {[str(w.message) for w in caught]}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
