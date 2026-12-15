# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the cloth_hanging example's width and height mapping."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

from newton.examples.cloth.example_cloth_hanging import Example
from newton.viewer import ViewerNull

CELL_SIZE = 0.1


class TestExampleClothHanging(unittest.TestCase):
    def test_grid_uses_width_across_the_pinned_edge_and_height_along_the_cloth(self):
        """Verify the grid spans the requested width across the pinned edge and height along the cloth."""
        args = SimpleNamespace(solver="vbd", width=12, height=24)
        with wp.ScopedDevice("cpu"):
            example = Example(ViewerNull(num_frames=0), args)
            positions = example.state_0.particle_q.numpy()
        span_x = positions[:, 0].max() - positions[:, 0].min()
        span_y = positions[:, 1].max() - positions[:, 1].min()
        np.testing.assert_allclose(span_x / span_y, args.width / args.height, rtol=1.0e-5)
        np.testing.assert_allclose(span_x / args.width, span_y / args.height, rtol=1.0e-5)

    def test_defaults_keep_the_cloth_long_enough_to_reach_the_ground(self):
        """Verify the default cloth is long enough to reach the ground."""
        args = Example.create_parser().parse_args([])
        self.assertEqual((args.width, args.height), (32, 64))
        self.assertGreaterEqual(args.height * CELL_SIZE, 4.0)


if __name__ == "__main__":
    unittest.main()
