# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for :meth:`~newton.solvers.SolverMuJoCo.decode_overflow`."""

import unittest

import numpy as np

from newton._src.solvers.mujoco.solver_mujoco import _OVERFLOW_FLAGS
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import requires

BITS = SolverMuJoCo.OverflowBits
CONTACT_PIPELINE = int(BITS.CONTACT_PIPELINE)
SOLVER_NCONMAX = int(BITS.SOLVER_NCONMAX)


class TestDecodeOverflow(unittest.TestCase):
    def test_zero_mask_has_no_flags(self):
        self.assertEqual(SolverMuJoCo.decode_overflow(0), ())

    def test_newton_flag_decodes_with_description(self):
        (flag,) = SolverMuJoCo.decode_overflow(CONTACT_PIPELINE)
        self.assertEqual(flag.name, "CONTACT_PIPELINE")
        self.assertEqual(flag.value, CONTACT_PIPELINE)
        self.assertIn("rigid_contact_max", flag.description)

        (flag,) = SolverMuJoCo.decode_overflow(SOLVER_NCONMAX)
        self.assertEqual(flag.name, "SOLVER_NCONMAX")
        self.assertIn("nconmax", flag.description)

    def test_mujoco_warp_bits_decode_by_name(self):
        self.assertEqual(SolverMuJoCo.decode_overflow(1 << 0)[0].name, "NEFC")
        self.assertEqual(SolverMuJoCo.decode_overflow(1 << 11)[0].name, "TACTILE")

    def test_combined_mask_returns_flags_in_bit_order(self):
        flags = SolverMuJoCo.decode_overflow(SOLVER_NCONMAX | (1 << 3) | CONTACT_PIPELINE | (1 << 0))
        self.assertEqual([flag.name for flag in flags], ["NEFC", "NARROWPHASE", "CONTACT_PIPELINE", "SOLVER_NCONMAX"])
        self.assertEqual([flag.value for flag in flags], sorted(flag.value for flag in flags))

    def test_descriptions_are_distinct_and_non_empty(self):
        mask = sum(value for value, _name, _description in _OVERFLOW_FLAGS)
        flags = SolverMuJoCo.decode_overflow(mask)
        self.assertEqual(len(flags), len(_OVERFLOW_FLAGS))
        descriptions = [flag.description for flag in flags]
        self.assertTrue(all(descriptions))
        self.assertEqual(len(set(descriptions)), len(descriptions))

    def test_unknown_bits_are_preserved(self):
        unknown = 1 << 20
        flags = SolverMuJoCo.decode_overflow(CONTACT_PIPELINE | unknown)
        self.assertEqual([flag.name for flag in flags], ["CONTACT_PIPELINE", "UNKNOWN"])
        self.assertEqual(flags[-1].value, unknown)

    def test_unknown_low_bits_keep_bit_order(self):
        unknown = 1 << 13
        flags = SolverMuJoCo.decode_overflow(unknown | CONTACT_PIPELINE)
        self.assertEqual([flag.name for flag in flags], ["UNKNOWN", "CONTACT_PIPELINE"])
        self.assertEqual(flags[0].value, unknown)

    def test_numpy_and_intflag_masks_decode(self):
        for mask in (np.int32(CONTACT_PIPELINE), np.uint32(CONTACT_PIPELINE), BITS.CONTACT_PIPELINE):
            with self.subTest(mask=type(mask).__name__):
                self.assertEqual(SolverMuJoCo.decode_overflow(mask)[0].name, "CONTACT_PIPELINE")

    def test_negative_mask_raises(self):
        with self.assertRaises(ValueError):
            SolverMuJoCo.decode_overflow(-1)

    @requires("mujoco_warp")
    def test_flag_table_matches_mujoco_warp(self):
        """A flag added to mujoco_warp.OverflowType must be added to the Newton table."""
        import mujoco_warp

        upstream = {
            name: int(value)
            for name, value in mujoco_warp.OverflowType.__members__.items()
            if name not in ("NONE", "ALL")
        }
        flags = {flag.name: flag.value for flag in SolverMuJoCo.decode_overflow(sum(upstream.values()))}
        self.assertEqual(flags, upstream)


if __name__ == "__main__":
    unittest.main(verbosity=2)
