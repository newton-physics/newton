# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test the capacity check of the Kamino warmstart cache updates."""

import unittest

import warp as wp

import newton
from newton._src.solvers.kamino._src.solvers.warmstart import _check_cache_capacity
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.unittest_utils import NewtonTestCase


class TestWarmstartCacheCapacity(NewtonTestCase):
    """The cache updates copy with one launch that does not check sizes: the check is made on the host."""

    def setUp(self):
        """Initialize the shared Kamino test device."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.device = wp.get_device(test_context.device)

    def test_source_longer_than_cache_is_rejected(self):
        """A source array longer than its cache array raises instead of writing past the cache."""
        cache = [wp.zeros(4, dtype=wp.int32, device=self.device), wp.zeros(4, dtype=wp.float32, device=self.device)]
        longer = [wp.zeros(4, dtype=wp.int32, device=self.device), wp.zeros(5, dtype=wp.float32, device=self.device)]
        with self.assertRaisesRegex(ValueError, "5 elements"):
            _check_cache_capacity("contacts", longer, cache)

    def test_source_that_fits_is_accepted(self):
        """Sources of the cache's size, or shorter, pass the check."""
        cache = [wp.zeros(4, dtype=wp.int32, device=self.device), wp.zeros(4, dtype=wp.float32, device=self.device)]
        same = [wp.zeros(4, dtype=wp.int32, device=self.device), wp.zeros(4, dtype=wp.float32, device=self.device)]
        shorter = [wp.zeros(1, dtype=wp.int32, device=self.device), wp.zeros(3, dtype=wp.float32, device=self.device)]
        _check_cache_capacity("contacts", same, cache)
        _check_cache_capacity("limits", shorter, cache)


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main(verbosity=2)
