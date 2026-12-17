# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the LLTBlockedRCMSolver from linalg/linear.py"""

import logging
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.linalg.core import DenseLinearOperatorData, DenseSquareMultiLinearInfo
from newton._src.solvers.kamino._src.linalg.factorize import rcm_batch
from newton._src.solvers.kamino._src.linalg.factorize.llt_blocked_rcm_solver import LLTBlockedRCMSolver
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.extract import get_matrix_block, get_vector_block
from newton.tests.kamino.utils.make import make_dense_matrix_storage
from newton.tests.kamino.utils.print import debug_print_error_stats
from newton.tests.kamino.utils.rand import RandomProblemLLT
from newton.tests.unittest_utils import NewtonTestCase

logger = logging.getLogger(__name__)

###
# Tests
###


class TestLinAlgLLTBlockedRCMSolver(NewtonTestCase):
    def setUp(self):
        # Configs
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.seed = 42
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose  # Set to True for verbose output

        setup_test_output(self, verbose=self.verbose)

    def test_00_make_default_solver(self):
        """
        Test the default constructor of the LLTBlockedRCMSolver class.
        """
        llt = LLTBlockedRCMSolver(device=self.default_device)
        self.assertIsNone(llt._operator)
        self.assertEqual(llt.dtype, wp.float32)
        self.assertEqual(llt.device, self.default_device)
        self.assertTrue(llt._reuse_permutation)

    def test_world_rows_match_numpy(self):
        """Solve padded heterogeneous rows with in-place and captured solves."""
        capacities, active = [16, 24, 40], [7, 17, 33]
        rng = np.random.default_rng(self.seed)
        matrices, vectors = [], []
        for n in active:
            matrix = rng.uniform(-0.2, 0.2, (n, n)).astype(np.float32)
            matrix = matrix + matrix.T
            matrix[np.diag_indices(n)] = np.sum(np.abs(matrix), axis=1) + 1.0
            matrices.append(matrix)
            vectors.append(rng.standard_normal(n).astype(np.float32))
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                info = DenseSquareMultiLinearInfo()
                info.finalize(dimensions=capacities, dtype=wp.float32, device=self.default_device)
                info.dim.assign(np.asarray(active, dtype=np.int32))
                storage = make_dense_matrix_storage(info, matrices)
                rhs = np.zeros(info.total_vec_size, dtype=np.float32)
                expected = np.zeros_like(rhs)
                for start, matrix, vector in zip(info.vio.numpy(), matrices, vectors, strict=True):
                    rhs[start : start + len(vector)] = vector
                    expected[start : start + len(vector)] = np.linalg.solve(matrix, vector)
                data = wp.array(storage, dtype=wp.float32, device=self.default_device)
                solver = LLTBlockedRCMSolver(
                    operator=DenseLinearOperatorData(info=info, mat=data),
                    block_size=8,
                    parallel_factorization=parallel,
                    device=self.default_device,
                )
                b = wp.array(rhs, dtype=wp.float32, device=self.default_device)
                x = wp.zeros_like(b)
                solver.compute(data)
                solver.solve(b, x)
                # On the CPU, the NumPy view aliases the array.
                result = x.numpy().copy()
                np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)
                x.assign(rhs)
                solver.solve_inplace(x)
                np.testing.assert_allclose(x.numpy(), expected, rtol=1.0e-4, atol=1.0e-5)
                with wp.ScopedCapture(device=self.default_device) as capture:
                    solver.compute(data)
                    solver.solve(b, x)
                for _ in range(2):
                    wp.capture_launch(capture.graph)
                np.testing.assert_array_equal(x.numpy(), result)

    @staticmethod
    def _run_rcm(matrix: np.ndarray, device, use_cuda_graph: bool = False) -> np.ndarray:
        n = matrix.shape[0]
        matrix_wp = wp.array(matrix.reshape(1, -1), dtype=wp.float32, device=device)
        dims = wp.array([n], dtype=wp.int32, device=device)
        offsets = wp.array([0], dtype=wp.int32, device=device)
        permutation = wp.zeros(n, dtype=wp.int32, device=device)
        scratch = rcm_batch.allocate_rcm_batch_scratch(n, 1, device)
        reorder = rcm_batch.create_rcm_batch_launch(
            A_flat=matrix_wp,
            perm_flat=permutation,
            dims=dims,
            vio=offsets,
            scratch=scratch,
            num_blocks=1,
            max_dim=n,
            use_cuda_graph=use_cuda_graph,
            device=device,
        )
        reorder()
        return permutation.numpy()

    @staticmethod
    def _path_bandwidth(permutation: np.ndarray, paths: tuple[np.ndarray, ...]) -> int:
        positions = np.empty(permutation.size, dtype=np.int64)
        positions[permutation] = np.arange(permutation.size)
        return max(int(np.max(np.abs(positions[path[:-1]] - positions[path[1:]]))) for path in paths)

    def test_complete_rcm_across_legacy_boundary(self):
        """Traverse long paths completely across the former 1024-row boundary."""
        if not self.default_device.is_cuda:
            self.skipTest("The legacy boundary applied only to the CUDA fast path")

        for n in (1024, 1025):
            with self.subTest(n=n):
                rng = np.random.default_rng(self.seed + n)
                path = rng.permutation(n)
                matrix = np.eye(n, dtype=np.float32) * 2.0
                matrix[path[:-1], path[1:]] = -0.25
                matrix[path[1:], path[:-1]] = -0.25

                permutation = self._run_rcm(matrix, self.default_device, use_cuda_graph=True)

                np.testing.assert_array_equal(np.sort(permutation), np.arange(n))
                self.assertEqual(self._path_bandwidth(permutation, (path,)), 1)

    def test_complete_rcm_on_disconnected_components(self):
        """Traverse every disconnected path component on each backend."""
        devices = [wp.get_device("cpu")]
        if self.default_device.is_cuda:
            devices.append(self.default_device)

        n = 96
        rng = np.random.default_rng(self.seed)
        labels = rng.permutation(n)
        paths = (labels[: n // 2], labels[n // 2 :])
        matrix = np.eye(n, dtype=np.float32) * 2.0
        for path in paths:
            matrix[path[:-1], path[1:]] = -0.25
            matrix[path[1:], path[:-1]] = -0.25

        for device in devices:
            with self.subTest(device=device):
                permutation = self._run_rcm(matrix, device, use_cuda_graph=True)

                np.testing.assert_array_equal(np.sort(permutation), np.arange(n))
                self.assertEqual(self._path_bandwidth(permutation, paths), 1)

    def test_cached_permutation_with_changed_sparsity(self):
        """Verify cached RCM remains correct when numeric sparsity changes."""
        n = 96
        rng = np.random.default_rng(self.seed)

        def make_banded_spd(width):
            matrix = np.zeros((n, n), dtype=np.float32)
            for offset in range(1, width + 1):
                values = rng.uniform(-0.2, 0.2, n - offset).astype(np.float32)
                rows = np.arange(n - offset)
                matrix[rows, rows + offset] = values
                matrix[rows + offset, rows] = values
            matrix[np.diag_indices(n)] = np.sum(np.abs(matrix), axis=1) + 1.0
            return matrix

        matrix_1 = make_banded_spd(2)
        matrix_2 = make_banded_spd(9)
        rhs_np = rng.standard_normal(n).astype(np.float32)

        info = DenseSquareMultiLinearInfo()
        info.finalize(dimensions=[n], dtype=wp.float32, device=self.default_device)
        matrix_wp = wp.array(matrix_1.reshape(1, -1), dtype=wp.float32, device=self.default_device)
        rhs_wp = wp.array(rhs_np, dtype=wp.float32, device=self.default_device)
        result_wp = wp.zeros(n, dtype=wp.float32, device=self.default_device)
        operator = DenseLinearOperatorData(info=info, mat=matrix_wp)
        solver = LLTBlockedRCMSolver(
            operator=operator,
            block_size=32,
            factorize_block_dim=256,
            reuse_permutation=True,
            parallel_factorization=True,
            device=self.default_device,
        )

        solver.compute(matrix_wp)
        permutation_1 = solver.P.numpy().copy()
        reorder_calls = 0
        reorder = solver._reorder_callback

        def count_reorders():
            nonlocal reorder_calls
            reorder_calls += 1
            reorder()

        solver._reorder_callback = count_reorders
        matrix_wp.assign(matrix_2.reshape(1, -1))
        solver.compute(matrix_wp)
        solver.solve(rhs_wp, result_wp)

        self.assertEqual(reorder_calls, 0)
        np.testing.assert_array_equal(solver.P.numpy(), permutation_1)
        expected = np.linalg.solve(matrix_2, rhs_np)
        np.testing.assert_allclose(result_wp.numpy(), expected, rtol=1.0e-3, atol=1.0e-4)

    def test_refinalize_rebinds_reorder_callback(self):
        """Rebind RCM launches after re-finalizing with the same matrix array."""
        n = 8
        matrix = np.eye(n, dtype=np.float32) * 2.0
        indices = np.arange(n - 1)
        matrix[indices, indices + 1] = -0.25
        matrix[indices + 1, indices] = -0.25
        rhs = np.arange(1, n + 1, dtype=np.float32)

        info = DenseSquareMultiLinearInfo()
        info.finalize(dimensions=[n], dtype=wp.float32, device=self.default_device)
        matrix_wp = wp.array(matrix.reshape(1, -1), dtype=wp.float32, device=self.default_device)
        rhs_wp = wp.array(rhs, dtype=wp.float32, device=self.default_device)
        result_wp = wp.zeros(n, dtype=wp.float32, device=self.default_device)
        operator = DenseLinearOperatorData(info=info, mat=matrix_wp)
        solver = LLTBlockedRCMSolver(operator=operator, block_size=4, device=self.default_device)

        solver.compute(matrix_wp)
        old_permutation = solver.P
        old_callback = solver._reorder_callback
        solver.finalize(operator)

        self.assertNotEqual(solver.P.ptr, old_permutation.ptr)
        self.assertIsNone(solver._reorder_callback)
        self.assertIsNone(solver._reorder_attached_to)
        solver.compute(matrix_wp)
        solver.solve(rhs_wp, result_wp)

        self.assertIsNot(solver._reorder_callback, old_callback)
        expected = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(result_wp.numpy(), expected, rtol=1.0e-4, atol=1.0e-5)

    def test_unlaunched_capture_recomputes_permutation(self):
        """Recompute RCM after a captured initialization is never launched."""
        n = 8
        matrix = np.eye(n, dtype=np.float32) * 2.0
        indices = np.arange(n - 1)
        matrix[indices, indices + 1] = -0.25
        matrix[indices + 1, indices] = -0.25
        rhs = np.arange(1, n + 1, dtype=np.float32)

        info = DenseSquareMultiLinearInfo()
        info.finalize(dimensions=[n], dtype=wp.float32, device=self.default_device)
        matrix_wp = wp.array(matrix.reshape(1, -1), dtype=wp.float32, device=self.default_device)
        rhs_wp = wp.array(rhs, dtype=wp.float32, device=self.default_device)
        result_wp = wp.zeros(n, dtype=wp.float32, device=self.default_device)
        operator = DenseLinearOperatorData(info=info, mat=matrix_wp)
        solver = LLTBlockedRCMSolver(operator=operator, block_size=4, device=self.default_device)

        # Warm kernel modules, then invalidate the cached permutation before capture.
        solver.compute(matrix_wp)
        solver.reset()
        with wp.ScopedCapture(self.default_device):
            solver.compute(matrix_wp)

        self.assertTrue(solver._permutation_initialized)
        self.assertTrue(solver._permutation_initialized_during_capture)
        np.testing.assert_array_equal(solver._rcm_scratch["permutation_valid"].numpy(), [0])

        reorder_calls = 0
        reorder = solver._reorder_callback

        def count_reorders():
            nonlocal reorder_calls
            reorder_calls += 1
            reorder()

        solver._reorder_callback = count_reorders
        with wp.ScopedCapture(self.default_device):
            solver.compute(matrix_wp)
        self.assertEqual(reorder_calls, 1)

        solver.compute(matrix_wp)
        solver.solve(rhs_wp, result_wp)

        self.assertEqual(reorder_calls, 2)
        self.assertFalse(solver._permutation_initialized_during_capture)
        expected = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(result_wp.numpy(), expected, rtol=1.0e-4, atol=1.0e-5)

    def test_capture_after_unlaunched_capture_replays_reordering(self):
        """Replay a capture recorded after an unlaunched one with a computed permutation."""
        n = 8
        matrix = np.eye(n, dtype=np.float32) * 2.0
        indices = np.arange(n - 1)
        matrix[indices, indices + 1] = -0.25
        matrix[indices + 1, indices] = -0.25
        rhs = np.arange(1, n + 1, dtype=np.float32)

        info = DenseSquareMultiLinearInfo()
        info.finalize(dimensions=[n], dtype=wp.float32, device=self.default_device)
        matrix_wp = wp.array(matrix.reshape(1, -1), dtype=wp.float32, device=self.default_device)
        rhs_wp = wp.array(rhs, dtype=wp.float32, device=self.default_device)
        result_wp = wp.zeros(n, dtype=wp.float32, device=self.default_device)
        operator = DenseLinearOperatorData(info=info, mat=matrix_wp)
        solver = LLTBlockedRCMSolver(operator=operator, block_size=4, device=self.default_device)

        # Warm kernel modules, then invalidate the cached permutation before capture.
        solver.compute(matrix_wp)
        solver.reset()
        with wp.ScopedCapture(self.default_device):
            solver.compute(matrix_wp)
        with wp.ScopedCapture(self.default_device) as capture:
            solver.compute(matrix_wp)
            solver.solve(rhs_wp, result_wp)
        wp.capture_launch(capture.graph)

        np.testing.assert_array_equal(solver._rcm_scratch["permutation_valid"].numpy(), [1])
        expected = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(result_wp.numpy(), expected, rtol=1.0e-4, atol=1.0e-5)

    def test_parallel_factorization_with_partial_tile(self):
        """Handle partial tiles and clear panels removed between factorizations."""
        for n, batch_size in ((33, 1), (65, 1), (33, 18), (65, 18)):
            with self.subTest(n=n, batch_size=batch_size):
                matrix = np.eye(n, dtype=np.float32) * 2.0
                indices = np.arange(n - 1)
                matrix[indices, indices + 1] = -0.25
                matrix[indices + 1, indices] = -0.25
                rhs = np.ones(n, dtype=np.float32)

                info = DenseSquareMultiLinearInfo()
                info.finalize(dimensions=[n] * batch_size, dtype=wp.float32, device=self.default_device)
                matrix_wp = wp.array(
                    make_dense_matrix_storage(info, [matrix] * batch_size),
                    dtype=wp.float32,
                    device=self.default_device,
                )
                rhs_wp = wp.array(np.tile(rhs, batch_size), dtype=wp.float32, device=self.default_device)
                result_wp = wp.zeros(n * batch_size, dtype=wp.float32, device=self.default_device)
                solver = LLTBlockedRCMSolver(
                    operator=DenseLinearOperatorData(info=info, mat=matrix_wp),
                    block_size=32,
                    reuse_permutation=True,
                    parallel_factorization=True,
                    device=self.default_device,
                )

                for candidate in (matrix, np.eye(n, dtype=np.float32) * 2.0):
                    matrix_wp.assign(make_dense_matrix_storage(info, [candidate] * batch_size))
                    solver.compute(matrix_wp)
                    solver.solve(rhs_wp, result_wp)
                    expected = np.tile(np.linalg.solve(candidate, rhs), batch_size)
                    np.testing.assert_allclose(result_wp.numpy(), expected, rtol=1.0e-4, atol=1.0e-5)
                # Disappearing panels must not retain values from the previous factor.
                factors = solver.L.numpy()
                for block in range(batch_size):
                    factor = get_matrix_block(block, factors, info.dimensions)
                    np.testing.assert_allclose(np.tril(factor), np.eye(n) * np.sqrt(2.0), rtol=1.0e-6, atol=0.0)

    def test_cached_permutation_on_cpu_fallback(self):
        """Verify the CPU fallback reuses a cached permutation, also in captures, and recomputes it when invalid."""
        device = wp.get_device("cpu")
        n = 8

        def make_spd(edges):
            matrix = np.zeros((n, n), dtype=np.float32)
            for row, col in edges:
                matrix[row, col] = -0.2
                matrix[col, row] = -0.2
            matrix[np.diag_indices(n)] = np.sum(np.abs(matrix), axis=1) + 1.0
            return matrix

        path_matrix = make_spd([(i, i + 1) for i in range(n - 1)])
        star_matrix = make_spd([(0, i) for i in range(1, n)])
        matrix_wp = wp.array(path_matrix.reshape(1, -1), dtype=wp.float32, device=device)
        dims = wp.array([n], dtype=wp.int32, device=device)
        offsets = wp.array([0], dtype=wp.int32, device=device)
        permutation = wp.zeros(n, dtype=wp.int32, device=device)
        scratch = rcm_batch.allocate_rcm_batch_scratch(n, 1, device)
        reorder = rcm_batch.create_rcm_batch_launch(
            A_flat=matrix_wp,
            perm_flat=permutation,
            dims=dims,
            vio=offsets,
            scratch=scratch,
            num_blocks=1,
            max_dim=n,
            use_cuda_graph=False,
            reuse_permutation=True,
            device=device,
        )

        reorder()
        cached = permutation.numpy().copy()
        matrix_wp.assign(star_matrix.reshape(1, -1))
        reorder()
        np.testing.assert_array_equal(permutation.numpy(), cached)

        recomputed = wp.zeros_like(permutation)
        fresh_scratch = rcm_batch.allocate_rcm_batch_scratch(n, 1, device)
        recompute = rcm_batch.create_rcm_batch_launch(
            A_flat=matrix_wp,
            perm_flat=recomputed,
            dims=dims,
            vio=offsets,
            scratch=fresh_scratch,
            num_blocks=1,
            max_dim=n,
            use_cuda_graph=False,
            device=device,
        )
        recompute()
        self.assertFalse(np.array_equal(recomputed.numpy(), cached))

        # A capture records the launch that sets the reorder flags without running it, so the
        # traversal must be recorded whatever the flags hold, here zeros.
        captured = wp.zeros_like(permutation)
        capture_scratch = rcm_batch.allocate_rcm_batch_scratch(n, 1, device)
        capture_scratch["reorder_active"].zero_()
        captured_reorder = rcm_batch.create_rcm_batch_launch(
            A_flat=matrix_wp,
            perm_flat=captured,
            dims=dims,
            vio=offsets,
            scratch=capture_scratch,
            num_blocks=1,
            max_dim=n,
            use_cuda_graph=False,
            device=device,
        )
        with wp.ScopedCapture(device) as capture:
            captured_reorder()
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(captured.numpy(), recomputed.numpy())

        # Replays keep the cached permutation, and compute a new one once the cache is invalid.
        with wp.ScopedCapture(device) as cached_capture:
            reorder()
        wp.capture_launch(cached_capture.graph)
        np.testing.assert_array_equal(permutation.numpy(), cached)
        scratch["permutation_valid"].zero_()
        wp.capture_launch(cached_capture.graph)
        np.testing.assert_array_equal(permutation.numpy(), recomputed.numpy())

    def test_empty_block_is_skipped(self):
        """Verify a block emptied after a cached ordering leaves the shared scratch buffers untouched."""
        for device in ("cpu", self.default_device):
            with self.subTest(device=str(device)):
                matrix = wp.ones((2, 1), dtype=wp.float32, device=device)
                dims = wp.array([1, 1], dtype=wp.int32, device=device)
                offsets = wp.array([0, 1], dtype=wp.int32, device=device)
                permutation = wp.zeros(2, dtype=wp.int32, device=device)

                # Pad the per-vertex scratch to expose writes past the last block
                scratch = rcm_batch.allocate_rcm_batch_scratch(3, 2, device)
                reorder = rcm_batch.create_rcm_batch_launch(
                    A_flat=matrix,
                    perm_flat=permutation,
                    dims=dims,
                    vio=offsets,
                    scratch=scratch,
                    num_blocks=2,
                    max_dim=1,
                    use_cuda_graph=False,
                    reuse_permutation=True,
                    device=device,
                )
                reorder()

                # Empty the second block and check that no traversal buffer is written
                dims.assign([1, 0])
                for name in ("degree", "level", "order_buf"):
                    scratch[name].fill_(-7)
                head = scratch["head"].numpy().copy()
                reorder()
                for name in ("degree", "level", "order_buf"):
                    np.testing.assert_array_equal(scratch[name].numpy(), -7, err_msg=name)
                np.testing.assert_array_equal(scratch["head"].numpy(), head)
                np.testing.assert_array_equal(permutation.numpy(), [0, 0])

    def test_solve_with_fewer_threads_than_tile_rows(self):
        """Verify the solve gathers every right-hand-side row."""
        n = 65
        rng = np.random.default_rng(self.seed)
        dense = rng.standard_normal((n, n)).astype(np.float32)
        matrix = dense @ dense.T + np.eye(n, dtype=np.float32)
        rhs = rng.standard_normal(n).astype(np.float32)

        info = DenseSquareMultiLinearInfo()
        info.finalize(dimensions=[n], dtype=wp.float32, device=self.default_device)
        matrix_wp = wp.array(matrix.reshape(1, -1), dtype=wp.float32, device=self.default_device)
        rhs_wp = wp.array(rhs, dtype=wp.float32, device=self.default_device)
        result_wp = wp.zeros(n, dtype=wp.float32, device=self.default_device)
        solver = LLTBlockedRCMSolver(
            operator=DenseLinearOperatorData(info=info, mat=matrix_wp),
            block_size=64,
            solve_block_dim=32,
            device=self.default_device,
        )

        solver.compute(matrix_wp)
        solver.solve(rhs_wp, result_wp)

        expected = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(result_wp.numpy(), expected, rtol=1.0e-3, atol=1.0e-4)

    def test_01_single_problem_dims_all_active(self):
        """
        Test the blocked LLT solver on a single small problem.
        """
        # Constants
        # N = 12  # Use this for visual debugging with small matrices
        N = 2000  # Use this for performance testing with large matrices

        # Create a single-instance problem
        problem = RandomProblemLLT(
            dims=N,
            seed=self.seed,
            np_dtype=np.float32,
            wp_dtype=wp.float32,
            device=self.default_device,
        )

        # Optional verbose output
        logger.debug("Problem:\n%s\n", problem)
        logger.debug("b_np:\n%s\n", problem.b_np[0])
        logger.debug("A_np:\n%s\n", problem.A_np[0])
        logger.debug("X_np:\n%s\n", problem.X_np[0])
        logger.debug("y_np:\n%s\n", problem.y_np[0])
        logger.debug("x_np:\n%s\n", problem.x_np[0])
        logger.debug(
            "A_wp (%s):\n%s\n",
            problem.A_wp.shape,
            get_matrix_block(0, problem.A_wp.numpy(), problem.dims),
        )
        logger.debug("b_wp (%s):\n%s\n", problem.b_wp.shape, problem.b_wp.numpy().reshape((N,)))

        # Create the linear operator meta-data
        opinfo = DenseSquareMultiLinearInfo()
        opinfo.finalize(dimensions=problem.dims, dtype=problem.wp_dtype, device=self.default_device)
        logger.debug("opinfo:\n%s", opinfo)

        # Create the linear operator data structure
        operator = DenseLinearOperatorData(info=opinfo, mat=problem.A_wp)
        logger.debug("operator.info:\n%s\n", operator.info)
        logger.debug(
            "operator.mat (%s):\n%s\n",
            operator.mat.shape,
            get_matrix_block(0, operator.mat.numpy(), problem.dims),
        )

        # Create a SequentialCholeskyFactorizer instance
        llt = LLTBlockedRCMSolver(operator=operator, device=self.default_device)
        self.assertIsNotNone(llt._operator)
        self.assertEqual(llt.dtype, problem.wp_dtype)
        self.assertEqual(llt.device, self.default_device)
        self.assertIsNotNone(llt._L)
        self.assertIsNotNone(llt._y)
        self.assertEqual(llt.L.size, problem.A_wp.size)
        self.assertEqual(llt.y.size, problem.b_wp.size)

        ###
        # Matrix factorization
        ###

        # Factorize the target square-symmetric matrix
        llt.compute(A=problem.A_wp)
        logger.debug("llt.L (%s):\n%s\n", llt.L.shape, get_matrix_block(0, llt.L.numpy(), problem.dims))

        # Extract L, P from warp to numpy
        P_wp_np = get_vector_block(0, llt.P.numpy(), problem.dims, problem.maxdims)
        logger.debug("P_wp_np (%s):\n%s\n", P_wp_np.shape, P_wp_np)
        L_wp_np = get_matrix_block(0, llt.L.numpy(), problem.dims)
        logger.debug("L_wp_np (%s):\n%s\n", L_wp_np.shape, L_wp_np)

        # Check matrix reconstruction against original matrix
        A_hat_wp_np = L_wp_np @ L_wp_np.T
        A_wp_np = A_hat_wp_np[P_wp_np][:, P_wp_np]
        logger.debug("A_np (%s):\n%s\n", problem.A_np[0].shape, problem.A_np[0])
        logger.debug("A_wp_np (%s):\n%s\n", A_wp_np.shape, A_wp_np)
        debug_print_error_stats("A", A_wp_np, problem.A_np[0], problem.dims[0])
        np.testing.assert_allclose(A_wp_np, problem.A_np[0], rtol=1e-3, atol=1e-4, err_msg="A")

        ###
        # Linear system solve
        ###

        # Prepare the solution vector x
        x_wp = wp.zeros_like(problem.b_wp, device=self.default_device)

        # Solve the linear system using the factorization
        llt.solve(b=problem.b_wp, x=x_wp)

        # Convert the warp array to numpy for verification
        x_wp_np = get_vector_block(0, x_wp.numpy(), problem.dims, problem.maxdims)
        logger.debug("x_np (%s):\n%s\n", problem.x_np[0].shape, problem.x_np[0])
        logger.debug("x_wp_np (%s):\n%s\n", x_wp_np.shape, x_wp_np)

        # Assert the result is as expected
        debug_print_error_stats("x", x_wp_np, problem.x_np[0], problem.dims[0])
        np.testing.assert_allclose(x_wp_np, problem.x_np[0], rtol=1e-3, atol=1e-4, err_msg="x")

        ###
        # Linear system solve in-place
        ###

        # Prepare the solution vector x
        x_wp = wp.zeros_like(problem.b_wp, device=self.default_device)
        wp.copy(x_wp, problem.b_wp)

        # Solve the linear system using the factorization
        llt.solve_inplace(x=x_wp)

        # Convert the warp array to numpy for verification
        x_wp_np = get_vector_block(0, x_wp.numpy(), problem.dims, problem.maxdims)
        logger.debug("x_wp_np (%s):\n%s\n", x_wp_np.shape, x_wp_np)

        # Assert the result is as expected
        debug_print_error_stats("x", x_wp_np, problem.x_np[0], problem.dims[0])
        np.testing.assert_allclose(x_wp_np, problem.x_np[0], rtol=1e-3, atol=1e-4, err_msg="x")

    def test_02_single_problem_dims_partially_active(self):
        """
        Test the blocked LLT solver on a single small problem.
        """
        # Constants
        # N_max = 16  # Use this for visual debugging with small matrices
        # N_act = 11
        N_max = 2000  # Use this for performance testing with large matrices
        N_act = 1537

        # Create a single-instance problem
        problem = RandomProblemLLT(
            dims=N_act,
            maxdims=N_max,
            seed=self.seed,
            np_dtype=np.float32,
            wp_dtype=wp.float32,
            device=self.default_device,
        )

        # Optional verbose output
        logger.debug("Problem:\n%s\n", problem)
        logger.debug("b_np:\n%s\n", problem.b_np[0])
        logger.debug("A_np:\n%s\n", problem.A_np[0])
        logger.debug("X_np:\n%s\n", problem.X_np[0])
        logger.debug("y_np:\n%s\n", problem.y_np[0])
        logger.debug("x_np:\n%s\n", problem.x_np[0])
        logger.debug(
            "A_wp (%s):\n%s\n",
            problem.A_wp.shape,
            get_matrix_block(0, problem.A_wp.numpy(), problem.dims),
        )
        logger.debug("b_wp (%s):\n%s\n", problem.b_wp.shape, problem.b_wp.numpy().reshape((N_max,)))

        # Create the linear operator meta-data
        opinfo = DenseSquareMultiLinearInfo()
        opinfo.finalize(dimensions=problem.maxdims, dtype=problem.wp_dtype, device=self.default_device)
        logger.debug("opinfo:\n%s", opinfo)

        # Create the linear operator data structure
        operator = DenseLinearOperatorData(info=opinfo, mat=problem.A_wp)
        logger.debug("operator.info:\n%s\n", operator.info)
        logger.debug(
            "operator.mat (%s):\n%s\n",
            operator.mat.shape,
            get_matrix_block(0, operator.mat.numpy(), problem.dims),
        )

        # Create a SequentialCholeskyFactorizer instance
        llt = LLTBlockedRCMSolver(operator=operator, device=self.default_device)
        self.assertIsNotNone(llt._operator)
        self.assertEqual(llt.dtype, problem.wp_dtype)
        self.assertEqual(llt.device, self.default_device)
        self.assertIsNotNone(llt._L)
        self.assertIsNotNone(llt._y)
        self.assertEqual(llt.L.size, problem.A_wp.size)
        self.assertEqual(llt.y.size, problem.b_wp.size)

        # IMPORTANT: Now we set the active dimensions in the operator info
        operator.info.dim.fill_(N_act)

        ###
        # Matrix factorization
        ###

        # Factorize the target square-symmetric matrix
        llt.compute(A=problem.A_wp)
        logger.debug("llt.L (%s):\n%s\n", llt.L.shape, get_matrix_block(0, llt.L.numpy(), problem.dims))

        # Extract L, P from warp to numpy
        P_wp_np = get_vector_block(0, llt.P.numpy(), problem.dims, problem.maxdims)
        logger.debug("P_wp_np (%s):\n%s\n", P_wp_np.shape, P_wp_np)
        L_wp_np = get_matrix_block(0, llt.L.numpy(), problem.dims)
        logger.debug("L_wp_np (%s):\n%s\n", L_wp_np.shape, L_wp_np)

        # Check matrix reconstruction against original matrix
        A_hat_wp_np = L_wp_np @ L_wp_np.T
        A_wp_np = A_hat_wp_np[P_wp_np][:, P_wp_np]
        logger.debug("A_np (%s):\n%s\n", problem.A_np[0].shape, problem.A_np[0])
        logger.debug("A_wp_np (%s):\n%s\n", A_wp_np.shape, A_wp_np)
        debug_print_error_stats("A", A_wp_np, problem.A_np[0], problem.dims[0])
        np.testing.assert_allclose(A_wp_np, problem.A_np[0], rtol=1e-3, atol=1e-4, err_msg="A")

        ###
        # Linear system solve
        ###

        # Prepare the solution vector x
        x_wp = wp.zeros_like(problem.b_wp, device=self.default_device)

        # Solve the linear system using the factorization
        llt.solve(b=problem.b_wp, x=x_wp)

        # Convert the warp array to numpy for verification
        x_wp_np = get_vector_block(0, x_wp.numpy(), problem.dims, problem.maxdims)
        logger.debug("x_wp_np (%s):\n%s\n", x_wp_np.shape, x_wp_np)

        # Assert the result is as expected
        debug_print_error_stats("x", x_wp_np, problem.x_np[0], problem.dims[0])
        np.testing.assert_allclose(x_wp_np, problem.x_np[0], rtol=1e-3, atol=1e-4, err_msg="x")

        ###
        # Linear system solve in-place
        ###

        # Prepare the solution vector x
        x_wp = wp.zeros_like(problem.b_wp, device=self.default_device)
        wp.copy(x_wp, problem.b_wp)

        # Solve the linear system using the factorization
        llt.solve_inplace(x=x_wp)

        # Convert the warp array to numpy for verification
        x_wp_np = get_vector_block(0, x_wp.numpy(), problem.dims, problem.maxdims)
        logger.debug("x_wp_np (%s):\n%s\n", x_wp_np.shape, x_wp_np)

        # Assert the result is as expected
        debug_print_error_stats("x", x_wp_np, problem.x_np[0], problem.dims[0])
        np.testing.assert_allclose(x_wp_np, problem.x_np[0], rtol=1e-3, atol=1e-4, err_msg="x")

    def test_03_multiple_problems_dims_all_active(self):
        """
        Test the blocked LLT solver on multiple small problems.
        """
        # Constants
        N = [7, 8, 9, 10, 11]
        # N = [16, 64, 128, 512, 1024]

        # Create a single-instance problem
        problem = RandomProblemLLT(
            dims=N,
            seed=self.seed,
            np_dtype=np.float32,
            wp_dtype=wp.float32,
            device=self.default_device,
        )
        logger.debug("Problem:\n%s\n", problem)

        # Optional verbose output
        for i in range(problem.num_blocks):
            A_wp_np = get_matrix_block(i, problem.A_wp.numpy(), problem.dims)
            b_wp_np = get_vector_block(i, problem.b_wp.numpy(), problem.dims, problem.maxdims)
            logger.debug("[%d]: b_np:\n%s\n", i, problem.b_np[i])
            logger.debug("[%d]: A_np:\n%s\n", i, problem.A_np[i])
            logger.debug("[%d]: X_np:\n%s\n", i, problem.X_np[i])
            logger.debug("[%d]: y_np:\n%s\n", i, problem.y_np[i])
            logger.debug("[%d]: x_np:\n%s\n", i, problem.x_np[i])
            logger.debug("[%d]: A_wp_np (%s):\n%s\n", i, A_wp_np.shape, A_wp_np)
            logger.debug("[%d]: b_wp_np (%s):\n%s\n", i, b_wp_np.shape, b_wp_np)

        # Create the linear operator meta-data
        opinfo = DenseSquareMultiLinearInfo()
        opinfo.finalize(dimensions=problem.dims, dtype=problem.wp_dtype, device=self.default_device)
        logger.debug("opinfo:\n%s", opinfo)

        # Create the linear operator data structure
        operator = DenseLinearOperatorData(info=opinfo, mat=problem.A_wp)
        logger.debug("operator.info:\n%s\n", operator.info)
        logger.debug("operator.mat shape:\n%s\n", operator.mat.shape)

        # Create a SequentialCholeskyFactorizer instance
        llt = LLTBlockedRCMSolver(operator=operator, device=self.default_device)
        self.assertIsNotNone(llt._operator)
        self.assertEqual(llt.dtype, problem.wp_dtype)
        self.assertEqual(llt.device, self.default_device)
        self.assertIsNotNone(llt._L)
        self.assertIsNotNone(llt._y)
        self.assertEqual(llt.L.size, problem.A_wp.size)
        self.assertEqual(llt.y.size, problem.b_wp.size)

        ###
        # Matrix factorization
        ###

        # Factorize the target square-symmetric matrix
        llt.compute(A=problem.A_wp)

        # Iterate over all problems for verification
        for i in range(problem.num_blocks):
            # Extract L, P from warp to numpy
            P_wp_np = get_vector_block(i, llt.P.numpy(), problem.dims, problem.maxdims)
            logger.debug("P_wp_np (%s):\n%s\n", P_wp_np.shape, P_wp_np)
            L_wp_np = get_matrix_block(i, llt.L.numpy(), problem.dims)
            logger.debug("L_wp_np (%s):\n%s\n", L_wp_np.shape, L_wp_np)

            # Check matrix reconstruction against original matrix
            A_hat_wp_np = L_wp_np @ L_wp_np.T
            A_wp_np = A_hat_wp_np[P_wp_np][:, P_wp_np]
            logger.debug("A_np (%s):\n%s\n", problem.A_np[i].shape, problem.A_np[i])
            logger.debug("A_wp_np (%s):\n%s\n", A_wp_np.shape, A_wp_np)
            debug_print_error_stats("A", A_wp_np, problem.A_np[i], problem.dims[i])
            np.testing.assert_allclose(A_wp_np, problem.A_np[i], rtol=1e-3, atol=1e-4, err_msg="A")

        ###
        # Linear system solve
        ###

        # Prepare the solution vector x
        x_wp = wp.zeros_like(problem.b_wp, device=self.default_device)

        # Solve the linear system using the factorization
        llt.solve(b=problem.b_wp, x=x_wp)

        # Iterate over all problems for verification
        for i in range(problem.num_blocks):
            # Convert the warp array to numpy for verification
            x_wp_np = get_vector_block(i, x_wp.numpy(), problem.dims, problem.maxdims)
            logger.debug("x_wp_np (%s):\n%s\n", x_wp_np.shape, x_wp_np)
            logger.debug("x_np (%s):\n%s\n", problem.x_np[i].shape, problem.x_np[i])

            # Assert the result is as expected
            debug_print_error_stats("x", x_wp_np, problem.x_np[i], problem.dims[i])
            np.testing.assert_allclose(x_wp_np, problem.x_np[i], rtol=1e-3, atol=1e-4, err_msg="x")

        ###
        # Linear system solve in-place
        ###

        # Prepare the solution vector x
        x_wp = wp.zeros_like(problem.b_wp, device=self.default_device)
        wp.copy(x_wp, problem.b_wp)

        # Solve the linear system using the factorization
        llt.solve_inplace(x=x_wp)

        # Iterate over all problems for verification
        for i in range(problem.num_blocks):
            # Convert the warp array to numpy for verification
            x_wp_np = get_vector_block(i, x_wp.numpy(), problem.dims, problem.maxdims)
            logger.debug("x_wp_np (%s):\n%s\n", x_wp_np.shape, x_wp_np)
            logger.debug("x_np (%s):\n%s\n", problem.x_np[i].shape, problem.x_np[i])

            # Assert the result is as expected
            debug_print_error_stats("x", x_wp_np, problem.x_np[i], problem.dims[i])
            np.testing.assert_allclose(x_wp_np, problem.x_np[i], rtol=1e-3, atol=1e-4, err_msg="x")

    def test_04_multiple_problems_dims_partially_active(self):
        """
        Test the blocked LLT solver on multiple small problems.
        """
        # Constants
        N_max = [7, 8, 9, 14, 21]  # Use this for unit testing with small matrices
        N_act = [5, 6, 4, 11, 17]
        # N_max = [16, 64, 128, 512, 1024]  # Use this for performance testing with large matrices
        # N_act = [11, 51, 101, 376, 999]

        # Create a single-instance problem
        problem = RandomProblemLLT(
            dims=N_act,
            maxdims=N_max,
            seed=self.seed,
            np_dtype=np.float32,
            wp_dtype=wp.float32,
            device=self.default_device,
        )
        logger.debug("Problem:\n%s\n", problem)

        # Optional verbose output
        for i in range(problem.num_blocks):
            A_wp_np = get_matrix_block(i, problem.A_wp.numpy(), problem.dims)
            b_wp_np = get_vector_block(i, problem.b_wp.numpy(), problem.dims, problem.maxdims)
            logger.debug("[%d]: b_np:\n%s\n", i, problem.b_np[i])
            logger.debug("[%d]: A_np:\n%s\n", i, problem.A_np[i])
            logger.debug("[%d]: X_np:\n%s\n", i, problem.X_np[i])
            logger.debug("[%d]: y_np:\n%s\n", i, problem.y_np[i])
            logger.debug("[%d]: x_np:\n%s\n", i, problem.x_np[i])
            logger.debug("[%d]: A_wp_np (%s):\n%s\n", i, A_wp_np.shape, A_wp_np)
            logger.debug("[%d]: b_wp_np (%s):\n%s\n", i, b_wp_np.shape, b_wp_np)

        # Create the linear operator meta-data
        opinfo = DenseSquareMultiLinearInfo()
        opinfo.finalize(dimensions=problem.maxdims, dtype=problem.wp_dtype, device=self.default_device)
        logger.debug("opinfo:\n%s", opinfo)

        # Create the linear operator data structure
        operator = DenseLinearOperatorData(info=opinfo, mat=problem.A_wp)
        logger.debug("operator.info:\n%s\n", operator.info)
        logger.debug("operator.mat shape:\n%s\n", operator.mat.shape)

        # Create a SequentialCholeskyFactorizer instance
        llt = LLTBlockedRCMSolver(operator=operator, device=self.default_device)
        self.assertIsNotNone(llt._operator)
        self.assertEqual(llt.dtype, problem.wp_dtype)
        self.assertEqual(llt.device, self.default_device)
        self.assertIsNotNone(llt._L)
        self.assertIsNotNone(llt._y)
        self.assertEqual(llt.L.size, problem.A_wp.size)
        self.assertEqual(llt.y.size, problem.b_wp.size)

        # IMPORTANT: Now we set the active dimensions in the operator info
        operator.info.dim.assign(N_act)

        ###
        # Matrix factorization
        ###

        # Factorize the target square-symmetric matrix
        llt.compute(A=problem.A_wp)

        # Iterate over all problems for verification
        for i in range(problem.num_blocks):
            # Extract L, P from warp to numpy
            P_wp_np = get_vector_block(i, llt.P.numpy(), problem.dims, problem.maxdims)
            logger.debug("P_wp_np (%s):\n%s\n", P_wp_np.shape, P_wp_np)
            L_wp_np = get_matrix_block(i, llt.L.numpy(), problem.dims)
            logger.debug("L_wp_np (%s):\n%s\n", L_wp_np.shape, L_wp_np)
            logger.debug("X_np (%s):\n%s\n", problem.X_np[i].shape, problem.X_np[i])

            # Check matrix reconstruction against original matrix
            A_hat_wp_np = L_wp_np @ L_wp_np.T
            A_wp_np = A_hat_wp_np[P_wp_np][:, P_wp_np]
            logger.debug("A_np (%s):\n%s\n", problem.A_np[i].shape, problem.A_np[i])
            logger.debug("A_wp_np (%s):\n%s\n", A_wp_np.shape, A_wp_np)
            debug_print_error_stats("A", A_wp_np, problem.A_np[i], problem.dims[i])
            np.testing.assert_allclose(A_wp_np, problem.A_np[i], rtol=1e-3, atol=1e-4, err_msg="A")

        ###
        # Linear system solve
        ###

        # Prepare the solution vector x
        x_wp = wp.zeros_like(problem.b_wp, device=self.default_device)

        # Solve the linear system using the factorization
        llt.solve(b=problem.b_wp, x=x_wp)

        # Iterate over all problems for verification
        for i in range(problem.num_blocks):
            # Convert the warp array to numpy for verification
            x_wp_np = get_vector_block(i, x_wp.numpy(), problem.dims, problem.maxdims)
            logger.debug("x_wp_np (%s):\n%s\n", x_wp_np.shape, x_wp_np)
            logger.debug("x_np (%s):\n%s\n", problem.x_np[i].shape, problem.x_np[i])

            # Assert the result is as expected
            debug_print_error_stats("x", x_wp_np, problem.x_np[i], problem.dims[i])
            np.testing.assert_allclose(x_wp_np, problem.x_np[i], rtol=1e-3, atol=1e-4, err_msg="x")

        ###
        # Linear system solve in-place
        ###

        # Prepare the solution vector x
        x_wp = wp.zeros_like(problem.b_wp, device=self.default_device)
        wp.copy(x_wp, problem.b_wp)

        # Solve the linear system using the factorization
        llt.solve_inplace(x=x_wp)

        # Iterate over all problems for verification
        for i in range(problem.num_blocks):
            # Convert the warp array to numpy for verification
            x_wp_np = get_vector_block(i, x_wp.numpy(), problem.dims, problem.maxdims)
            logger.debug("x_wp_np (%s):\n%s\n", x_wp_np.shape, x_wp_np)
            logger.debug("x_np (%s):\n%s\n", problem.x_np[i].shape, problem.x_np[i])

            # Assert the result is as expected
            debug_print_error_stats("x", x_wp_np, problem.x_np[i], problem.dims[i])
            np.testing.assert_allclose(x_wp_np, problem.x_np[i], rtol=1e-3, atol=1e-4, err_msg="x")


###
# Test execution
###

if __name__ == "__main__":
    # Test setup
    newton.utils.setup_console_logging()
    setup_tests()

    # TODO: How can we get these to work?
    # Ensure the AOT module is compiled for the current device
    # wp.compile_aot_module(module=linear, device=wp.get_preferred_device())
    # wp.load_aot_module(module=linear.factorize.llt_sequential, device=wp.get_preferred_device())

    # Run all tests
    unittest.main(verbosity=2)
