# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""KAMINO: Linear Algebra: Blocked Semi-Sparse LLT (i.e. Cholesky) factorization using Warp's Tile API."""

from __future__ import annotations

from functools import cache

import numpy as np
import warp as wp

from ._tile_builtins import (
    HAS_TILE_MATMUL_LEFT_TRANSPOSE_UPDATE,
    HAS_TILE_MATMUL_TRANSPOSE_UPDATE,
)

###
# Module interface
###

__all__ = ["SemiSparseBlockCholeskySolverBatched"]


###
# Module configs
###

wp.set_module_options(
    {"deterministic": wp.DeterministicMode.NOT_GUARANTEED, "enable_backward": False, "default_grid_stride": False}
)


def cuthill_mckee_ordering(M):
    """
    Given a symmetric binary matrix M (0/1, shape n x n), returns a permutation array P
    such that reordering both the rows and columns of M by P (i.e., M[P][:, P]) produces
    a matrix with reduced bandwidth according to the Cuthill-McKee algorithm (a minimal fill-in heuristic).
    """
    n = M.shape[0]
    visited = np.zeros(n, dtype=bool)
    degrees = M.sum(axis=1)
    order = []

    for start in np.argsort(degrees):
        if not visited[start]:
            queue = [start]
            visited[start] = True
            while queue:
                node = queue.pop(0)
                order.append(node)
                # Find unvisited neighbors
                neighbors = np.where((M[node] != 0) & (~visited))[0]
                # Sort neighbors by degree (ascending)
                neighbors = neighbors[np.argsort(degrees[neighbors])]
                for neighbor in neighbors:
                    visited[neighbor] = True
                queue.extend(neighbors)

    # For minimal fill-in, use reverse Cuthill-McKee
    P = order[::-1]
    return np.array(P, dtype=int)


def compute_inverse_ordering(ordering):
    """
    Computes the inverse permutation of the given ordering.

    Args:
        ordering: The permutation array used for reordering (length n).

    Returns:
        The inverse permutation array.
    """
    inv_ordering = np.empty_like(ordering)
    inv_ordering[ordering] = np.arange(len(ordering))
    return inv_ordering


@wp.kernel
def reorder_rows_cols_kernel(
    src: wp.array3d[float],
    dst: wp.array3d[float],
    ordering: wp.array2d[int],
    n_rows_arr: wp.array[int],
    n_cols_arr: wp.array[int],
    batch_mask: wp.array[wp.bool],
):
    """Apply a permutation to each matrix along its rows and columns."""
    batch_id, i, j = wp.tid()
    n_rows = n_rows_arr[batch_id]
    n_cols = n_cols_arr[batch_id]
    if i < n_rows and j < n_cols and batch_mask[batch_id]:
        src_row = ordering[batch_id, i]
        src_col = ordering[batch_id, j]
        dst[batch_id, i, j] = src[batch_id, src_row, src_col]


@wp.kernel
def reorder_rows_kernel(
    src: wp.array3d[float],
    dst: wp.array3d[float],
    ordering: wp.array2d[int],
    n_rows_arr: wp.array[int],
    batch_mask: wp.array[wp.bool],
):
    """Apply a row permutation to each matrix of RHS column vectors."""
    batch_id, i, rhs_id = wp.tid()
    n_rows = n_rows_arr[batch_id]
    if i < n_rows and batch_mask[batch_id]:
        src_row = ordering[batch_id, i]
        dst[batch_id, i, rhs_id] = src[batch_id, src_row, rhs_id]


def to_binary_matrix(M):
    return (M != 0).astype(int)


def sparsity_to_tiles(sparsity_matrix, tile_size):
    """
    Given a 2D 0/1 sparsity matrix and a tile size,
    returns a 2D 0/1 matrix indicating which tiles are nonzero.
    """
    n_rows, n_cols = sparsity_matrix.shape
    n_tile_rows = (n_rows + tile_size - 1) // tile_size
    n_tile_cols = (n_cols + tile_size - 1) // tile_size
    tile_matrix = np.zeros((n_tile_rows, n_tile_cols), dtype=int)
    for i in range(n_rows):
        for j in range(n_cols):
            if sparsity_matrix[i, j] != 0:
                tile_row = i // tile_size
                tile_col = j // tile_size
                tile_matrix[tile_row, tile_col] = 1
    return tile_matrix


def symbolic_cholesky_dense(M, tile_size):
    """
    Given a symmetric 0/1 matrix M, returns the block sparsity pattern (lower-triangular, bool)
    for the Cholesky factor L of M, using a block Cholesky symbolic analysis.
    The output is a 2D 0/1 matrix of shape (n_tiles, n_tiles) indicating which tiles of L are nonzero.

    This implementation follows the classical symbolic block Cholesky fill-in algorithm:
    For each block row i, and for each block column j < i, if M[i, j] is nonzero or
    there exists a k < j such that both L[i, k] and L[j, k] are nonzero, then L[i, j] is nonzero.
    """

    # Dimensions
    n = M.shape[0]
    n_tiles = (n + tile_size - 1) // tile_size

    # Compute block sparsity pattern of M
    M_tile_pattern = sparsity_to_tiles(M, tile_size)

    # Initialize L_tile_pattern as strictly lower triangle of M_tile_pattern
    L_tile_pattern = np.zeros((n_tiles, n_tiles), dtype=bool)
    for i in range(n_tiles):
        for j in range(i + 1):
            L_tile_pattern[i, j] = bool(M_tile_pattern[i, j])

    # Symbolic block Cholesky fill-in
    for j in range(n_tiles):
        for i in range(j + 1, n_tiles):
            if not L_tile_pattern[i, j]:
                # Check for fill-in: does there exist k < j such that L[i, k] and L[j, k] are nonzero?
                for k in range(j):
                    if L_tile_pattern[i, k] and L_tile_pattern[j, k]:
                        L_tile_pattern[i, j] = True
                        break

    # Only lower triangle is relevant for Cholesky
    L_tile_pattern = np.tril(L_tile_pattern, k=0)
    return L_tile_pattern.astype(np.int32)


@cache
def create_blocked_cholesky_kernel(block_size: int):
    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def blocked_cholesky_kernel(
        A_batched: wp.array3d[float],
        L_batched: wp.array3d[float],
        L_tile_pattern_batched: wp.array3d[int],
        active_matrix_size_arr: wp.array[int],
        batch_mask: wp.array[wp.bool],
    ):
        """
        Batched Cholesky factorization of symmetric positive definite matrices in blocks.
        For each matrix A in batch, computes lower-triangular L where A = L L^T.

        Args:
            A_batched: Input SPD matrices (batch_size, n, n)
            L_batched: Output Cholesky factors (batch_size, n, n)
            L_tile_pattern_batched: Sparsity pattern for L tiles (1=nonzero, 0=zero)
            active_matrix_size_arr: Size of each active matrix in batch
            batch_mask: Boolean flag for each matrix in the batch, indicating whether to process it (False = skip)

        Notes:
            - Parallel processing across batch dimension
            - Block size = block_size x block_size
            - Uses tile patterns to skip zero blocks
            - A must support block reading
        """
        batch_id, tid_block = wp.tid()
        num_threads_per_block = wp.block_dim()

        if not batch_mask[batch_id]:
            return

        A = A_batched[batch_id]
        L = L_batched[batch_id]
        L_tile_pattern = L_tile_pattern_batched[batch_id]

        active_matrix_size = active_matrix_size_arr[batch_id]

        # Round up active_matrix_size to next multiple of block_size
        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        # Process the matrix in blocks along its leading dimension.
        for k in range(0, n, block_size):
            end = k + block_size

            # Check if this diagonal tile is nonzero
            tile_k = k // block_size

            # Load current diagonal block A[k:end, k:end]
            # and update with contributions from previously computed blocks.
            A_kk_tile = wp.tile_load(A, shape=(block_size, block_size), offset=(k, k), storage="shared")
            # The following pads the matrix if it is not divisible by block_size
            if k + block_size > active_matrix_size:
                num_tile_elements = block_size * block_size
                num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block

                for i in range(num_iterations):
                    linear_index = tid_block + i * num_threads_per_block
                    linear_index = linear_index % num_tile_elements
                    row = linear_index // block_size
                    col = linear_index % block_size
                    value = A_kk_tile[row, col]
                    if k + row >= active_matrix_size or k + col >= active_matrix_size:
                        value = wp.where(row == col, float(1), float(0))
                    A_kk_tile[row, col] = value

            if k > 0:
                for j in range(0, k, block_size):
                    tile_j = j // block_size
                    # Only update if both L_tile_pattern[tile_k, tile_j] is nonzero
                    if L_tile_pattern[tile_k, tile_j] == 0:
                        continue
                    L_block = wp.tile_load(L, shape=(block_size, block_size), offset=(k, j))
                    if wp.static(HAS_TILE_MATMUL_TRANSPOSE_UPDATE):
                        wp.tile_matmul_transpose_update(A_kk_tile, L_block, L_block, alpha=-1.0)
                    else:
                        L_block_T = wp.tile_transpose(L_block)
                        wp.tile_matmul(L_block, L_block_T, A_kk_tile, alpha=-1.0)
                    # equivalent to A_kk_tile -= L_block * L_block_T, without intermediate allocation

            # Compute the Cholesky factorization for the block
            wp.tile_cholesky_inplace(A_kk_tile)  # In-place solve to avoid extra allocation
            wp.tile_store(L, A_kk_tile, offset=(k, k))

            # Process the blocks below the current block
            for i in range(end, n, block_size):
                tile_i = i // block_size

                # Only store result if L_tile_pattern[tile_i, tile_k] is nonzero
                if L_tile_pattern[tile_i, tile_k] == 0:
                    continue

                A_ik_tile = wp.tile_load(A, shape=(block_size, block_size), offset=(i, k), storage="shared")
                # The following if pads the matrix if it is not divisible by block_size
                if i + block_size > active_matrix_size or k + block_size > active_matrix_size:
                    num_tile_elements = block_size * block_size
                    num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block

                    for ii in range(num_iterations):
                        linear_index = tid_block + ii * num_threads_per_block
                        linear_index = linear_index % num_tile_elements
                        row = linear_index // block_size
                        col = linear_index % block_size
                        value = A_ik_tile[row, col]
                        if i + row >= active_matrix_size or k + col >= active_matrix_size:
                            value = wp.where(i + row == k + col, float(1), float(0))
                        A_ik_tile[row, col] = value

                if k > 0:
                    for j in range(0, k, block_size):
                        tile_j = j // block_size
                        # Only update if both L_tile_pattern[tile_i, tile_j] and L_tile_pattern[tile_k, tile_j] are nonzero
                        if L_tile_pattern[tile_i, tile_j] == 0 or L_tile_pattern[tile_k, tile_j] == 0:
                            continue
                        L_tile = wp.tile_load(L, shape=(block_size, block_size), offset=(i, j))
                        L_2_tile = wp.tile_load(L, shape=(block_size, block_size), offset=(k, j))
                        if wp.static(HAS_TILE_MATMUL_TRANSPOSE_UPDATE):
                            wp.tile_matmul_transpose_update(A_ik_tile, L_tile, L_2_tile, alpha=-1.0)
                        else:
                            L_T_tile = wp.tile_transpose(L_2_tile)
                            wp.tile_matmul(L_tile, L_T_tile, A_ik_tile, alpha=-1.0)
                        # equivalent to A_ik_tile -= L_tile * L_T_tile, without intermediate allocation

                t = wp.tile_transpose(A_ik_tile)
                wp.tile_lower_solve_inplace(A_kk_tile, t)  # In-place solve to avoid extra allocation
                sol_tile = wp.tile_transpose(t)

                wp.tile_store(L, sol_tile, offset=(i, k))

    return blocked_cholesky_kernel


@cache
def create_blocked_cholesky_solve_kernel(block_size: int):
    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def blocked_cholesky_solve_kernel(
        L_batched: wp.array3d[float],
        L_tile_pattern_batched: wp.array3d[int],
        b_batched: wp.array3d[float],
        x_batched: wp.array3d[float],
        y_batched: wp.array3d[float],
        active_matrix_size_arr: wp.array[int],
        batch_mask: wp.array[wp.bool],
    ):
        """
        Batched blocked Cholesky solver kernel. For each batch, solves A x = b using L L^T = A.
        Uses forward/backward substitution with block size optimization.
        """

        batch_id, rhs_id, _tid_block = wp.tid()

        if not batch_mask[batch_id]:
            return

        L = L_batched[batch_id]
        b = b_batched[batch_id]
        x = x_batched[batch_id]
        y = y_batched[batch_id]
        L_tile_pattern = L_tile_pattern_batched[batch_id]
        active_matrix_size = active_matrix_size_arr[batch_id]

        # Round up active_matrix_size to next multiple of block_size
        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        # Forward substitution: solve L y = b
        for i in range(0, n, block_size):
            tile_i = i // block_size
            # Only process if diagonal block is present
            if L_tile_pattern[tile_i, tile_i] == 0:
                continue

            rhs_tile = wp.tile_load(b, shape=(block_size, 1), offset=(i, rhs_id))
            # Hoist the diagonal load above the j loop so the shared-memory fetch can
            # overlap with the gemm pipeline below.
            L_diag = wp.tile_load(L, shape=(block_size, block_size), offset=(i, i))
            if i > 0:
                for j in range(0, i, block_size):
                    tile_j = j // block_size
                    # Only process if L_tile_pattern[tile_i, tile_j] is nonzero
                    if L_tile_pattern[tile_i, tile_j] == 0:
                        continue
                    L_block = wp.tile_load(L, shape=(block_size, block_size), offset=(i, j))
                    y_block = wp.tile_load(y, shape=(block_size, 1), offset=(j, rhs_id))
                    wp.tile_matmul(L_block, y_block, rhs_tile, alpha=-1.0)
                    # equivalent to rhs_tile -= L_block * y_block, without intermediate allocation
            wp.tile_lower_solve_inplace(L_diag, rhs_tile)  # In-place solve to avoid extra allocation
            wp.tile_store(y, rhs_tile, offset=(i, rhs_id))

        # Backward substitution: solve L^T x = y
        for i in range(n - block_size, -1, -block_size):
            tile_i = i // block_size
            # Only process if diagonal block is present
            if L_tile_pattern[tile_i, tile_i] == 0:
                continue

            i_start = i
            i_end = i_start + block_size
            rhs_tile = wp.tile_load(y, shape=(block_size, 1), offset=(i_start, rhs_id))
            # Hoist the diagonal load above the j loop (see forward sub above).
            L_diag = wp.tile_load(L, shape=(block_size, block_size), offset=(i_start, i_start))
            if i_end < n:
                for j in range(i_end, n, block_size):
                    tile_j = j // block_size
                    # Only process if L_tile_pattern[tile_j, tile_i] is nonzero
                    if L_tile_pattern[tile_j, tile_i] == 0:
                        continue
                    L_tile = wp.tile_load(L, shape=(block_size, block_size), offset=(j, i_start))
                    x_tile = wp.tile_load(x, shape=(block_size, 1), offset=(j, rhs_id))
                    if wp.static(HAS_TILE_MATMUL_LEFT_TRANSPOSE_UPDATE):
                        wp.tile_matmul_left_transpose_update(rhs_tile, L_tile, x_tile, alpha=-1.0)
                    else:
                        L_T_tile = wp.tile_transpose(L_tile)
                        wp.tile_matmul(L_T_tile, x_tile, rhs_tile, alpha=-1.0)
                    # equivalent to rhs_tile -= L_T_tile * x_tile, without intermediate allocation
            wp.tile_upper_solve_inplace(wp.tile_transpose(L_diag), rhs_tile)  # In-place solve to avoid extra allocation
            wp.tile_store(x, rhs_tile, offset=(i_start, rhs_id))

    return blocked_cholesky_solve_kernel


class SemiSparseBlockCholeskySolverBatched:
    """
    Batched solver for linear systems using block Cholesky factorization.
    "Semi-sparse" because it uses dense storage but exploits sparsity by tracking zero tiles
    to skip unnecessary computation. Handles multiple systems in parallel with fixed matrix size.
    """

    def __init__(
        self,
        num_batches: int,
        max_num_equations: int,
        block_size: int = 16,
        device: wp.DeviceLike = "cuda",
        enable_reordering: bool = True,
        rhs_sizes: list[int] | None = None,
    ):
        """
        Initialize the solver given batch and matrix dimensions.

        Args:
            num_batches: Batch dimension, i.e. number of systems to solve in parallel.
            max_num_equations: Maximal matrix size (i.e. n for a n x n matrix), among all systems.
            block_size: Block size for the blocked Cholesky factorization.
            device: Device on which to allocate the solver's data.
            enable_reordering: Whether to enable Cuthill-McKee ordering as part of the factorization.
            rhs_sizes: List of right-hand-side sizes for which to enable a solve (i.e. k for a n x k RHS).
                Defaults to [1] (i.e. single-column rhs) if not provided.
                More rhs sizes can be requested after construction with :meth:`request_rhs_size()`.
                Note that only uniform RHS sizes (across the batch dimension) are supported currently.
        """
        self.num_batches = num_batches
        self.max_num_equations = max_num_equations
        self.device = device
        self.enable_reordering = enable_reordering

        self.num_threads_per_block_factorize = 128
        self.num_threads_per_block_solve = 64
        self.active_matrix_size_int = -1

        self.block_size = block_size
        self.cholesky_kernel = create_blocked_cholesky_kernel(block_size)
        self.solve_kernel = create_blocked_cholesky_solve_kernel(block_size)

        # Compute padded size rounded up to next multiple of block size
        self.padded_num_equations = (
            (self.max_num_equations + self.block_size - 1) // self.block_size
        ) * self.block_size

        # Allocate workspace arrays for factorization and solve
        self.A_swizzled = wp.zeros(
            shape=(num_batches, self.padded_num_equations, self.padded_num_equations), dtype=float, device=self.device
        )
        self.L = wp.zeros(
            shape=(num_batches, self.padded_num_equations, self.padded_num_equations), dtype=float, device=self.device
        )
        self.num_tiles = (self.padded_num_equations + self.block_size - 1) // self.block_size
        self.L_tile_pattern = wp.zeros(
            shape=(num_batches, self.num_tiles, self.num_tiles), dtype=int, device=self.device
        )

        # Allocate temporary buffers for requested RHS sizes
        self.temp_buffers: dict[int, tuple[wp.array3d[float], wp.array3d[float], wp.array3d[float]]] = {}
        """ Temporary buffers: (rhs_swizzled, result_swizzled, y) for each rhs size """
        rhs_sizes = [1] if rhs_sizes is None else rhs_sizes
        for rhs_size in rhs_sizes:
            self.request_rhs_size(rhs_size)

    def request_rhs_size(self, rhs_size: int) -> None:
        """
        Preallocate the necessary internal buffers for a solve with specified RHS size.

        Must be called before the first call to :meth:`solve()` with this specific RHS size, if
        that size was not provided upon construction as part of ``rhs_sizes``.
        """
        if rhs_size < 1:
            raise ValueError("rhs_size must be positive")
        if rhs_size not in self.temp_buffers:
            shape = (self.num_batches, self.padded_num_equations, rhs_size)
            self.temp_buffers[rhs_size] = (
                wp.zeros(shape=shape, dtype=float, device=self.device),
                wp.zeros(shape=shape, dtype=float, device=self.device),
                wp.zeros(shape=shape, dtype=float, device=self.device),
            )

    def capture_sparsity_pattern(
        self,
        A: np.ndarray,  # 3D array (batch_size, n, n)
        A_reorder_size: np.ndarray,  # 1D array (batch_size)
        eq_classes: list[list[int]] | None = None,
    ):
        """
        Captures sparsity pattern and computes fill-reducing ordering for batched matrices.

        Args:
            A: Input SPD matrices as float arrays or directly as binary 0/1 matrices indicating the sparsity
                pattern (float arrays are converted to binary automatically).
                Shape of (batch_size, n, n); or of (num_classes, n, n) if eq_classes is provided.
            A_reorder_size: Size of the active top-left block per matrix, to reorder for sparsity.
                Shape of (batch_size,); or of (num_classes,) if eq_classes is provided.
            eq_classes: List of list of matrix indices (along the batch dimension) that form equivalence classes with
                the same sparsity pattern.
                If provided, only one sparsity pattern per class should be provided in `A`.
                The computed ordering will then be broadcast to all matrices in each class.

        Computes Cuthill-McKee ordering on top-left block, analyzes symbolic Cholesky factorization,
        and stores tile-level sparsity patterns. Tiles beyond A_reorder_size are treated as dense.
        """

        batch_size = self.num_batches

        # Convert to binary
        A = to_binary_matrix(A)
        A = A[:, : self.max_num_equations, : self.max_num_equations]

        # Initialize arrays for each batch
        orderings = np.zeros((batch_size, self.max_num_equations), dtype=np.int32)
        inverse_orderings = np.zeros((batch_size, self.max_num_equations), dtype=np.int32)
        L_tile_patterns = np.zeros((batch_size, self.num_tiles, self.num_tiles), dtype=np.int32)

        # Process each equivalence class independently
        if eq_classes is None:
            eq_classes = [[i] for i in range(batch_size)]
        assert len(A) == len(eq_classes)
        assert len(A_reorder_size) == len(eq_classes)
        for class_id, eq_class in enumerate(eq_classes):
            # Call cuthill_mckee_ordering on the binary version of A and store both orderings
            reorder_size = A_reorder_size[class_id]
            ordering = cuthill_mckee_ordering(A[class_id, :reorder_size, :reorder_size])

            # Append sequential indices for remaining rows/cols
            remaining_indices = np.arange(reorder_size, self.max_num_equations)
            ordering = np.concatenate([ordering, remaining_indices])

            # Compute inverse ordering
            inverse_ordering = compute_inverse_ordering(ordering)

            # Reorder A and then extract the sparsity patterns
            if self.enable_reordering:
                A_reordered = A[class_id][ordering][:, ordering]
            else:
                A_reordered = A[class_id]

            L_tile_pattern_np = symbolic_cholesky_dense(A_reordered, self.block_size)

            # Set all tiles after A_reorder_size to 1
            reorder_tile_idx = reorder_size // self.block_size  # Conservative: Round down
            for i in range(reorder_tile_idx, self.num_tiles):
                for j in range(min(i + 1, self.num_tiles)):  # Only set lower triangular part
                    L_tile_pattern_np[i, j] = 1

            # Store ordering data for all ids in the equivalence class
            for batch_id in eq_class:
                orderings[batch_id] = ordering
                inverse_orderings[batch_id] = inverse_ordering
                L_tile_patterns[batch_id] = L_tile_pattern_np

        # Convert to warp arrays on the correct device
        self.ordering = wp.array(orderings, dtype=int, device=self.device)
        self.inverse_ordering = wp.array(inverse_orderings, dtype=int, device=self.device)
        self.L_tile_pattern = wp.array(L_tile_patterns, dtype=int, device=self.device)

    def factorize(
        self,
        A: wp.array3d[float],
        num_active_equations: wp.array[int],
        batch_mask: wp.array[wp.bool],
    ):
        """
        Computes the Cholesky factorization of a symmetric positive definite matrix A in blocks.
        It returns a lower-triangular matrix L such that A = L L^T.

        Args:
            A: Input SPD matrices of shape (batch_size, n, n).
            num_active_equations: Size of the top-left block to factorize for each matrix in the batch.
            batch_mask: Boolean flag for each matrix in the batch, indicating whether to process it (False = skip)
        """

        self.num_active_equations = num_active_equations

        # Reorder A and store in self.A_reordered
        if self.enable_reordering:
            wp.launch(
                reorder_rows_cols_kernel,
                dim=[self.num_batches, self.max_num_equations, self.max_num_equations],
                inputs=[
                    A,
                    self.A_swizzled,
                    self.ordering,
                    num_active_equations,
                    num_active_equations,
                    batch_mask,
                ],
                device=self.device,
            )
            A = self.A_swizzled

        wp.launch_tiled(
            self.cholesky_kernel,
            dim=self.num_batches,
            inputs=[A, self.L, self.L_tile_pattern, num_active_equations, batch_mask],
            block_dim=self.num_threads_per_block_factorize,
            device=self.device,
        )

    def solve(
        self,
        rhs: wp.array3d[float],
        result: wp.array3d[float],
        batch_mask: wp.array[wp.bool],
    ) -> None:
        """
        Solves A x = b given the Cholesky factor L (A = L L^T) using
        blocked forward and backward substitution.

        Args:
            rhs: Input right-hand-side matrices of shape (batch_size, n, rhs_size).
                Assumes rhs_size was requested beforehand, upon construction or with :meth:`request_rhs_size`.
            result: Output solution matrices of shape (batch_size, n, rhs_size).
            batch_mask: Boolean flag for each matrix in the batch, indicating whether to process it (False = skip)

        Raises:
            ValueError: If shapes are incompatible or ``rhs_size`` was not requested.
        """
        if rhs.shape != result.shape:
            raise ValueError("rhs and result must have identical shapes")
        if rhs.ndim != 3 or rhs.shape[0] != self.num_batches:
            raise ValueError("rhs must have shape (batch_size, n, rhs_size)")
        if rhs.shape[1] < self.max_num_equations:
            raise ValueError(f"rhs must have at least {self.max_num_equations} rows")

        # Retrieve temporary buffers
        rhs_size = rhs.shape[2]
        buffers = self.temp_buffers.get(rhs_size)
        if buffers is None:
            raise ValueError(
                f"RHS size {rhs_size} was not preallocated; call request_rhs_size({rhs_size}) before solve"
            )
        rhs_swizzled, result_swizzled, y = buffers

        # Apply reordering
        solve_rhs = rhs
        solve_result = result
        if self.enable_reordering:
            wp.launch(
                reorder_rows_kernel,
                dim=[self.num_batches, self.max_num_equations, rhs_size],
                inputs=[rhs, rhs_swizzled, self.ordering, self.num_active_equations, batch_mask],
                device=self.device,
            )
            solve_rhs = rhs_swizzled
            solve_result = result_swizzled

        # Then solve the system using blocked_cholesky_solve kernel
        wp.launch_tiled(
            self.solve_kernel,
            dim=(self.num_batches, rhs_size),
            inputs=[
                self.L,
                self.L_tile_pattern,
                solve_rhs,
                solve_result,
                y,
                self.num_active_equations,
                batch_mask,
            ],
            block_dim=self.num_threads_per_block_solve,
            device=self.device,
        )

        # Undo reordering
        if self.enable_reordering:
            wp.launch(
                reorder_rows_kernel,
                dim=[self.num_batches, self.max_num_equations, rhs_size],
                inputs=[
                    solve_result,
                    result,
                    self.inverse_ordering,
                    self.num_active_equations,
                    batch_mask,
                ],
                device=self.device,
            )
