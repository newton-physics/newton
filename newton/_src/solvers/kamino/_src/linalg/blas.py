# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""BLAS-like operations for multi-linear systems"""

import functools
from typing import Any

import warp as wp

from ..core.types import FloatType, vec7f
from .sparse_matrix import BlockDType, BlockSparseMatrices

###
# Module interface
###

__all__ = [
    "block_sparse_gemv",
    "block_sparse_matvec",
    "block_sparse_transpose_gemv",
    "block_sparse_transpose_matvec",
    "dense_gemv",
    "diag_gemv",
    "zero_dense_blocks",
]

###
# Module configs
###

wp.set_module_options(
    {"deterministic": wp.DeterministicMode.NOT_GUARANTEED, "enable_backward": False, "default_grid_stride": False}
)


##
# Kernels
##


@wp.kernel
def _mult_left_right_diag_matrix_with_matrix(
    # Inputs:
    dim: wp.array[wp.int32],
    vio: wp.array[wp.int32],
    D: wp.array[wp.float32],
    X_storage: wp.array2d[wp.float32],
    # Outputs:
    Y_storage: wp.array2d[wp.float32],
):
    # Retrieve the thread indices
    wid, tid = wp.tid()
    X = X_storage[wid]
    Y = Y_storage[wid]

    # Retrieve the number of active dimensions in the world
    n = dim[wid]

    # Compute i (row) and j (col) indices from the tid
    i = tid // n
    j = tid % n

    # Skip if indices exceed the problem size
    if i >= n or j >= n:
        return

    # Retrieve the vector index offset of the world
    v_0 = vio[wid]

    # Compute the index within the world row
    m_ij = n * i + j

    # Retrieve the ij entry of the input matrix
    X_ij = X[m_ij]

    # Retrieve the i,j entries of the diagonal matrix
    D_i = D[v_0 + i]
    D_j = D[v_0 + j]

    # Compute the i,j entry of the output matrix
    Y[m_ij] = D_i * D_j * X_ij


@wp.kernel
def _mult_left_diag_matrix_with_vector(
    # Inputs:
    dim: wp.array[wp.int32],
    vio: wp.array[wp.int32],
    D: wp.array[wp.float32],
    x: wp.array[wp.float32],
    # Outputs:
    y: wp.array[wp.float32],
):
    # Retrieve the thread index
    wid, tid = wp.tid()

    # Retrieve the number of active constraints in the world
    n = dim[wid]

    # Skip if row index exceed the problem size
    if tid >= n:
        return

    # Retrieve the vector index offset of the world
    v_0 = vio[wid]

    # Compute the global index of the vector entry
    v_i = v_0 + tid

    # Retrieve the i-th entry of the input vector
    x_i = x[v_i]

    # Retrieve the i-th entry of the diagonal matrix
    D_i = D[v_i]

    # Compute the i-th entry of the output vector
    y[v_i] = D_i * x_i


@functools.cache
def _make_masked_zero_kernel_1d(dtype: Any):
    """Factory method producing a kernel for masked zero_() operation on a flattened 2d array"""

    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def masked_zero_kernel_1d(
        # Inputs:
        segment_offset: wp.array[wp.int32],
        segment_size: wp.array[wp.int32],
        segment_mask: wp.array[wp.bool],
        # Outputs:
        x: wp.array[dtype],
    ):
        """Kernel resetting to zero segments of input array, based on input mask."""
        seg_id, coeff_id_loc = wp.tid()
        if not segment_mask[seg_id] or coeff_id_loc >= segment_size[seg_id]:
            return
        coeff_id = segment_offset[seg_id] + coeff_id_loc
        x[coeff_id] = dtype(0.0)

    return masked_zero_kernel_1d


@functools.cache
def _make_masked_zero_kernel_2d(dtype: Any):
    """Factory method producing a kernel for masked zero_() operation on a 2d array"""

    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def masked_zero_kernel_2d(
        # Inputs:
        row_mask: wp.array[wp.bool],
        # Outputs:
        x: wp.array2d[dtype],
    ):
        """Kernel resetting to zero rows of input array, based on input mask."""
        row_id, coeff_id = wp.tid()
        if not row_mask[row_id]:
            return
        x[row_id, coeff_id] = dtype(0.0)

    return masked_zero_kernel_2d


@wp.kernel
def _zero_dense_blocks(
    rows: wp.array[Any],
    cols: wp.array[Any],
    stride: wp.int32,
    X: wp.array2d[Any],
):
    bid, tid = wp.tid()
    i = wp.int64(tid)
    size = wp.int64(rows[bid]) * wp.int64(cols[bid])
    while i < size:
        X[bid, i] = X.dtype(0.0)
        i += wp.int64(stride)


@functools.cache
def _make_read_block_coeff(block_type: BlockDType):
    """Creates a @wp.func for NZB coefficient access, handling scalar/vector/matrix block types."""
    shape = block_type.shape

    @wp.func
    def read_block_coeff(
        i: wp.int32,
        j: wp.int32,
        block: block_type.warp_type,
    ) -> block_type.dtype:
        if wp.static(len(shape) == 0):  # Scalar case
            return block
        elif wp.static(len(shape) == 1):  # Vector case
            return block[j]  # Follow row-major conventions (column vectors need explicit (n, 1) shape)
        elif wp.static(len(shape) == 2):  # Matrix case
            return block[i, j]
        else:
            assert False, "Unexpected block shape"  # noqa: B011

    return read_block_coeff


def _sparse_product_options(mode: wp.DeterministicMode, output_block_size: int) -> dict:
    # Each block can scatter once per output component, even if Warp doesn't unroll the loop.
    return {
        "deterministic": mode,
        "deterministic_max_records": output_block_size,
        "enable_backward": False,
        "default_grid_stride": False,
    }


@functools.cache
def _make_block_sparse_matvec_kernel(dtype, shape, deterministic):
    block_type = BlockDType(dtype, shape)
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options=_sparse_product_options(deterministic, block_shape[0]),
    )
    def block_sparse_matvec_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Vector block offsets:
        row_start: wp.array[wp.int32],
        col_start: wp.array[wp.int32],
        # Vector:
        x: wp.array[block_type.dtype],
        y: wp.array[block_type.dtype],
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_coord = nzb_coords[global_block_idx]
        block = nzb_values[global_block_idx]

        # Perform block matrix-vector multiplication: y_block += A_block @ x_block
        if wp.static(n_block_rows == 1):
            x_idx_base = col_start[mat_id] + block_coord[1]
            acc = block_type.dtype(0.0)

            for j in range(n_block_cols):
                coeff = wp.static(_make_read_block_coeff(block_type))(0, j, block)
                acc += coeff * x[x_idx_base + j]

            wp.atomic_add(y, row_start[mat_id] + block_coord[0], acc)

        else:
            x_idx_base = col_start[mat_id] + block_coord[1]
            y_idx_base = row_start[mat_id] + block_coord[0]

            for i in range(n_block_rows):
                acc = block_type.dtype(0.0)

                for j in range(n_block_cols):
                    acc += block[i, j] * x[x_idx_base + j]

                wp.atomic_add(y, y_idx_base + i, acc)

    return block_sparse_matvec_kernel


@functools.cache
def _make_block_sparse_matvec_kernel_2d(dtype, shape, deterministic):
    block_type = BlockDType(dtype, shape)
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options=_sparse_product_options(deterministic, block_shape[0]),
    )
    def block_sparse_matvec_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Vector:
        x: wp.array2d[block_type.dtype],
        y: wp.array2d[block_type.dtype],
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_coord = nzb_coords[global_block_idx]
        block = nzb_values[global_block_idx]

        # Perform block matrix-vector multiplication: y_block += A_block @ x_block
        if wp.static(n_block_rows == 1):
            x_idx_base = block_coord[1]
            acc = block_type.dtype(0.0)

            for j in range(n_block_cols):
                coeff = wp.static(_make_read_block_coeff(block_type))(0, j, block)
                acc += coeff * x[mat_id, x_idx_base + j]

            wp.atomic_add(y, mat_id, block_coord[0], acc)

        else:
            x_idx_base = block_coord[1]
            y_idx_base = block_coord[0]

            for i in range(n_block_rows):
                acc = block_type.dtype(0.0)

                for j in range(n_block_cols):
                    acc += block[i, j] * x[mat_id, x_idx_base + j]

                wp.atomic_add(y, mat_id, y_idx_base + i, acc)

    return block_sparse_matvec_kernel


@functools.cache
def _make_block_sparse_transpose_matvec_kernel(dtype, shape, deterministic):
    block_type = BlockDType(dtype, shape)
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options=_sparse_product_options(deterministic, block_shape[1]),
    )
    def block_sparse_transpose_matvec_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Vector block offsets:
        row_start: wp.array[wp.int32],
        col_start: wp.array[wp.int32],
        # Vector:
        y: wp.array[block_type.dtype],
        x: wp.array[block_type.dtype],
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_coord = nzb_coords[global_block_idx]
        block = nzb_values[global_block_idx]

        # Perform block matrix-vector multiplication: x_block += A_block^T @ y_block
        if wp.static(n_block_rows == 1):
            x_idx_base = col_start[mat_id] + block_coord[1]
            y_val = y[row_start[mat_id] + block_coord[0]]

            for i in range(n_block_cols):
                coeff = wp.static(_make_read_block_coeff(block_type))(0, i, block)
                wp.atomic_add(x, x_idx_base + i, coeff * y_val)

        else:
            x_idx_base = col_start[mat_id] + block_coord[1]
            y_idx_base = row_start[mat_id] + block_coord[0]

            for i in range(n_block_cols):
                acc = block_type.dtype(0.0)

                for j in range(n_block_rows):
                    acc += block[j, i] * y[y_idx_base + j]

                wp.atomic_add(x, x_idx_base + i, acc)

    return block_sparse_transpose_matvec_kernel


@functools.cache
def _make_block_sparse_transpose_matvec_kernel_2d(dtype, shape, deterministic):
    block_type = BlockDType(dtype, shape)
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options=_sparse_product_options(deterministic, block_shape[1]),
    )
    def block_sparse_transpose_matvec_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Vector:
        y: wp.array2d[block_type.dtype],
        x: wp.array2d[block_type.dtype],
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_coord = nzb_coords[global_block_idx]
        block = nzb_values[global_block_idx]

        # Perform block matrix-vector multiplication: x_block += A_block^T @ y_block
        if wp.static(n_block_rows == 1):
            x_idx_base = block_coord[1]
            y_val = y[mat_id, block_coord[0]]

            for i in range(n_block_cols):
                coeff = wp.static(_make_read_block_coeff(block_type))(0, i, block)
                wp.atomic_add(x, mat_id, x_idx_base + i, coeff * y_val)

        else:
            x_idx_base = block_coord[1]
            y_idx_base = block_coord[0]

            for i in range(n_block_cols):
                acc = block_type.dtype(0.0)

                for j in range(n_block_rows):
                    acc += block[j, i] * y[mat_id, y_idx_base + j]

                wp.atomic_add(x, mat_id, x_idx_base + i, acc)

    return block_sparse_transpose_matvec_kernel


@functools.cache
def _make_scale_vector_kernel(space_dim: int):
    """Creates a kernel that scales a vector, taking into account a matrix mask and how the current
    size of a matrix affects the active entries of the vector.

    Args:
        space_dim: Space of the vector in reference to the matrices (0: row space, 1: column space).
    """

    sp_dim = wp.constant(space_dim)

    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def scale_vector_kernel(
        # Matrix data:
        matrix_dims: wp.array2d[wp.int32],
        # Vector block offsets:
        row_start: wp.array[wp.int32],
        col_start: wp.array[wp.int32],
        # Inputs:
        x: wp.array[wp.float32],
        beta: wp.float32,
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, entry_id = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id] or entry_id >= matrix_dims[mat_id, sp_dim]:
            return

        if wp.static(space_dim == 0):
            idx = row_start[mat_id] + entry_id
            x[idx] = beta * x[idx]
        else:
            idx = col_start[mat_id] + entry_id
            x[idx] = beta * x[idx]

    return scale_vector_kernel


@functools.cache
def _make_scale_vector_kernel_2d(space_dim: int):
    """Creates a kernel that scales a vector, taking into account a matrix mask and how the current
    size of a matrix affects the active entries of the vector.

    Args:
        space_dim: Space of the vector in reference to the matrices (0: row space, 1: column space).
    """

    sp_dim = wp.constant(space_dim)

    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def scale_vector_kernel(
        # Matrix data:
        matrix_dims: wp.array2d[wp.int32],
        # Inputs:
        x: wp.array2d[wp.float32],
        beta: wp.float32,
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, entry_id = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id] or entry_id >= matrix_dims[mat_id, sp_dim]:
            return

        x[mat_id, entry_id] = beta * x[mat_id, entry_id]

    return scale_vector_kernel


@functools.cache
def _make_block_sparse_gemv_kernel(dtype, shape, deterministic):
    block_type = BlockDType(dtype, shape)
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options=_sparse_product_options(deterministic, block_shape[0]),
    )
    def block_sparse_gemv_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Vector block offsets:
        row_start: wp.array[wp.int32],
        col_start: wp.array[wp.int32],
        # Vector:
        x: wp.array[block_type.dtype],
        y: wp.array[block_type.dtype],
        # Scaling:
        alpha: block_type.dtype,
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_coord = nzb_coords[global_block_idx]
        block = nzb_values[global_block_idx]

        # Perform block matrix-vector multiplication: z += alpha * A_block @ x_block
        if wp.static(n_block_rows == 1):
            x_idx_base = col_start[mat_id] + block_coord[1]
            acc = block_type.dtype(0.0)

            for j in range(n_block_cols):
                coeff = wp.static(_make_read_block_coeff(block_type))(0, j, block)
                acc += alpha * coeff * x[x_idx_base + j]

            wp.atomic_add(y, row_start[mat_id] + block_coord[0], acc)

        else:
            x_idx_base = col_start[mat_id] + block_coord[1]
            y_idx_base = row_start[mat_id] + block_coord[0]

            for i in range(n_block_rows):
                acc = block_type.dtype(0.0)

                for j in range(n_block_cols):
                    acc += alpha * block[i, j] * x[x_idx_base + j]

                wp.atomic_add(y, y_idx_base + i, acc)

    return block_sparse_gemv_kernel


@functools.cache
def _make_block_sparse_gemv_kernel_2d(dtype, shape, deterministic):
    block_type = BlockDType(dtype, shape)
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options=_sparse_product_options(deterministic, block_shape[0]),
    )
    def block_sparse_gemv_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Vector:
        x: wp.array2d[block_type.dtype],
        y: wp.array2d[block_type.dtype],
        # Scaling:
        alpha: block_type.dtype,
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_coord = nzb_coords[global_block_idx]
        block = nzb_values[global_block_idx]

        # Perform block matrix-vector multiplication: z += alpha * A_block @ x_block
        if wp.static(n_block_rows == 1):
            x_idx_base = block_coord[1]
            acc = block_type.dtype(0.0)

            for j in range(n_block_cols):
                coeff = wp.static(_make_read_block_coeff(block_type))(0, j, block)
                acc += alpha * coeff * x[mat_id, x_idx_base + j]

            wp.atomic_add(y, mat_id, block_coord[0], acc)

        else:
            x_idx_base = block_coord[1]
            y_idx_base = block_coord[0]

            for i in range(n_block_rows):
                acc = block_type.dtype(0.0)

                for j in range(n_block_cols):
                    acc += alpha * block[i, j] * x[mat_id, x_idx_base + j]

                wp.atomic_add(y, mat_id, y_idx_base + i, acc)

    return block_sparse_gemv_kernel


@functools.cache
def _make_block_sparse_transpose_gemv_kernel(block_type: BlockDType):
    # Determine (static) block size for kernel.
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def block_sparse_transpose_gemv_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Vector block offsets:
        row_start: wp.array[wp.int32],
        col_start: wp.array[wp.int32],
        # Vector:
        y: wp.array[block_type.dtype],
        x: wp.array[block_type.dtype],
        # Scaling:
        alpha: block_type.dtype,
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_coord = nzb_coords[global_block_idx]
        block = nzb_values[global_block_idx]

        # Perform block matrix-vector multiplication: z += alpha * A_block^T @ y_block
        if wp.static(n_block_rows == 1):
            x_idx_base = col_start[mat_id] + block_coord[1]
            y_val = y[row_start[mat_id] + block_coord[0]]

            for i in range(n_block_cols):
                coeff = wp.static(_make_read_block_coeff(block_type))(0, i, block)
                wp.atomic_add(x, x_idx_base + i, alpha * coeff * y_val)

        else:
            x_idx_base = col_start[mat_id] + block_coord[1]
            y_idx_base = row_start[mat_id] + block_coord[0]

            for i in range(n_block_cols):
                acc = block_type.dtype(0.0)

                for j in range(n_block_rows):
                    acc += alpha * block[j, i] * y[y_idx_base + j]

                wp.atomic_add(x, x_idx_base + i, acc)

    return block_sparse_transpose_gemv_kernel


@functools.cache
def _make_block_sparse_transpose_gemv_kernel_2d(block_type: BlockDType):
    # Determine (static) block size for kernel.
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def block_sparse_transpose_gemv_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Vector:
        y: wp.array2d[block_type.dtype],
        x: wp.array2d[block_type.dtype],
        # Scaling:
        alpha: block_type.dtype,
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_coord = nzb_coords[global_block_idx]
        block = nzb_values[global_block_idx]

        # Perform block matrix-vector multiplication: z += alpha * A_block^T @ y_block
        if wp.static(n_block_rows == 1):
            x_idx_base = block_coord[1]
            y_val = y[mat_id, block_coord[0]]

            for i in range(n_block_cols):
                coeff = wp.static(_make_read_block_coeff(block_type))(0, i, block)
                wp.atomic_add(x, mat_id, x_idx_base + i, alpha * coeff * y_val)

        else:
            x_idx_base = block_coord[1]
            y_idx_base = block_coord[0]

            for i in range(n_block_cols):
                acc = block_type.dtype(0.0)

                for j in range(n_block_rows):
                    acc += alpha * block[j, i] * y[mat_id, y_idx_base + j]

                wp.atomic_add(x, mat_id, x_idx_base + i, acc)

    return block_sparse_transpose_gemv_kernel


@wp.kernel
def _diag_gemv_kernel(
    x: wp.array[wp.float32],
    y: wp.array[wp.float32],
    D: wp.array[wp.float32],
    active_dims: wp.array[wp.int32],
    world_active: wp.array[wp.bool],
    vio: wp.array[wp.int32],
    alpha: wp.float32,
    beta: wp.float32,
):
    """Computes y[w] = alpha * D[w] * x[w] + beta * y[w] for each world w."""
    world, row = wp.tid()
    assert world < len(active_dims)
    if not world_active[world] or row >= active_dims[world]:
        return

    idx = vio[world] + row
    zero = type(alpha)(0)
    s = y.dtype(0)

    if alpha != zero:
        s += alpha * D[idx] * x[idx]
    if beta != zero:
        s += beta * y[idx]
    y[idx] = s


@wp.kernel
def _dense_gemv_kernel(
    x: wp.array[wp.float32],
    y: wp.array[wp.float32],
    A_storage: wp.array2d[wp.float32],
    active_dims: wp.array[wp.int32],
    world_active: wp.array[wp.bool],
    alpha: wp.float32,
    beta: wp.float32,
    vio: wp.array[wp.int32],
    tile_size: int,
):
    """Computes y[w] = alpha * (A[w] @ x[w]) + beta * y[w] in-place for each world w."""
    world, row, lane = wp.tid()
    A = A_storage[world]
    assert world < len(active_dims)
    dim = active_dims[world]
    if not world_active[world] or row >= dim:
        return

    row_stride = active_dims[world]
    v_offset = vio[world]
    zero = type(alpha)(0)
    s = zero
    if alpha != zero:
        for col in range(lane, dim, tile_size):
            s += A[row * row_stride + col] * x[v_offset + col]
    row_tile = wp.tile_sum(wp.tile(s * alpha))
    if beta != zero:
        row_tile += beta * wp.tile_load(y, shape=1, offset=v_offset + row)
    wp.tile_store(y, row_tile, offset=v_offset + row)


@functools.cache
def _make_block_sparse_ATA_diagonal_kernel_2d(block_type: BlockDType):
    # Determine (static) block size for kernel.
    block_shape = block_type.shape_2d

    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def block_sparse_ATA_diagonal_kernel(
        # Matrix data:
        num_nzb: wp.array[wp.int32],
        nzb_start: wp.array[wp.int32],
        nzb_coords: wp.array2d[wp.int32],
        nzb_values: wp.array[block_type.warp_type],
        # Output:
        diag: wp.array2d[block_type.dtype],
        # Mask:
        matrix_mask: wp.array[wp.bool],
    ):
        """
        For a block sparse matrix (stack) A, computes the diagonal of A^T * A
        """
        mat_id, block_idx = wp.tid()

        # Early exit if the matrix is flagged as inactive.
        if not matrix_mask[mat_id]:
            return

        n_block_rows = wp.static(block_shape[0])
        n_block_cols = wp.static(block_shape[1])

        # Check if block index is valid for this matrix.
        if block_idx >= num_nzb[mat_id]:
            return

        global_block_idx = nzb_start[mat_id] + block_idx
        block_col = nzb_coords[global_block_idx][1]
        block = nzb_values[global_block_idx]

        # Accumulate coefficients contributed by non-zero block
        if wp.static(n_block_rows == 1):
            for j in range(n_block_cols):
                val = wp.static(_make_read_block_coeff(block_type))(0, j, block)
                wp.atomic_add(diag, mat_id, block_col + j, val * val)
        else:
            for j in range(n_block_cols):
                acc = block_type.dtype(0.0)
                for i in range(n_block_rows):
                    val = block[i, j]
                    acc += val * val
                wp.atomic_add(diag, mat_id, block_col + j, acc)

    return block_sparse_ATA_diagonal_kernel


class nzb_type_7(BlockDType(dtype=wp.float32, shape=(7,)).warp_type):
    pass


@wp.kernel
def block_sparse_ATA_diagonal_3_4_blocks_kernel_2d(
    # Matrix data:
    num_nzb: wp.array[wp.int32],
    nzb_start: wp.array[wp.int32],
    nzb_coords: wp.array2d[wp.int32],
    nzb_values: wp.array[nzb_type_7],
    # Output:
    blocks_3: wp.array2d[wp.float32],
    blocks_4: wp.array2d[wp.float32],
    # Mask:
    matrix_mask: wp.array[wp.bool],
):
    """
    For a block sparse matrix (stack) A with 1x7 blocks, computes the blockwise-diagonal of A^T * A,
    with alternating 3x3 and 4x4 blocks
    3x3 and 4x4 blocks are flattened and concatenated in blocks_3 and blocks_4 (to allow atomic_add)
    """
    mat_id, block_idx = wp.tid()

    # Early exit if the matrix is flagged as inactive.
    if not matrix_mask[mat_id]:
        return

    # Check if block index is valid for this matrix.
    if block_idx >= num_nzb[mat_id]:
        return

    global_block_idx = nzb_start[mat_id] + block_idx
    block_col = nzb_coords[global_block_idx][1]
    block = nzb_values[global_block_idx]
    block_col_7 = block_col // 7

    # Accumulate coefficients contributed to 3x3 block
    offset = 9 * block_col_7
    for i in range(3):
        val_i = block[i]
        for j in range(3):
            val_j = block[j]
            wp.atomic_add(blocks_3, mat_id, offset + 3 * i + j, val_i * val_j)

    # Accumulate coefficients contributed to 4x4 block
    offset = 16 * block_col_7
    for i in range(4):
        val_i = block[3 + i]
        for j in range(4):
            val_j = block[3 + j]
            wp.atomic_add(blocks_4, mat_id, offset + 4 * i + j, val_i * val_j)


@functools.cache
def _make_cwise_inverse_kernel_2d(dtype: FloatType):
    @wp.kernel(
        module="unique",
        module_options={
            "deterministic": wp.DeterministicMode.NOT_GUARANTEED,
            "enable_backward": False,
            "default_grid_stride": False,
        },
    )
    def cwise_inverse_kernel(
        # Inputs
        offset: wp.float32,
        x: wp.array2d[dtype],
        dim: wp.array[wp.int32],
        mask: wp.array[wp.bool],
    ):
        """Kernel computing x_i = 1 / (x_i + offset) for an array of scalars x_i"""
        mat_id, coeff_id = wp.tid()

        if mat_id >= mask.shape[0] or not mask[mat_id] or coeff_id >= dim[mat_id]:
            return

        x[mat_id, coeff_id] = dtype(1.0) / (x[mat_id, coeff_id] + dtype(offset))

    return cwise_inverse_kernel


@wp.kernel
def blockwise_inverse_kernel_3_2d(
    # Inputs
    diag_offset: wp.float32,
    blocks: wp.array2d[wp.mat33f],
    dim: wp.array[wp.int32],
    mask: wp.array[wp.bool],
):
    """Kernel computing B_i = (B_i + diag_offset * I)^-1 for an array of 3x3 blocks B_i"""
    mat_id, block_id = wp.tid()

    if mat_id >= mask.shape[0] or not mask[mat_id] or 7 * block_id >= dim[mat_id]:
        return

    block = blocks[mat_id, block_id]
    block[0, 0] += diag_offset
    block[1, 1] += diag_offset
    block[2, 2] += diag_offset
    blocks[mat_id, block_id] = wp.inverse(block)


@wp.kernel
def blockwise_inverse_kernel_4_2d(
    # Inputs
    diag_offset: wp.float32,
    blocks: wp.array2d[wp.mat44f],
    dim: wp.array[wp.int32],
    mask: wp.array[wp.bool],
):
    """Kernel computing B_i = (B_i + diag_offset * I)^-1 for an array of 4x4 blocks B_i"""
    mat_id, block_id = wp.tid()

    if mat_id >= mask.shape[0] or not mask[mat_id] or 7 * block_id >= dim[mat_id]:
        return

    block = blocks[mat_id, block_id]
    block[0, 0] += diag_offset
    block[1, 1] += diag_offset
    block[2, 2] += diag_offset
    block[3, 3] += diag_offset
    blocks[mat_id, block_id] = wp.inverse(block)


@wp.kernel
def _blockwise_diag_3_4_gemv_kernel_2d(
    x: wp.array2d[wp.float32],
    y: wp.array2d[wp.float32],
    blocks_3: wp.array2d[wp.mat33f],
    blocks_4: wp.array2d[wp.mat44f],
    active_dims: wp.array[wp.int32],
    world_active: wp.array[wp.bool],
    alpha: wp.float32,
    beta: wp.float32,
):
    """Computes y[w] = alpha * D[w] * x[w] + beta * y[w] for each world w.
    where D is blockwise-diagonal, alternating 3x3 and 4x4 blocks"""
    world, row_block_id = wp.tid()
    row_id = 7 * row_block_id
    assert world < len(active_dims)
    if not world_active[world] or row_id >= active_dims[world]:
        return

    zero = type(alpha)(0)
    y_3 = wp.vec3f(0.0, 0.0, 0.0)
    y_4 = wp.vec4f(0.0, 0.0, 0.0, 0.0)

    if alpha != zero:
        x_3 = wp.vec3f(x[world, row_id], x[world, row_id + 1], x[world, row_id + 2])
        y_3 += alpha * (blocks_3[world, row_block_id] * x_3)
        x_4 = wp.vec4f(x[world, row_id + 3], x[world, row_id + 4], x[world, row_id + 5], x[world, row_id + 6])
        y_4 = alpha * (blocks_4[world, row_block_id] * x_4)
    if beta != zero:
        y_3 += beta * wp.vec3f(y[world, row_id], y[world, row_id + 1], y[world, row_id + 2])
        y_4 += beta * wp.vec4f(y[world, row_id + 3], y[world, row_id + 4], y[world, row_id + 5], y[world, row_id + 6])

    y[world, row_id] = y_3[0]
    y[world, row_id + 1] = y_3[1]
    y[world, row_id + 2] = y_3[2]
    y[world, row_id + 3] = y_4[0]
    y[world, row_id + 4] = y_4[1]
    y[world, row_id + 5] = y_4[2]
    y[world, row_id + 6] = y_4[3]


##
# Launchers
##


def diag_gemv(
    D: wp.array[wp.float32],
    x: wp.array[wp.float32],
    y: wp.array[wp.float32],
    active_dims: wp.array[wp.int32],
    world_active: wp.array[wp.bool],
    vio: wp.array[wp.int32],
    alpha: float,
    beta: float,
    max_dim: int,
):
    """
    Launch kernel for diagonal matrix gemv: y = alpha * D * x + beta * y

    Args:
        D: Diagonal entries stored as flat 1D array.
        x: Input vectors, flat 1D.
        y: Output vectors, flat 1D, modified in-place.
        active_dims: Active dimension per world.
        world_active: Boolean mask for active worlds.
        vio: Vector index offsets per world.
        alpha: Scalar multiplier for D * x.
        beta: Scalar multiplier for y.
        max_dim: Maximum dimension over all worlds (for launch grid).
    """
    n_worlds = active_dims.shape[0]
    dtype = x.dtype
    wp.launch(
        _diag_gemv_kernel,
        dim=(n_worlds, max_dim),
        inputs=[x, y, D, active_dims, world_active, vio, dtype(alpha), dtype(beta)],
        device=x.device,
    )


def dense_gemv(
    A: wp.array2d[wp.float32],
    x: wp.array[wp.float32],
    y: wp.array[wp.float32],
    active_dims: wp.array[wp.int32],
    world_active: wp.array[wp.bool],
    alpha: float,
    beta: float,
    max_dim: int,
    vio: wp.array[wp.int32],
    block_dim: int = 64,
):
    """
    Launch kernel for dense matrix gemv: y = alpha * A @ x + beta * y

    Args:
        A: Dense matrix blocks stored one per row.
        x: Input vectors, flat 1D.
        y: Output vectors, flat 1D, modified in-place.
        active_dims: Active dimension per world.
        world_active: Boolean mask for active worlds.
        alpha: Scalar multiplier for A * x.
        beta: Scalar multiplier for y.
        max_dim: Maximum dimension over all worlds (for launch grid).
        vio: Vector index offsets per world.
        block_dim: Block dimension for tiled computation.
    """
    n_worlds = active_dims.shape[0]
    dtype = x.dtype
    if not x.device.is_cuda:
        block_dim = 1
    wp.launch(
        _dense_gemv_kernel,
        dim=(n_worlds, max_dim, block_dim),
        inputs=[x, y, A, active_dims, world_active, dtype(alpha), dtype(beta), vio, block_dim],
        device=x.device,
        block_dim=block_dim,
    )


def zero_dense_blocks(
    X: wp.array2d[Any],
    rows: wp.array[Any],
    cols: wp.array[Any],
    max_block_size: int,
):
    """Clear active matrix entries without touching unused capacity or row padding."""
    num_blocks = rows.shape[0]
    if num_blocks == 0 or max_block_size <= 0:
        return
    # Spread a fixed thread budget across blocks in whole warps.
    threads = min(-(-(1 << 22) // num_blocks), max_block_size)
    threads = max(32, -(-threads // 32) * 32)
    wp.launch(
        _zero_dense_blocks,
        dim=(num_blocks, threads),
        inputs=[rows, cols, threads, X],
        device=X.device,
    )


def block_sparse_matvec(
    A: BlockSparseMatrices[wp.float32, wp.int32, Any],
    x: wp.array[wp.float32] | wp.array2d[wp.float32],
    y: wp.array[wp.float32] | wp.array2d[wp.float32],
    matrix_mask: wp.array[wp.bool],
    *,
    deterministic: wp.DeterministicMode = wp.DeterministicMode.NOT_GUARANTEED,
):
    """
    Launch kernel for block-sparse matrix-vector product: y = A * x

    Args:
        A: Sparse matrices.
        x: Stack of input vectors, expects either shape (sum_of_max_cols,) for the 1D flattened
            version; or shape (num_matrices, max_of_max_cols) for the 2D version.
        y: Stack of output vectors, expects either shape (sum_of_max_rows,) for the 1D flattened
            version; or shape (num_matrices, max_of_max_rows) for the 2D version.
        matrix_mask: Per-matrix boolean flag for whether to perform the operation. Blocks of `y`, that
            correspond to matrices for which the mask is `False`, are left unchanged.
        deterministic: Warp reduction mode for the product's floating-point scatter.
    """
    if len(x.shape) == 1:
        wp.launch(
            kernel=_make_masked_zero_kernel_1d(A.nzb_dtype.dtype),
            dim=(A.num_matrices, A.max_of_max_dims[0]),
            inputs=[A.row_start, A.max_rows, matrix_mask, y],
            device=A.device,
        )
        wp.launch(
            kernel=_make_block_sparse_matvec_kernel(A.nzb_dtype.dtype, A.nzb_dtype.shape, deterministic),
            dim=(A.num_matrices, A.max_of_num_nzb),
            inputs=[
                A.num_nzb,
                A.nzb_start,
                A.nzb_coords,
                A.nzb_values,
                A.row_start,
                A.col_start,
                x,
                y,
                matrix_mask,
            ],
            device=A.device,
        )
    else:
        wp.launch(
            kernel=_make_masked_zero_kernel_2d(A.nzb_dtype.dtype),
            dim=(A.num_matrices, A.max_of_max_dims[0]),
            inputs=[matrix_mask, y],
            device=A.device,
        )
        wp.launch(
            kernel=_make_block_sparse_matvec_kernel_2d(A.nzb_dtype.dtype, A.nzb_dtype.shape, deterministic),
            dim=(A.num_matrices, A.max_of_num_nzb),
            inputs=[
                A.num_nzb,
                A.nzb_start,
                A.nzb_coords,
                A.nzb_values,
                x,
                y,
                matrix_mask,
            ],
            device=A.device,
        )


def block_sparse_transpose_matvec(
    A: BlockSparseMatrices[wp.float32, wp.int32, Any],
    y: wp.array[wp.float32] | wp.array2d[wp.float32],
    x: wp.array[wp.float32] | wp.array2d[wp.float32],
    matrix_mask: wp.array[wp.bool],
    *,
    deterministic: wp.DeterministicMode = wp.DeterministicMode.NOT_GUARANTEED,
):
    """
    Launch kernel for block-sparse transpose matrix-vector product: x = A^T * y

    Args:
        A: Sparse matrices.
        y: Stack of input vectors, expects either shape (sum_of_max_rows,) for the 1D flattened
            version; or shape (num_matrices, max_of_max_rows) for the 2D version.
        x: Stack of output vectors, expects either shape (sum_of_max_cols,) for the 1D flattened
            version; or shape (num_matrices, max_of_max_cols) for the 2D version.
        matrix_mask: Per-matrix boolean flag for whether to perform the operation. Blocks of `x`, that
            correspond to matrices for which the mask is `False`, are left unchanged.
        deterministic: Warp reduction mode for the product's floating-point scatter.
    """
    if len(x.shape) == 1:
        wp.launch(
            kernel=_make_masked_zero_kernel_1d(A.nzb_dtype.dtype),
            dim=(A.num_matrices, A.max_of_max_dims[1]),
            inputs=[A.col_start, A.max_cols, matrix_mask, x],
            device=A.device,
        )
        wp.launch(
            kernel=_make_block_sparse_transpose_matvec_kernel(A.nzb_dtype.dtype, A.nzb_dtype.shape, deterministic),
            dim=(A.num_matrices, A.max_of_num_nzb),
            inputs=[
                A.num_nzb,
                A.nzb_start,
                A.nzb_coords,
                A.nzb_values,
                A.row_start,
                A.col_start,
                y,
                x,
                matrix_mask,
            ],
            device=A.device,
        )
    else:
        wp.launch(
            kernel=_make_masked_zero_kernel_2d(A.nzb_dtype.dtype),
            dim=(A.num_matrices, A.max_of_max_dims[1]),
            inputs=[matrix_mask, x],
            device=A.device,
        )
        wp.launch(
            kernel=_make_block_sparse_transpose_matvec_kernel_2d(A.nzb_dtype.dtype, A.nzb_dtype.shape, deterministic),
            dim=(A.num_matrices, A.max_of_num_nzb),
            inputs=[
                A.num_nzb,
                A.nzb_start,
                A.nzb_coords,
                A.nzb_values,
                y,
                x,
                matrix_mask,
            ],
            device=A.device,
        )


def block_sparse_gemv(
    A: BlockSparseMatrices[wp.float32, wp.int32, Any],
    x: wp.array[wp.float32] | wp.array2d[wp.float32],
    y: wp.array[wp.float32] | wp.array2d[wp.float32],
    alpha: wp.float32,
    beta: wp.float32,
    matrix_mask: wp.array[wp.bool],
    *,
    deterministic: wp.DeterministicMode = wp.DeterministicMode.NOT_GUARANTEED,
):
    """
    Launch kernel for generalized block-sparse matrix-vector product: y = alpha * (A * x) + beta * y

    Args:
        A: Sparse matrices.
        x: Stack of input vectors, expects either shape (sum_of_max_cols,) for the 1D flattened
            version; or shape (num_matrices, max_of_max_cols) for the 2D version.
        y: Stack of input-output vectors, expects either shape (sum_of_max_rows,) for the 1D
            flattened version; or shape (num_matrices, max_of_max_rows) for the 2D version.
        alpha: Input scaling for matrix-vector multiplication.
        beta: Input scaling for linear offset.
        matrix_mask: Boolean mask vector; matrices set to `False` are skipped.
        deterministic: Warp reduction mode for the product's floating-point scatter.
    """
    if len(x.shape) == 1:
        # Compute y <= beta * y
        wp.launch(
            kernel=_make_scale_vector_kernel(0),
            dim=(A.num_matrices, A.max_of_max_dims[0]),
            inputs=[A.dims, A.row_start, A.col_start, y, beta, matrix_mask],
            device=A.device,
        )

        # Compute y += alpha * A @ x
        wp.launch(
            kernel=_make_block_sparse_gemv_kernel(A.nzb_dtype.dtype, A.nzb_dtype.shape, deterministic),
            dim=(A.num_matrices, A.max_of_num_nzb),
            inputs=[
                A.num_nzb,
                A.nzb_start,
                A.nzb_coords,
                A.nzb_values,
                A.row_start,
                A.col_start,
                x,
                y,
                alpha,
                matrix_mask,
            ],
            device=A.device,
        )
    else:
        # Compute y <= beta * y
        wp.launch(
            kernel=_make_scale_vector_kernel_2d(0),
            dim=(A.num_matrices, A.max_of_max_dims[0]),
            inputs=[A.dims, y, beta, matrix_mask],
            device=A.device,
        )

        # Compute y += alpha * A @ x
        wp.launch(
            kernel=_make_block_sparse_gemv_kernel_2d(A.nzb_dtype.dtype, A.nzb_dtype.shape, deterministic),
            dim=(A.num_matrices, A.max_of_num_nzb),
            inputs=[
                A.num_nzb,
                A.nzb_start,
                A.nzb_coords,
                A.nzb_values,
                x,
                y,
                alpha,
                matrix_mask,
            ],
            device=A.device,
        )


def block_sparse_transpose_gemv(
    A: BlockSparseMatrices[wp.float32, wp.int32, Any],
    y: wp.array[wp.float32] | wp.array2d[wp.float32],
    x: wp.array[wp.float32] | wp.array2d[wp.float32],
    alpha: wp.float32,
    beta: wp.float32,
    matrix_mask: wp.array[wp.bool],
):
    """
    Launch kernel for generalized block-sparse transpose matrix-vector product: x = alpha * (A^T * y) + beta * x

    Args:
        A: Sparse matrices.
        y: Stack of input vectors, expects either shape (sum_of_max_rows,) for the 1D flattened
            version; or shape (num_matrices, max_of_max_rows) for the 2D version.
        x: Stack of input-output vectors, expects either shape (sum_of_max_cols,) for the 1D
            flattened version; or shape (num_matrices, max_of_max_cols) for the 2D version.
        alpha: Input scaling for matrix-vector multiplication.
        beta: Input scaling for linear offset.
        matrix_mask: Boolean mask vector; matrices set to `False` are skipped.
    """
    if len(x.shape) == 1:
        # Compute x <= beta * x
        wp.launch(
            kernel=_make_scale_vector_kernel(1),
            dim=(A.num_matrices, A.max_of_max_dims[1]),
            inputs=[A.dims, A.row_start, A.col_start, x, beta, matrix_mask],
            device=A.device,
        )

        # Compute y += alpha * A^T @ y
        wp.launch(
            kernel=_make_block_sparse_transpose_gemv_kernel(A.nzb_dtype),
            dim=(A.num_matrices, A.max_of_num_nzb),
            inputs=[
                A.num_nzb,
                A.nzb_start,
                A.nzb_coords,
                A.nzb_values,
                A.row_start,
                A.col_start,
                y,
                x,
                alpha,
                matrix_mask,
            ],
            device=A.device,
        )
    else:
        # Compute x <= beta * x
        wp.launch(
            kernel=_make_scale_vector_kernel_2d(1),
            dim=(A.num_matrices, A.max_of_max_dims[1]),
            inputs=[A.dims, x, beta, matrix_mask],
            device=A.device,
        )

        # Compute x += alpha * A^T @ y
        wp.launch(
            kernel=_make_block_sparse_transpose_gemv_kernel_2d(A.nzb_dtype),
            dim=(A.num_matrices, A.max_of_num_nzb),
            inputs=[
                A.num_nzb,
                A.nzb_start,
                A.nzb_coords,
                A.nzb_values,
                y,
                x,
                alpha,
                matrix_mask,
            ],
            device=A.device,
        )


def block_sparse_ATA_inv_diagonal_2d(
    A: BlockSparseMatrices[wp.float32, wp.int32, Any],
    inv_diag: wp.array2d[wp.float32],
    matrix_mask: wp.array[wp.bool],
    diag_offset: wp.float32 = 0.0,
):
    """
    Function computing the inverse of the diagonal of A^T * A + diag_offset * I, given sparse matrix (stack) A.

    Args:
        A: Sparse matrices.
        inv_diag: Stack of output vectors, expects shape (num_matrices, max_of_max_cols).
        matrix_mask: Boolean mask vector; matrices set to `False` are skipped.
        diag_offset: Scalar diagonal offset added to A^T * A (defaults to zero).
    """
    wp.launch(
        kernel=_make_masked_zero_kernel_2d(A.nzb_dtype.dtype),
        dim=(A.num_matrices, A.max_of_max_dims[1]),
        inputs=[matrix_mask, inv_diag],
        device=A.device,
    )
    wp.launch(
        kernel=_make_block_sparse_ATA_diagonal_kernel_2d(A.nzb_dtype),
        dim=(A.num_matrices, A.max_of_num_nzb),
        inputs=[
            A.num_nzb,
            A.nzb_start,
            A.nzb_coords,
            A.nzb_values,
            inv_diag,
            matrix_mask,
        ],
        device=A.device,
    )
    wp.launch(
        kernel=_make_cwise_inverse_kernel_2d(A.nzb_dtype.dtype),
        dim=(A.num_matrices, A.max_of_max_dims[1]),
        inputs=[
            diag_offset,
            inv_diag,
            A.num_cols,
            matrix_mask,
        ],
        device=A.device,
    )


def block_sparse_ATA_blockwise_3_4_inv_diagonal_2d(
    A: BlockSparseMatrices[wp.float32, wp.int32, vec7f],
    inv_blocks_3: wp.array2d[wp.mat33f],
    inv_blocks_4: wp.array2d[wp.mat44f],
    matrix_mask: wp.array[wp.bool],
    diag_offset: wp.float32 = 0.0,
):
    """
    Function computing the blockwise inverse of the diagonal of A^T * A + diag_offset * I given sparse matrix (stack) A,
    with alternating 3x3 and 4x4 blocks
    A must have block size 1x7

    Args:
        A: Sparse matrices.
        inv_blocks_3: Stack of vectors of 3x3 blocks, expects shape (num_matrices, max_of_max_cols / 7).
        inv_blocks_4: Stack of vectors of 4x4 blocks, expects shape (num_matrices, max_of_max_cols / 7).
        matrix_mask: Boolean mask vector; matrices set to `False` are skipped.
        diag_offset: Scalar diagonal offset added to A^T * A (defaults to zero).
    """
    wp.launch(
        _make_masked_zero_kernel_2d(wp.mat33f),
        dim=(A.num_matrices, A.max_of_max_dims[1] // 7),
        inputs=[matrix_mask, inv_blocks_3],
        device=A.device,
    )
    wp.launch(
        _make_masked_zero_kernel_2d(wp.mat44f),
        dim=(A.num_matrices, A.max_of_max_dims[1] // 7),
        inputs=[matrix_mask, inv_blocks_4],
        device=A.device,
    )
    inv_blocks_3_flat = wp.array(
        dtype=wp.float32,
        ptr=inv_blocks_3.ptr,
        shape=(A.num_matrices, 9 * inv_blocks_3.shape[1]),
        copy=False,
        device=A.device,
    )
    inv_blocks_4_flat = wp.array(
        dtype=wp.float32,
        ptr=inv_blocks_4.ptr,
        shape=(A.num_matrices, 16 * inv_blocks_3.shape[1]),
        copy=False,
        device=A.device,
    )
    wp.launch(
        kernel=block_sparse_ATA_diagonal_3_4_blocks_kernel_2d,
        dim=(A.num_matrices, A.max_of_num_nzb),
        inputs=[
            A.num_nzb,
            A.nzb_start,
            A.nzb_coords,
            A.nzb_values,
            inv_blocks_3_flat,
            inv_blocks_4_flat,
            matrix_mask,
        ],
        device=A.device,
    )
    wp.launch(
        kernel=blockwise_inverse_kernel_3_2d,
        dim=inv_blocks_3.shape,
        inputs=[
            diag_offset,
            inv_blocks_3,
            A.num_cols,
            matrix_mask,
        ],
        device=A.device,
    )
    wp.launch(
        kernel=blockwise_inverse_kernel_4_2d,
        dim=inv_blocks_4.shape,
        inputs=[
            diag_offset,
            inv_blocks_4,
            A.num_cols,
            matrix_mask,
        ],
        device=A.device,
    )


def get_blockwise_diag_3_4_gemv_2d(
    blocks_3: wp.array2d[wp.mat33f],
    blocks_4: wp.array2d[wp.mat44f],
    active_dims: wp.array[wp.int32],
):
    def gemv(
        x: wp.array2d[wp.float32],
        y: wp.array2d[wp.float32],
        world_active: wp.array[wp.bool],
        alpha: wp.float32,
        beta: wp.float32,
    ):
        wp.launch(
            _blockwise_diag_3_4_gemv_kernel_2d,
            dim=blocks_3.shape,
            inputs=[
                x,
                y,
                blocks_3,
                blocks_4,
                active_dims,
                world_active,
                alpha,
                beta,
            ],
            device=blocks_3.device,
        )

    return gemv
