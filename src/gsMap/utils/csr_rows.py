"""Row-block operations on CSR matrices without intermediate copies."""

import numpy as np
import scipy.sparse as sp
from numba import njit, prange


@njit(parallel=True, cache=True, nogil=True)
def _count_selected(indptr, indices, lookup, counts):
    for row in prange(counts.size):
        count = 0
        for entry in range(indptr[row], indptr[row + 1]):
            count += lookup[indices[entry]] >= 0
        counts[row] = count


@njit(parallel=True, cache=True, nogil=True)
def _fill_selected(indptr, indices, data, lookup, out_indptr, out_indices, out_data):
    for row in prange(indptr.size - 1):
        position = out_indptr[row]
        for entry in range(indptr[row], indptr[row + 1]):
            column = lookup[indices[entry]]
            if column >= 0:
                out_indices[position] = column
                out_data[position] = data[entry]
                position += 1


@njit(parallel=True, cache=True, nogil=True)
def _scatter_rows(targets, indptr, indices, data, out_indptr, out_indices, out_data):
    for row in prange(targets.size):
        start, stop = indptr[row], indptr[row + 1]
        position = out_indptr[targets[row]]
        out_indices[position : position + stop - start] = indices[start:stop]
        out_data[position : position + stop - start] = data[start:stop]


def read_csr_rows(matrix, rows: np.ndarray, span_rows: int = 8192) -> sp.csr_matrix:
    """Read sorted distinct rows of a sparse or HDF5 matrix.

    Rows are read as contiguous ranges of at most ``span_rows``, not one HDF5
    read per row, and the unwanted rows of a range are dropped.
    """
    spans = (rows - rows[0]) // span_rows
    parts = []
    for segment in np.split(rows, np.flatnonzero(np.diff(spans)) + 1):
        start, stop = int(segment[0]), int(segment[-1]) + 1
        if 32 * len(segment) < stop - start:
            parts.append(sp.csr_matrix(matrix[segment]))
            continue
        part = sp.csr_matrix(matrix[start:stop])
        parts.append(part if len(segment) == stop - start else part[segment - start])
    return parts[0] if len(parts) == 1 else sp.vstack(parts, format="csr")


def select_columns(matrix: sp.csr_matrix, columns: np.ndarray) -> sp.csr_matrix:
    """Return ``matrix[:, columns]`` for distinct columns, with sorted row indices."""
    columns = np.asarray(columns)
    if np.array_equal(columns, np.arange(matrix.shape[1])):
        return matrix
    lookup = np.full(matrix.shape[1], -1, dtype=np.int32)
    lookup[columns] = np.arange(len(columns), dtype=np.int32)
    indptr = np.zeros(matrix.shape[0] + 1, dtype=np.int64)
    _count_selected(matrix.indptr, matrix.indices, lookup, indptr[1:])
    np.cumsum(indptr, out=indptr)
    indices = np.empty(indptr[-1], dtype=np.int32)
    data = np.empty(indptr[-1], dtype=matrix.dtype)
    _fill_selected(matrix.indptr, matrix.indices, matrix.data, lookup, indptr, indices, data)
    result = sp.csr_matrix((data, indices, indptr), shape=(matrix.shape[0], len(columns)))
    if not matrix.has_sorted_indices or np.any(np.diff(columns) < 0):
        result.sort_indices()
    return result


def stack_rows(blocks: list[sp.csr_matrix], targets: np.ndarray | None = None) -> sp.csr_matrix:
    """Stack CSR blocks while releasing them; ``blocks`` is empty afterwards.

    ``targets`` optionally gives the output position of every stacked input row.
    """
    n_rows = sum(block.shape[0] for block in blocks)
    n_columns = blocks[0].shape[1]
    if targets is None:
        targets = np.arange(n_rows)
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    indptr[1:][targets] = np.concatenate([np.diff(block.indptr) for block in blocks])
    np.cumsum(indptr, out=indptr)
    indices = np.empty(indptr[-1], dtype=np.int32)
    data = np.empty(indptr[-1], dtype=np.result_type(*(block.dtype for block in blocks)))
    stop = n_rows
    while blocks:
        block = blocks.pop()
        start = stop - block.shape[0]
        _scatter_rows(
            targets[start:stop], block.indptr, block.indices, block.data, indptr, indices, data
        )
        stop = start
    return sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_columns))
