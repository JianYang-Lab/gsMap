"""Bounded expression statistics independent of any gsMap pipeline stage."""

import h5py
import numpy as np
import scipy.sparse as sp
from anndata.io import read_elem, sparse_dataset


def validate_expression_values(values, *, allow_negative=False):
    """Validate before combining duplicates so a negative/invalid entry cannot disappear."""
    if not np.isfinite(values).all():
        raise ValueError("Expression QC requires finite expression values")
    if not allow_negative and (values < 0).any():
        raise ValueError("Expression QC requires finite, nonnegative expression values")


def canonical_expression_block(matrix, *, allow_negative=False, copy=True):
    """Canonicalize finite expression without counting sparse storage entries.

    ``copy=False`` may modify a matrix that the caller owns.
    """
    block = sp.csr_matrix(matrix, copy=copy)
    validate_expression_values(block.data, allow_negative=allow_negative)
    block.sum_duplicates()
    block.eliminate_zeros()
    if not np.isfinite(block.data).all():
        raise ValueError("Expression QC overflow while combining duplicate entries")
    return block


def expression_row_metrics(matrix, *, chunk_rows=8192, allow_negative=False):
    """Return distinct nonzero feature counts and row sums with bounded reads.

    With the default nonnegative contract, these are positive-gene counts and
    count totals. Signed noncounts can opt in; their sums are not UMI depth.
    """
    if chunk_rows < 1:
        raise ValueError("QC chunk_rows must be positive")
    n_genes = np.empty(matrix.shape[0], dtype=np.int32)
    totals = np.empty(matrix.shape[0], dtype=np.float64)
    for start in range(0, matrix.shape[0], chunk_rows):
        stop = min(start + chunk_rows, matrix.shape[0])
        block = canonical_expression_block(matrix[start:stop], allow_negative=allow_negative)
        n_genes[start:stop] = np.diff(block.indptr)
        totals[start:stop] = np.asarray(block.sum(axis=1, dtype=np.float64)).ravel()
    return n_genes, totals


def h5_expression_row_metrics(node, *, chunk_rows=8192, allow_negative=False):
    """Read the caller-selected X/layer, without requiring find_latent metadata."""
    if isinstance(node, h5py.Dataset):
        matrix = node
    elif node.attrs.get("encoding-type") == "csr_matrix":
        matrix = sparse_dataset(node)
    else:
        # Convert CSC once instead of repeatedly scanning all columns per row block.
        matrix = read_elem(node).tocsr()
    return expression_row_metrics(matrix, chunk_rows=chunk_rows, allow_negative=allow_negative)
