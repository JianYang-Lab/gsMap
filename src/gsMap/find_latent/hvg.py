"""Analytic Pearson-residual gene variances without copies of the count matrix.

Same arithmetic and accumulation order as Scanpy's
``experimental.pp.highly_variable_genes(flavor="pearson_residuals")``, which holds
the counts in several CSR/CSC copies and evaluates one gene at a time.
"""

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
import scipy.sparse as sp
from numba import get_num_threads, njit, prange


@dataclass(frozen=True)
class CountBlock:
    """Canonical CSR rows with the narrowest lossless index and value types."""

    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    dtype: np.dtype
    n_genes: int

    @classmethod
    def from_csr(cls, block: sp.csr_matrix) -> "CountBlock":
        indices, data = block.indices, block.data
        if block.shape[1] <= 1 << 16:
            indices = indices.astype(np.uint16)
        if data.size and 0 <= data.min() and data.max() < 1 << 16:
            narrow = data.astype(np.uint16)
            if np.array_equal(narrow, data):
                data = narrow
        return cls(block.indptr, indices, data, block.dtype, block.shape[1])

    def drop_empty_rows(self) -> "CountBlock":
        return replace(self, indptr=np.unique(self.indptr))

    def to_csr(self) -> sp.csr_matrix:
        return sp.csr_matrix(
            (self.data.astype(self.dtype), self.indices.astype(np.int32), self.indptr),
            shape=(self.indptr.size - 1, self.n_genes),
        )


@njit(cache=True)
def _add_totals(indptr, indices, data, gene_sums, cell_sums):
    for cell in range(cell_sums.size):
        total = 0.0
        for entry in range(indptr[cell], indptr[cell + 1]):
            value = np.float64(data[entry])
            gene_sums[indices[entry]] += value
            total += value
        cell_sums[cell] = total


@njit(cache=True, error_model="numpy")
def _add_residuals(values, cell_sum, gene_sums, total, clip, theta, means, out):
    """Add one cell's clipped residuals, or squared deviations if ``means`` is given."""
    for gene in range(out.size):
        mu = gene_sums[gene] * cell_sum / total
        residual = (values[gene] - mu) / sqrt(mu + mu * mu / theta)
        residual = min(max(residual, -clip), clip)
        if means is not None:
            residual -= means[gene]
            residual *= residual
        out[gene] += residual


@njit(parallel=True, cache=True)
def _accumulate_residuals(
    parts, indptr, indices, data, cell_sums, gene_sums, total, clip, theta, means, out
):
    """Accumulate cells in order while each of ``parts`` tasks owns a range of genes."""
    n_genes = gene_sums.size
    for part in prange(parts):
        first, stop = part * n_genes // parts, (part + 1) * n_genes // parts
        values = np.zeros(stop - first)
        for cell in range(cell_sums.size):
            row = indices[indptr[cell] : indptr[cell + 1]]
            left = indptr[cell] + np.searchsorted(row, first)
            right = indptr[cell] + np.searchsorted(row, stop)
            for entry in range(left, right):
                values[indices[entry] - first] = data[entry]
            _add_residuals(
                values,
                cell_sums[cell],
                gene_sums[first:stop],
                total,
                clip,
                theta,
                None if means is None else means[first:stop],
                out[first:stop],
            )
            for entry in range(left, right):
                values[indices[entry] - first] = 0


def pearson_residual_variances(
    blocks: list[CountBlock], gene_order: np.ndarray, theta: float = 100.0
) -> np.ndarray:
    """Return the residual variance of each gene over all cells.

    Parameters
    ----------
    blocks
        Consecutive cells. Every cell must have a positive total.
    gene_order
        Expressed genes in the order whose totals define the grand total.
    theta
        Negative binomial overdispersion.

    Returns
    -------
    np.ndarray
        Variance per gene in stored gene order; zero for genes not in ``gene_order``.
    """
    n_genes = blocks[0].n_genes
    n_cells = sum(block.indptr.size - 1 for block in blocks)
    # Totals keep the type of a SciPy sum because it defines the rounding of mu.
    sum_dtype = sp.csr_matrix((1, 1), dtype=blocks[0].dtype).sum(axis=0).dtype
    gene_sums = np.zeros(n_genes, dtype=np.float64)
    cell_sums = []
    for block in blocks:
        sums = np.empty(block.indptr.size - 1)
        _add_totals(block.indptr, block.indices, block.data, gene_sums, sums)
        cell_sums.append(sums.astype(sum_dtype))
    gene_sums = gene_sums.astype(sum_dtype)
    total = np.float64(np.sum(gene_sums[gene_order]))

    def accumulate(means):
        out = np.zeros(n_genes)
        for block, sums in zip(blocks, cell_sums, strict=True):
            _accumulate_residuals(
                min(get_num_threads(), n_genes),
                block.indptr,
                block.indices,
                block.data,
                sums,
                gene_sums,
                total,
                np.sqrt(n_cells),
                theta,
                means,
                out,
            )
        return out / n_cells

    variances = accumulate(accumulate(None))
    result = np.zeros(n_genes)
    result[gene_order] = variances[gene_order]
    return result
