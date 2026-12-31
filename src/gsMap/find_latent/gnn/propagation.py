"""K-hop feature propagation that keeps only a moving window of dense rows.

``GCN`` materializes every hop for every node. Its result for one node depends
only on that node's K-hop neighborhood, so output rows are produced in blocks and
a hop row is dropped after its last consumer. Accumulation order and float32
fused multiply-adds match the sparse-dense product used by ``GCN``.
"""

import logging
from collections.abc import Iterator

import numpy as np
import scipy.sparse as sp
import torch
from numba import njit, prange

from .gcn import SpatialGraph, normalized_adjacency

logger = logging.getLogger(__name__)

BLOCK_ROWS = 4096
_NEVER = np.iinfo(np.int32).max


def spatial_processing_order(coords: np.ndarray) -> np.ndarray:
    """Sort rows along the longest axis so that graph neighbors are processed together."""
    axis = int(np.argmax(np.ptp(coords, axis=0)))
    return np.argsort(coords[:, axis], kind="stable")


@njit(cache=True)
def _source_lifetimes(indptr, indices, consumer_block, first, last):
    for row in range(consumer_block.size):
        block = consumer_block[row]
        if block == _NEVER:
            continue
        for edge in range(indptr[row], indptr[row + 1]):
            source = indices[edge]
            first[source] = min(first[source], block)
            last[source] = max(last[source], block)


@njit(parallel=True, cache=True, fastmath={"contract"})
def _propagate_sparse(
    rows, slots, indptr, indices, weights, x_indptr, x_indices, x_data, out, offset, width
):
    for i in prange(rows.size):
        target = out[slots[i]]
        target[offset : offset + width] = 0
        for edge in range(indptr[rows[i]], indptr[rows[i] + 1]):
            weight = weights[edge]
            source = indices[edge]
            for entry in range(x_indptr[source], x_indptr[source + 1]):
                target[offset + x_indices[entry]] += weight * x_data[entry]


@njit(parallel=True, cache=True, fastmath={"contract"})
def _propagate_dense(
    rows, slots, indptr, indices, weights, source_slots, sources, out, offset, width
):
    for i in prange(rows.size):
        target = out[slots[i]]
        target[offset : offset + width] = 0
        for edge in range(indptr[rows[i]], indptr[rows[i] + 1]):
            weight = weights[edge]
            source = sources[source_slots[indices[edge]]]
            for gene in range(width):
                target[offset + gene] += weight * source[gene]


@njit(parallel=True, cache=True)
def _copy_rows(source_rows, sources, out, offset):
    for i in prange(source_rows.size):
        source = sources[source_rows[i]]
        for gene in range(source.size):
            out[i, offset + gene] = source[gene]


class _HopWindow:
    """Dense rows of one hop between their first and last use."""

    def __init__(self, first, last, n_blocks, width):
        self.computed = _group_by_block(first, n_blocks)
        self.released = _group_by_block(np.where(first == _NEVER, _NEVER, last), n_blocks)
        live = np.cumsum([len(rows) for rows in self.computed])
        live[1:] -= np.cumsum([len(rows) for rows in self.released])[:-1]
        self.capacity = int(live.max(initial=0))
        self.values = np.empty((self.capacity, width), dtype=np.float32)
        self.slots = np.full(first.size, -1, dtype=np.int32)
        self._free = np.arange(self.capacity - 1, -1, -1, dtype=np.int32)
        self._n_free = self.capacity

    def acquire(self, block):
        rows = self.computed[block]
        slots = self._free[self._n_free - len(rows) : self._n_free].copy()
        self._n_free -= len(rows)
        self.slots[rows] = slots
        return rows, slots

    def release(self, block):
        rows = self.released[block]
        self._free[self._n_free : self._n_free + len(rows)] = self.slots[rows]
        self._n_free += len(rows)


def _group_by_block(block_of_row, n_blocks):
    order = np.argsort(block_of_row, kind="stable")
    bounds = np.searchsorted(block_of_row[order], np.arange(n_blocks + 1))
    return [order[start:stop] for start, stop in zip(bounds[:-1], bounds[1:], strict=True)]


def iter_propagated_blocks(
    expression: sp.csr_matrix,
    graph: SpatialGraph | None,
    depth: int,
    rows: np.ndarray,
    block_rows: int = BLOCK_ROWS,
) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor]]:
    """Yield expression and concatenated hops for consecutive blocks of ``rows``.

    Parameters
    ----------
    expression
        Expression of every graph node, without duplicate entries.
    graph
        Spatial graph over the same nodes, or ``None`` to repeat the expression.
    depth
        Number of propagation steps K.
    rows
        Output nodes, each at most once, in processing order. Memory is lowest
        when neighbors are close together in this order.
    block_rows
        Output rows per block.

    Yields
    ------
    tuple
        Slice into ``rows`` and two float32 tensors with shapes ``(n, genes)``
        and ``(n, depth * genes)``. Both are overwritten by the next block.
    """
    rows = np.asarray(rows, dtype=np.int64)
    n_nodes, width = expression.shape
    expression = sp.csr_matrix(expression, dtype=np.float32)
    n_blocks = -(-len(rows) // block_rows)
    # Torch storage is 64-byte aligned, so encoder batches stay reproducible.
    dense = torch.empty((min(block_rows, len(rows)), width), dtype=torch.float32)
    propagated = torch.empty((len(dense), depth * width), dtype=torch.float32)
    output = propagated.numpy()

    windows = [None] * (depth + 1)
    if graph is not None:
        adjacency = normalized_adjacency(graph, n_nodes)
        links = adjacency.indptr, adjacency.indices, adjacency.data
        output_block = np.full(n_nodes, _NEVER, dtype=np.int32)
        output_block[rows] = np.arange(len(rows)) // block_rows
        consumer_block = output_block
        for hop in range(depth - 1, 0, -1):
            first = output_block.copy()
            last = np.where(output_block == _NEVER, -1, output_block).astype(np.int32)
            _source_lifetimes(*links[:2], consumer_block, first, last)
            windows[hop] = _HopWindow(first, last, n_blocks, width)
            consumer_block = first
        logger.debug(
            "Propagation of %d rows keeps at most %s of %d dense rows per hop",
            len(rows),
            [window.capacity for window in windows[1:depth]],
            n_nodes,
        )

    for block in range(n_blocks):
        selection = slice(block * block_rows, min((block + 1) * block_rows, len(rows)))
        focal = rows[selection]
        size = len(focal)
        focal_expression = expression[focal]
        focal_expression.toarray(out=dense.numpy()[:size])
        for hop in range(1, depth + 1):
            offset = (hop - 1) * width
            if graph is None:
                propagated[:size, offset : offset + width] = dense[:size]
                continue
            if hop < depth:
                nodes, slots = windows[hop].acquire(block)
                target, target_offset = windows[hop].values, 0
            else:
                nodes, slots = focal, np.arange(size, dtype=np.int32)
                target, target_offset = output, offset
            if hop == 1:
                _propagate_sparse(
                    nodes,
                    slots,
                    *links,
                    expression.indptr,
                    expression.indices,
                    expression.data,
                    target,
                    target_offset,
                    width,
                )
            else:
                previous = windows[hop - 1]
                _propagate_dense(
                    nodes,
                    slots,
                    *links,
                    previous.slots,
                    previous.values,
                    target,
                    target_offset,
                    width,
                )
            if hop < depth:
                _copy_rows(windows[hop].slots[focal], target, output, offset)
        for window in windows:
            if window is not None:
                window.release(block)
        yield selection, dense[:size], propagated[:size]
