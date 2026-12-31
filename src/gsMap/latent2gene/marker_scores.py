"""
Marker score calculation using homogeneous neighbors
Implements weighted geometric mean calculation in log space with JAX acceleration
"""

import json
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import anndata as ad
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import jit

# Progress bar imports
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from gsMap.config import DatasetType, MarkerScoreCrossSliceStrategy
from gsMap.utils.logging_config import is_interactive_output
from gsMap.utils.matrix_io import MatrixRowReader, plan_row_read_tasks

from .connectivity import ConnectivityMatrixBuilder
from .marker_layout import (
    MARKER_SCORE_LAYOUT_VERSION,
    SequentialMarkerRowWriter,
    marker_publish_hook,
)
from .memmap_io import (
    MemMapDense,
    ParallelMarkerScoreWriter,
    set_memmap_advice,
)
from .rank_layout import load_rank_rows
from .row_ordering_jax import optimize_row_order_jax, optimize_spatial_row_order
from .window_cache import (
    AdjacentRankWindowIndex,
    OrderedRows,
    RankWindow,
    RankWindowMapping,
    independent_rank_window_mapping,
    plan_rank_windows,
)

# Marker scores are persisted as float16. Saturate the transformed result before
# that cast so strongly enriched genes remain finite instead of becoming +inf.
_FLOAT16_MARKER_SCORE_MAX = float(np.finfo(np.float16).max)
_MIB = 1024**2
_MARKER_BATCH_SIZE_CHOICES = (10, 25, 50, 100, 200)
_MAX_CELL_TYPE_RANK_CACHE_BYTES = 2 * 1024**3
_CELL_TYPE_CACHE_READ_CHUNK_ROWS = 500
_RANK_WINDOW_UPDATE_BUCKET_ROWS = 4096
_MAX_SINGLE_WINDOW_PADDING_BYTES = 32 * _MIB
_MAX_FLAT_GPU_PADDING_BYTES = 128 * _MIB
_MIN_V100_STREAM_CELLS = 32_768
_EMBEDDING_BLOCK_ROWS = 65_536
_TARGET_CACHED_BATCH_BYTES = 128 * _MIB
_TARGET_A100_CACHED_BATCH_BYTES = 512 * _MIB
_TARGET_V100_HIERARCHICAL_BYTES = 320 * _MIB
# Float32 log ranks at or above 8 are integral multiples of 2**-20.
_LOG_RANK_SCALE = 1 << 20


logger = logging.getLogger(__name__)


def _automatic_cached_marker_batch_size(
    genes: int,
    rank_dtype: np.dtype,
    neighbors_per_cell: int,
    device_kind: str,
    *,
    hierarchical: bool = False,
) -> int:
    """Select a fixed-shape cached batch from measured device throughput."""
    if genes < 1 or neighbors_per_cell < 1:
        raise ValueError("Gene and neighbor counts must be positive")
    target_bytes = (
        _TARGET_A100_CACHED_BATCH_BYTES
        if "a100" in device_kind.casefold()
        else _TARGET_CACHED_BATCH_BYTES
    )
    bytes_per_cell = genes * np.dtype(rank_dtype).itemsize * neighbors_per_cell
    unconstrained = target_bytes // max(1, int(bytes_per_cell))
    # On V100, wide 3D gathers benefit from amortizing launches over 25
    # focal cells. Do not increase the batch for narrow panels or other GPUs.
    if hierarchical and "v100" in device_kind.casefold():
        unconstrained = max(
            unconstrained, min(25, _TARGET_V100_HIERARCHICAL_BYTES // bytes_per_cell)
        )
    eligible = [size for size in _MARKER_BATCH_SIZE_CHOICES if size <= unconstrained]
    return eligible[-1] if eligible else _MARKER_BATCH_SIZE_CHOICES[0]


def _single_window_cache_rows(rows: int, capacity: int, row_bytes: int, *, flat_gpu: bool) -> int:
    """Group similar cache shapes without reading padding from the rank file."""
    # Flat GPU runs often have many annotations with distinct shapes. Reusing
    # a compiled gather is cheaper than compiling each one. Do not round small
    # groups up to 4096 rows or exceed the configured cache or padding budget.
    if flat_gpu and rows > 2048:
        bucket = min(4096, _MAX_FLAT_GPU_PADDING_BYTES // row_bytes)
    else:
        bucket = min(1024, _MAX_SINGLE_WINDOW_PADDING_BYTES // row_bytes)
    bucket = max(1, bucket)
    return min(capacity, (rows + bucket - 1) // bucket * bucket)


def _marker_write_plan(
    output: MemMapDense, batch_rows: int, workers: int, queue_size: int
) -> tuple[int, int]:
    """Combine small sequential Lustre writes within the original batch budget."""
    if getattr(output, "filesystem_type", None) != "lustre" or output.using_tmp:
        return 1, queue_size
    batch_bytes = batch_rows * output.shape[1] * np.dtype(output.dtype).itemsize
    # Reserve space for the input blocks and the contiguous copy being built.
    budget = queue_size + workers
    group = min(4, 4 * _MIB // max(batch_bytes, 1), budget // (workers + 3))
    if group < 2:
        return 1, queue_size
    return group, budget // group - workers - 2


def normalize_float16_rows(embedding: np.ndarray, source: np.ndarray) -> np.ndarray:
    """L2-normalize float16 rows; rows whose float16 norm overflows use float32.

    A float16 norm overflows above ~256, which would turn those rows into zeros. Every
    other row is normalized exactly as before.
    """
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    normalized = embedding / (norm + 1e-8)
    overflow = ~np.isfinite(norm[:, 0])
    if overflow.any():
        logger.warning(
            f"{int(overflow.sum()):,} cell embeddings have an L2 norm beyond float16 range; "
            "normalizing them in float32."
        )
        rows = np.asarray(source[overflow], dtype=np.float32)
        normalized[overflow] = (
            rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-8)
        ).astype(normalized.dtype)
    return normalized


def _normalized_embedding(source: np.ndarray, *, half_precision_norm: bool) -> np.ndarray:
    """L2-normalize rows into one float16 matrix that JAX can use without a copy on CPU."""
    result = _aligned_empty(source.shape, np.float16)
    for start in range(0, len(source), _EMBEDDING_BLOCK_ROWS):
        block = np.asarray(source[start : start + _EMBEDDING_BLOCK_ROWS])
        if half_precision_norm:
            block = normalize_float16_rows(block.astype(np.float16), block)
        else:
            block = block / (np.linalg.norm(block, axis=1, keepdims=True) + 1e-8)
        result[start : start + len(block)] = block
    return result


def _aligned_empty(shape: tuple[int, ...], dtype) -> np.ndarray:
    """Allocate a 64-byte aligned array, which XLA borrows on CPU instead of copying."""
    dtype = np.dtype(dtype)
    size = int(np.prod(shape)) * dtype.itemsize
    storage = np.empty(size + 63, dtype=np.uint8)
    offset = -storage.ctypes.data % 64
    return storage[offset : offset + size].view(dtype).reshape(shape)


def assign_rows_without_overflow(stored: np.ndarray, rows, values: np.ndarray) -> np.ndarray:
    """Assign ``values`` to ``stored[rows]``, widening the integer dtype if they do not fit.

    Cell types choose their own (possibly narrow) index dtype; assigning wider indices
    into a narrower shared array would wrap silently.
    """
    if (
        values.size
        and np.issubdtype(stored.dtype, np.integer)
        and int(values.max()) > np.iinfo(stored.dtype).max
    ):
        stored = stored.astype(np.result_type(stored.dtype, values.dtype))
    stored[rows] = values
    return stored


def _masked_row_medians(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Median per row; only copy one block, and never sort AnnData's own arrays."""
    # Sort in at least float32: np.nanmedian's masked float16 path is slow
    # and allocates several matrices. NaNs (also in a valid niche) sort last.
    work = values.astype(np.result_type(values.dtype, np.float32), order="C", copy=True)
    work[~valid] = np.nan
    counts = work.shape[1] - np.isnan(work).sum(axis=1)
    work.sort(axis=1)
    rows = np.arange(len(work))
    # With no valid neighbors both entries are NaN. For an odd count the
    # indices coincide; for an even count average the two central values.
    return ((work[rows, (counts - 1) // 2] + work[rows, counts // 2]) * 0.5).astype(values.dtype)


def _neighbor_statistics(
    cell_sims: np.ndarray, niche_sims: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Summarize positive-weight neighbors with bounded temporary memory."""
    n, k = cell_sims.shape
    counts = np.zeros(n, dtype=np.int64)
    cells = np.full(n, np.nan, dtype=cell_sims.dtype)
    niches = None if niche_sims is None else np.full(n, np.nan, dtype=niche_sims.dtype)
    if k:
        block_rows = max(1, (1 << 20) // k)
        for start in range(0, n, block_rows):
            block = slice(start, start + block_rows)
            valid = cell_sims[block] > 0
            counts[block] = valid.sum(axis=1)
            cells[block] = _masked_row_medians(cell_sims[block], valid)
            if niches is not None:
                niches[block] = _masked_row_medians(niche_sims[block], valid)
    return counts, cells, niches


@dataclass
class PreparedRankWindow:
    """Host-side payload ready to update one bounded device rank cache."""

    window_index: int
    bounds: RankWindow
    mapping: RankWindowMapping
    host_ranks: np.ndarray | None
    update_slots: np.ndarray
    bucket_rows: int
    remap_seconds: float
    read_seconds: float
    read_bytes: int


@partial(jit, donate_argnums=(0,))
def _update_rank_cache_prefix_jax(
    rank_cache: jnp.ndarray,
    rank_rows: jnp.ndarray,
) -> jnp.ndarray:
    """Replace a compact prefix while allowing JAX to reuse the cache buffer."""
    return jax.lax.dynamic_update_slice(rank_cache, rank_rows, (0, 0))


@partial(jit, donate_argnums=(0,))
def _update_rank_cache_slots_jax(
    rank_cache: jnp.ndarray,
    update_slots: jnp.ndarray,
    rank_rows: jnp.ndarray,
) -> jnp.ndarray:
    """Replace only newly required slots while retaining adjacent-window rows."""
    return rank_cache.at[update_slots].set(rank_rows)


@partial(jit, static_argnums=(2, 3, 6))
def compute_marker_scores_jax(
    log_ranks: jnp.ndarray,  # (B*N) × G matrix
    weights: jnp.ndarray,  # B × N weight matrix
    batch_size: int,
    num_neighbors: int,
    global_log_gmean: jnp.ndarray,  # G-dimensional vector
    global_expr_frac: jnp.ndarray,  # G-dimensional vector
    no_expression_fraction: bool = False,  # Skip expression fraction filtering if True
) -> jnp.ndarray:
    """
    JAX-accelerated marker score computation

    Returns:
        B × G marker scores
    """
    n_genes = log_ranks.shape[1]

    # Reshape to batch format
    log_ranks_3d = log_ranks.reshape(batch_size, num_neighbors, n_genes)

    # Compute weighted geometric mean in log space
    weight_sums = weights.sum(axis=1, keepdims=True)
    valid_neighborhood = weight_sums > 0
    weights = weights / jnp.where(valid_neighborhood, weight_sums, 1.0)
    weighted_log_mean = jnp.einsum("bn,bng->bg", weights, log_ranks_3d)

    # Calculate marker score
    marker_score = jnp.exp(weighted_log_mean - global_log_gmean)
    marker_score = jnp.where(marker_score < 1.0, 0.0, marker_score)

    # Apply expression fraction filter (only if not disabled)
    if not no_expression_fraction:
        # Compute expression fraction (mean of is_expressed across neighbors)
        # Treat min log rank as non-expressed
        is_expressed = log_ranks_3d != log_ranks_3d.min(axis=-1, keepdims=True)

        # Create mask for valid neighbors (where weights > 0)
        valid_mask = weights > 0  # Shape: (batch_size, num_neighbors)

        # Apply mask and compute mean only for valid neighbors
        is_expressed_masked = jnp.where(valid_mask[:, :, None], is_expressed, 0)
        valid_counts = valid_mask.sum(axis=1, keepdims=True)  # Count of valid neighbors per cell

        # Compute mean only over valid neighbors (avoid division by zero)
        expr_frac = jnp.where(
            valid_counts > 0,
            is_expressed_masked.astype(jnp.float16).sum(axis=1) / valid_counts,
            0.0,
        )

        frac_mask = expr_frac > global_expr_frac
        marker_score = jnp.where(frac_mask, marker_score, 0.0)

    marker_score = jnp.minimum(jnp.exp(marker_score**1.5) - 1.0, _FLOAT16_MARKER_SCORE_MAX)
    # A fully filtered neighborhood carries no evidence. In particular, do not
    # let an all-zero weight vector become NaN or a non-zero score when the
    # expression-fraction filter is disabled.
    marker_score = jnp.where(valid_neighborhood, marker_score, 0.0)

    # Return as float16 for memory efficiency
    return marker_score.astype(jnp.float16)


@partial(jit, static_argnums=(2, 3, 4, 7))
def compute_marker_scores_3d_hierarchical_pool_jax(
    log_ranks: jnp.ndarray,  # (B*N) × G matrix where N = n_slices * num_homogeneous_per_slice
    weights: jnp.ndarray,  # B × N weight matrix
    batch_size: int,
    n_slices: int,
    num_homogeneous_per_slice: int,
    global_log_gmean: jnp.ndarray,  # G-dimensional vector
    global_expr_frac: jnp.ndarray,  # G-dimensional vector
    no_expression_fraction: bool = False,  # Skip expression fraction filtering if True
    neighbor_minima: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    JAX-accelerated marker score computation with hierarchical pooling for 3D spatial data.
    Computes marker scores independently for each slice and takes the average.

    Args:
        log_ranks: Flattened log ranks (batch_size * total_neighbors, n_genes)
        weights: Flattened weights (batch_size, total_neighbors)
        batch_size: Number of cells in batch
        n_slices: Number of slices (1 + 2 * n_adjacent_slices)
        num_homogeneous_per_slice: Number of homogeneous neighbors per slice
        global_log_gmean: Global log geometric mean
        global_expr_frac: Global expression fraction
        neighbor_minima: Optional row minima gathered in the same order as log_ranks.

    Returns:
        (batch_size, n_genes) marker scores using average cross slices
    """
    n_genes = log_ranks.shape[1]
    # Reshape to separate slices: (batch_size, n_slices, num_homogeneous_per_slice, n_genes)
    log_ranks_4d = log_ranks.reshape(batch_size, n_slices, num_homogeneous_per_slice, n_genes)

    # Reshape weights: (batch_size, n_slices, num_homogeneous_per_slice)
    weights_3d = weights.reshape(batch_size, n_slices, num_homogeneous_per_slice)

    # Normalize weights within each slice (sum to 1 along num_homogeneous_per_slice axis)
    weights_sum = weights_3d.sum(axis=2, keepdims=True)  # Shape: (batch_size, n_slices, 1)
    weights_normalized = weights_3d / jnp.where(weights_sum > 0, weights_sum, 1.0)

    # Compute weighted geometric mean in log space for each slice
    # Result: (batch_size, n_slices, n_genes)
    weighted_log_mean = jnp.einsum("bsn,bsng->bsg", weights_normalized, log_ranks_4d)

    # Apply expression fraction filter for each slice (only if not disabled)
    expr_frac = None
    if not no_expression_fraction:
        # Compute expression fraction for each slice
        # Treat min log rank as non-expressed
        min_log_rank = (
            log_ranks_4d.min(axis=-1, keepdims=True)
            if neighbor_minima is None
            else neighbor_minima.reshape(batch_size, n_slices, num_homogeneous_per_slice, 1)
        )
        is_expressed = log_ranks_4d != min_log_rank

        # Create mask for valid neighbors within each slice (where weights > 0)
        valid_mask = weights_3d > 0  # Shape: (batch_size, n_slices, num_homogeneous_per_slice)

        # Apply mask and compute mean only for valid neighbors within each slice
        is_expressed_masked = jnp.where(valid_mask[:, :, :, None], is_expressed, 0)
        valid_counts = valid_mask.sum(axis=2, keepdims=True)  # Count of valid neighbors per slice

        # Compute mean only over valid neighbors (avoid division by zero)
        # Result: (batch_size, n_slices, n_genes)
        # valid_counts has shape (batch_size, n_slices, 1), need to broadcast properly
        expr_frac = jnp.where(
            valid_counts > 0,
            is_expressed_masked.astype(jnp.float16).sum(axis=2) / valid_counts,
            0.0,
        )

    return _pool_slice_means(
        weighted_log_mean, weights_sum, expr_frac, global_log_gmean, global_expr_frac
    )


def _pool_slice_means(
    weighted_log_mean, weights_sum, expr_frac, global_log_gmean, global_expr_frac
):
    """Filter and pool valid slices identically for both gather implementations."""
    marker_score_per_slice = jnp.exp(weighted_log_mean - global_log_gmean[None, None, :])
    marker_score_per_slice = jnp.where(marker_score_per_slice < 1.0, 0.0, marker_score_per_slice)
    if expr_frac is not None:
        frac_mask = expr_frac > global_expr_frac[None, None, :]
        marker_score_per_slice = jnp.where(frac_mask, marker_score_per_slice, 0.0)

    marker_score_per_slice = jnp.exp(marker_score_per_slice**1.5) - 1.0
    return _average_slice_scores(marker_score_per_slice, weights_sum)


def _average_slice_scores(marker_score_per_slice, weights_sum):
    """Pool scores after the nonlinear transform, not the raw ranks."""

    # Average only slices with positive total weight. Boundary slices and
    # slots with no qualifying neighbors must not dilute the mean.
    invalid_slice_mask = (weights_sum == 0).squeeze(-1)  # Shape: (batch_size, n_slices)

    marker_score_per_slice = jnp.where(
        invalid_slice_mask[:, :, None],  # Broadcast to (batch_size, n_slices, n_genes)
        jnp.nan,
        marker_score_per_slice,
    )

    marker_score = jnp.nanmean(marker_score_per_slice, axis=1)

    # Handle cases where all slices are invalid (all NaN) - set to 0
    marker_score = jnp.where(jnp.isnan(marker_score), 0.0, marker_score)
    # Pool in float32 before saturation: an individual slice may exceed float16
    # while its cross-slice mean remains representable.
    marker_score = jnp.minimum(marker_score, _FLOAT16_MARKER_SCORE_MAX)

    # Return as float16 for memory efficiency
    return marker_score.astype(jnp.float16)


@partial(jit, static_argnums=(3, 4, 7))
def compute_marker_scores_from_cache_jax(
    rank_cache: jnp.ndarray,
    local_neighbor_indices: jnp.ndarray,
    weights: jnp.ndarray,
    batch_size: int,
    num_neighbors: int,
    global_log_gmean: jnp.ndarray,
    global_expr_frac: jnp.ndarray,
    no_expression_fraction: bool = False,
) -> jnp.ndarray:
    """Gather cached rows and calculate standard marker scores in one JIT."""
    log_ranks = rank_cache[local_neighbor_indices.reshape(-1)]
    return compute_marker_scores_jax(
        log_ranks,
        weights,
        batch_size,
        num_neighbors,
        global_log_gmean,
        global_expr_frac,
        no_expression_fraction,
    )


def _stream_slice_totals(
    cache, indices, weights, minima, shape, *, half_products=False, flat=False
):
    """Fuse gathers and reductions instead of expanding B × slices × K × genes."""
    indices = indices.reshape(shape)
    weights = weights.reshape(shape)
    sums = weights.sum(axis=2, keepdims=True)
    normalized = weights / jnp.where(sums > 0, sums, 1.0)
    # Flat scoring filters the normalized weights (a tiny positive weight
    # can round to zero); hierarchical scoring filters the raw weights.
    valid = (normalized if flat else weights) > 0
    result_shape = (*shape[:2], cache.shape[1])

    def accumulate(j, state):
        total, count = state
        rows = indices[:, :, j]
        ranks = cache[rows]
        weight = normalized[:, :, j, None]
        # The V100 batched vector dot rounds each product before the FP32
        # reduction. CPU dot instead multiplies the converted FP32 values.
        if half_products:
            total += (weight * ranks).astype(jnp.float32)
        else:
            total += weight.astype(jnp.float32) * ranks.astype(jnp.float32)
        count += valid[:, :, j, None] & (ranks != minima[rows, None])
        return total, count

    initial = (jnp.zeros(result_shape, jnp.float32), jnp.zeros(result_shape, jnp.int32))
    total, count = jax.lax.fori_loop(0, shape[2], accumulate, initial, unroll=True)
    n = valid.sum(axis=2, keepdims=True)
    # Match the half-precision dot's output rounding before exponentiation.
    return total.astype(jnp.float16), sums, count, n


def _stream_slice_stats(cache, indices, weights, minima, shape, *, half_products=False):
    means, sums, count, n = _stream_slice_totals(
        cache, indices, weights, minima, shape, half_products=half_products
    )
    frac = jnp.where(n > 0, count.astype(jnp.float16) / n, 0.0)
    return means, sums, frac


def _minimum_expression_counts(k, global_frac):
    """First count whose rounded fraction exceeds the gene's global fraction."""
    # Preserve the exact half-precision ratios, including ties. Comparing
    # count > n * global_frac would change the decision at some thresholds.
    counts = jnp.arange(k + 1, dtype=jnp.float16)
    ratios = np.asarray(counts[None, :] / jnp.arange(1, k + 1)[:, None])
    fractions = np.asarray(global_frac)
    cutoffs = np.empty((k + 1, len(fractions)), dtype=np.int32)
    cutoffs[0] = ~(0.0 > fractions)
    for n in range(1, k + 1):
        cutoffs[n] = np.searchsorted(ratios[n - 1, : n + 1], fractions, side="right")
    return jax.device_put(cutoffs)


@jit
def _score_table_values(delta):
    ratio = jnp.where(delta >= 0, jnp.exp(delta), 0.0)
    return jnp.exp(ratio**1.5) - 1.0


def _cpu_score_table(global_mean):
    """Tabulate only an exact grid, never quantize a log-rank difference.

    A positive difference requires both operands >= 8 for these panels. The
    rounded float16 slice mean and float32 global mean therefore both lie on
    the 2**-20 grid. Negative differences are filtered, and at delta >= 3
    the nested exponential overflows float32. Preserve that infinity until
    pooling. The table costs 12 MiB regardless of the number of cells.
    """
    mean = np.asarray(global_mean)
    if mean.dtype != np.float32 or not np.isfinite(mean).all() or not (mean >= 8).all():
        return None
    delta = jnp.arange(-1, 3 * _LOG_RANK_SCALE + 1, dtype=jnp.float32) / _LOG_RANK_SCALE
    return _score_table_values(delta)


@partial(jit, static_argnums=(4,))
def _slice_score_offsets(cache, indices, weights, minima, shape, global_mean, cutoffs):
    means, sums, count, n = _stream_slice_totals(cache, indices, weights, minima, shape)
    # Index zero is the filtered score; delta == 0 is a real, positive score.
    offsets = (means - global_mean) * _LOG_RANK_SCALE + 1
    return jnp.where(count >= cutoffs[n[..., 0]], offsets, 0.0), sums


@jit
def _pool_table_scores(offsets, sums, table):
    if offsets.shape[1] <= 17:
        # Walk contiguous gene rows instead of materializing a score and
        # a nanmean mask for every (cell, section, gene). Limit unrolling
        # to small panels to bound compilation time. The score table can
        # contain +inf (saturate after averaging), but never NaN.
        def add_section(j, state):
            total, count = state
            delta = offsets[:, j, :]
            values = jnp.take(table, delta.astype(jnp.int32), mode="clip")
            valid = (sums[:, j] != 0) & ~jnp.isnan(delta)
            return total + jnp.where(valid, values, 0.0), count + valid

        shape = (offsets.shape[0], offsets.shape[2])
        initial = (jnp.zeros(shape, jnp.float32), jnp.zeros(shape, jnp.int32))
        total, count = jax.lax.fori_loop(0, offsets.shape[1], add_section, initial, unroll=True)
        mean = total / jnp.maximum(count, 1)
        return jnp.minimum(mean, _FLOAT16_MARKER_SCORE_MAX).astype(jnp.float16)

    scores = jnp.take(table, offsets.astype(jnp.int32), mode="clip")
    scores = jnp.where(jnp.isnan(offsets), jnp.nan, scores)
    return _average_slice_scores(scores, sums)


def _score_from_table(cache, indices, weights, minima, shape, global_mean, cutoffs, table):
    """Reduce every (cell, section) neighborhood, then pool the sections.

    Keep these as two XLA programs. Fused into one, XLA on CPU repeats the
    reduction for every pooled section and is 10-20 times slower for 2-8 sections.
    """
    if shape[1] == 1:
        return _flat_score_from_table(
            cache, indices, weights, minima, shape, global_mean, cutoffs, table
        )
    offsets, sums = _slice_score_offsets(
        cache, indices, weights, minima, shape, global_mean, cutoffs
    )
    return _pool_table_scores(offsets, sums, table)


@partial(jit, static_argnums=(4,))
def _flat_score_from_table(cache, indices, weights, minima, shape, global_mean, cutoffs, table):
    """Score one neighborhood per cell, without cross-section pooling.

    Its original positive-weight and NaN semantics differ from missing-section averaging.
    """
    means, sums, count, n = _stream_slice_totals(cache, indices, weights, minima, shape, flat=True)
    delta = (means[:, 0] - global_mean) * _LOG_RANK_SCALE + 1
    scores = jnp.take(table, delta.astype(jnp.int32), mode="clip")
    scores = jnp.where(jnp.isnan(delta), jnp.nan, scores)
    keep = (sums[:, 0] > 0) & (count[:, 0] >= cutoffs[n[:, 0, 0]])
    return jnp.where(keep, jnp.minimum(scores, _FLOAT16_MARKER_SCORE_MAX), 0).astype(jnp.float16)


@partial(jit, static_argnums=(3, 4, 5, 8, 10, 11))
def compute_marker_scores_3d_from_cache_jax(
    rank_cache: jnp.ndarray,
    local_neighbor_indices: jnp.ndarray,
    weights: jnp.ndarray,
    batch_size: int,
    n_slices: int,
    num_homogeneous_per_slice: int,
    global_log_gmean: jnp.ndarray,
    global_expr_frac: jnp.ndarray,
    no_expression_fraction: bool = False,
    rank_minima: jnp.ndarray | None = None,
    stream_neighbors: bool = False,
    half_products: bool = False,
) -> jnp.ndarray:
    """Gather cached rows and calculate hierarchical 3D scores in one JIT."""
    if (
        stream_neighbors
        and rank_minima is not None
        and not no_expression_fraction
        and rank_cache.dtype == weights.dtype == jnp.float16
        and num_homogeneous_per_slice <= 32
    ):
        means, sums, frac = _stream_slice_stats(
            rank_cache,
            local_neighbor_indices,
            weights,
            rank_minima,
            (batch_size, n_slices, num_homogeneous_per_slice),
            half_products=half_products,
        )
        return _pool_slice_means(means, sums, frac, global_log_gmean, global_expr_frac)
    log_ranks = rank_cache[local_neighbor_indices.reshape(-1)]
    return compute_marker_scores_3d_hierarchical_pool_jax(
        log_ranks,
        weights,
        batch_size,
        n_slices,
        num_homogeneous_per_slice,
        global_log_gmean,
        global_expr_frac,
        no_expression_fraction,
        None if rank_minima is None else rank_minima[local_neighbor_indices],
    )


class MarkerScoreCalculator:
    """Main class for calculating marker scores"""

    def __init__(self, config):
        """
        Initialize with configuration

        Args:
            config: LatentToGeneConfig object
        """
        self.config = config
        self.connectivity_builder = ConnectivityMatrixBuilder(config)
        self.console = Console()
        self.show_rich_output = is_interactive_output()

    def load_global_stats(self, mean_frac_path: str) -> tuple[np.ndarray, np.ndarray]:
        """Load pre-calculated global geometric mean and expression fraction from parquet"""

        logger.info("Loading global statistics from parquet...")
        parquet_path = Path(mean_frac_path)

        if not parquet_path.exists():
            raise FileNotFoundError(f"Global stats file not found: {parquet_path}")

        # Load the dataframe
        mean_frac_df = pd.read_parquet(parquet_path)

        # Extract global log geometric mean and expression fraction
        global_log_gmean = mean_frac_df["G_Mean"].values.astype(np.float32)
        global_expr_frac = mean_frac_df["frac"].values.astype(np.float32)

        logger.info(f"Loaded global stats for {len(global_log_gmean)} genes")

        return global_log_gmean, global_expr_frac

    def _display_input_summary(self, adata, cell_types, n_cells, n_genes):
        """Display summary of input data and cell types"""
        dataset_type = getattr(self.config.dataset_type, "value", self.config.dataset_type)
        ct_counts = (
            adata.obs[self.config.annotation].value_counts()
            if self.config.annotation is not None
            else pd.Series({"all": adata.n_obs})
        )
        if not self.show_rich_output:
            logger.info(
                f"Marker score input: {n_cells:,} cells, {n_genes:,} genes, "
                f"{len(cell_types):,} cell types, dataset={dataset_type}, "
                f"annotation={self.config.annotation}"
            )
            logger.debug(f"Cell type counts: {ct_counts.to_dict()}")
            return

        table = Table(
            title="[bold cyan]Marker Score Input Summary[/bold cyan]",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Property", style="dim")
        table.add_column("Value", style="green")

        table.add_row("Total Cells", str(n_cells))
        table.add_row("Total Genes", str(n_genes))
        table.add_row("Cell Types", str(len(cell_types)))
        table.add_row("Dataset Type", str(dataset_type))
        table.add_row("Annotation Key", str(self.config.annotation))

        self.console.print(table)

        # Display cell type breakdown
        ct_table = Table(
            title="[bold cyan]Cell Type Breakdown[/bold cyan]",
            show_header=True,
            header_style="bold blue",
        )
        ct_table.add_column("Cell Type", style="dim")
        ct_table.add_column("Count", justify="right")

        for ct in cell_types:
            count = ct_counts.get(ct, 0)
            style = "green" if count >= self.config.min_cells_per_type else "red"
            ct_table.add_row(ct, f"[{style}]{count}[/{style}]")

        self.console.print(ct_table)

    def _load_input_data(
        self,
        adata_path: str,
        rank_memmap_path: str | Path | MemMapDense,
        mean_frac_path: str,
    ) -> tuple[ad.AnnData, MemMapDense, np.ndarray, np.ndarray, int, int, np.ndarray]:
        """Load input data: AnnData, rank memory map, global statistics, and high quality mask

        Returns:
            Tuple of (adata, rank_memmap, global_log_gmean, global_expr_frac, n_cells, n_genes, high_quality_mask)
        """
        # Load concatenated AnnData
        logger.info(f"Loading concatenated AnnData from {adata_path}")
        if not Path(adata_path).exists():
            raise FileNotFoundError(f"Concatenated AnnData not found: {adata_path}")
        adata = ad.read_h5ad(adata_path)

        # Load pre-calculated global statistics
        global_log_gmean, global_expr_frac = self.load_global_stats(mean_frac_path)

        # Open rank memory map and get dimensions
        if isinstance(rank_memmap_path, MemMapDense):
            rank_memmap = rank_memmap_path
            logger.info(f"Reusing generated rank memory map at {rank_memmap.data_path}")
        else:
            rank_memmap_path = Path(rank_memmap_path)
            meta_path = rank_memmap_path.with_suffix(".meta.json")
            with open(meta_path) as f:
                meta = json.load(f)

            rank_memmap = MemMapDense(
                path=rank_memmap_path,
                shape=tuple(meta["shape"]),
                dtype=np.dtype(meta["dtype"]),
                mode="r",
                tmp_dir=self.config.memmap_tmp_dir,
            )
            logger.info(f"Opened rank memory map from {rank_memmap_path}")
        try:
            n_cells = adata.n_obs
            n_cells_rank = rank_memmap.shape[0]
            self._rank_rows = load_rank_rows(adata.obs, rank_memmap.attrs)
            n_genes = rank_memmap.shape[1]

            logger.info(f"AnnData dimensions: {n_cells} cells × {adata.n_vars} genes")
            logger.info(f"Rank MemMap dimensions: {n_cells_rank} cells × {n_genes} genes")

            # Cells and genes must match exactly because rank rows/columns are
            # positional. Use runtime checks rather than assertions, which disappear
            # when Python is invoked with optimization enabled.
            if n_cells != n_cells_rank:
                raise ValueError(
                    f"Cell count mismatch: AnnData has {n_cells} cells, Rank MemMap has "
                    f"{n_cells_rank} cells. This indicates the filtering was not applied "
                    "consistently during rank calculation."
                )
            if adata.n_vars != n_genes:
                raise ValueError(
                    f"Gene count mismatch: AnnData has {adata.n_vars} genes, Rank MemMap has "
                    f"{n_genes} genes."
                )
            if global_log_gmean.shape != (n_genes,) or global_expr_frac.shape != (n_genes,):
                raise ValueError(
                    "Global-statistic dimensions do not match the rank matrix: "
                    f"G_Mean={global_log_gmean.shape}, frac={global_expr_frac.shape}, "
                    f"expected=({n_genes},)"
                )

            # Load high quality mask based on configuration
            if self.config.high_quality_neighbor_filter:
                if "High_quality" not in adata.obs.columns:
                    raise ValueError(
                        "High_quality column not found in AnnData obs. Please ensure QC was "
                        "applied during find_latent_representation step."
                    )
                high_quality_mask = adata.obs["High_quality"].values.astype(bool)
                logger.info(
                    f"Loaded high quality mask: {high_quality_mask.sum()}/"
                    f"{len(high_quality_mask)} cells marked as high quality"
                )
            else:
                # Create all-True mask when high quality filtering is disabled
                high_quality_mask = np.ones(n_cells, dtype=bool)
                logger.info("High quality filtering disabled - using all cells")

            return (
                adata,
                rank_memmap,
                global_log_gmean,
                global_expr_frac,
                n_cells,
                n_genes,
                high_quality_mask,
            )
        except BaseException:
            # Tuple assignment in calculate_marker_scores() has not completed yet,
            # so its outer finally block cannot see this handle. Close it here to
            # release the mapping and any staged scratch copy on validation errors.
            try:
                rank_memmap.close()
            except Exception as cleanup_error:  # noqa: BLE001
                logger.error(f"Failed to close invalid rank memmap: {cleanup_error}")
            raise

    def _prepare_embeddings(
        self, adata: ad.AnnData
    ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None]:
        """Prepare and normalize embeddings based on dataset type

        Returns:
            Tuple of (coords, emb_niche, emb_indv, slice_ids)
        """
        logger.info("Loading shared data structures...")

        coords = None
        emb_niche = None
        slice_ids = None

        if self.config.dataset_type in {DatasetType.SPATIAL_2D, DatasetType.SPATIAL_3D}:
            spatial_key = self.config.spatial_key
            if spatial_key not in adata.obsm:
                raise KeyError(f"Spatial coordinates '{spatial_key}' are missing from adata.obsm")
            from gsMap.config.spatial import spatial_coordinates

            coords = spatial_coordinates(
                adata.obsm[spatial_key], self.config.dataset_type, n_obs=adata.n_obs
            )

            if "slice_id" not in adata.obs.columns:
                raise KeyError("Spatial marker-score calculation requires adata.obs['slice_id']")
            if adata.obs["slice_id"].isna().any():
                raise ValueError("adata.obs['slice_id'] contains missing values")
            try:
                slice_ids = adata.obs["slice_id"].to_numpy().astype(np.int32)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "adata.obs['slice_id'] must contain integer section IDs"
                ) from error

            # Try to load niche embeddings if they exist
            if self.config.latent_representation_niche in adata.obsm:
                emb_niche = adata.obsm[self.config.latent_representation_niche]

        # If the niche embedding is omitted, a normalized constant vector makes
        # niche cosine similarity neutral without a separate execution path.
        if emb_niche is None:
            logger.info("No niche embeddings found. Using dummy embeddings (all ones).")
            emb_niche = np.ones((adata.n_obs, 1), dtype=np.float32)

        # The neighbor search computes in float16; a float32 copy would only use memory.
        logger.info("Normalizing embeddings...")
        emb_niche = _normalized_embedding(emb_niche, half_precision_norm=False)
        emb_indv = _normalized_embedding(
            adata.obsm[self.config.latent_representation_cell], half_precision_norm=True
        )

        return coords, emb_niche, emb_indv, slice_ids

    def _get_cell_types(self, adata: ad.AnnData) -> np.ndarray:
        """Get cell types from annotation key

        Returns:
            Array of unique cell types
        """
        annotation_key = self.config.annotation

        if annotation_key is not None:
            if annotation_key not in adata.obs.columns:
                raise KeyError(f"Annotation key '{annotation_key}' not found in adata.obs")
            # Get unique cell types, excluding NaN values
            cell_types = adata.obs[annotation_key].dropna().unique()

            # Check if there are any NaN values and handle them
            nan_count = adata.obs[annotation_key].isna().sum()
            if nan_count > 0:
                logger.warning(
                    f"Found {nan_count} cells with NaN annotation in '{annotation_key}', these will be skipped"
                )
        else:
            logger.info("No annotation configured; processing all cells as one type")
            cell_types = ["all"]

        logger.info(f"Processing {len(cell_types)} cell types")
        return cell_types

    @staticmethod
    def _clear_homogeneous_outputs(adata: ad.AnnData) -> None:
        """Remove match outputs that must not survive a recalculation.

        Rows with a missing annotation are intentionally skipped by marker-score
        calculation. Clearing the complete output fields first prevents those
        rows from retaining match indices from a previous ordinal/physical run.
        """

        obsm_keys = (
            "gsMap_homo_indices",
            "gsMap_homo_cell_sims",
            "gsMap_homo_niche_sims",
        )
        obs_keys = (
            "gsMap_homo_neighbor_count",
            "gsMap_homo_cell_sims_median",
            "gsMap_homo_niche_sims_median",
        )
        removed = []
        for key in obsm_keys:
            if key in adata.obsm:
                del adata.obsm[key]
                removed.append(f"obsm/{key}")
        for key in obs_keys:
            if key in adata.obs:
                del adata.obs[key]
                removed.append(f"obs/{key}")
        if removed:
            logger.info(
                f"Cleared stale homogeneous-match outputs before recalculation: "
                f"{', '.join(removed)}"
            )

    def _initialize_pipeline(
        self,
        rank_memmap: MemMapDense,
        output_memmap: MemMapDense,
        global_log_gmean: np.ndarray,
        global_expr_frac: np.ndarray,
    ) -> None:
        """Resolve the single bounded-cache execution engine."""
        self.cross_slice_strategy = None
        self.n_slices = 1
        self.num_homogeneous_per_slice = self.config.homogeneous_neighbors

        if (
            self.config.dataset_type == DatasetType.SPATIAL_3D
            and self.config.n_adjacent_slices > 0
            and self.config.cross_slice_marker_score_strategy
            in [
                MarkerScoreCrossSliceStrategy.PER_SLICE_POOL,
                MarkerScoreCrossSliceStrategy.HIERARCHICAL_POOL,
            ]
        ):
            self.cross_slice_strategy = self.config.cross_slice_marker_score_strategy
            self.n_slices = 1 + 2 * self.config.n_adjacent_slices

        # Global pooling uses one flat reduction, but its gather still includes
        # the neighbor budget of every eligible section, not just the focal one.
        neighbors_per_cell = self.config.total_homogeneous_neighbor_per_cell
        device = jax.devices()[0]
        self.marker_batch_size = self.config.mkscore_batch_size or (
            _automatic_cached_marker_batch_size(
                rank_memmap.shape[1],
                rank_memmap.dtype,
                neighbors_per_cell,
                getattr(device, "device_kind", ""),
                hierarchical=(
                    self.cross_slice_strategy == MarkerScoreCrossSliceStrategy.HIERARCHICAL_POOL
                    and self.config.mkscore_compute_workers <= 4
                ),
            )
        )
        self.rank_read_workers = self.config.rank_read_workers
        self.compute_workers = self.config.mkscore_compute_workers
        self.compute_pending_limit = max(
            1,
            self.compute_workers * self.config.compute_input_queue_size,
        )
        self.rank_values = rank_memmap.memmap
        self._rank_on_scratch = getattr(rank_memmap, "using_tmp", False)
        self.rank_shape = rank_memmap.shape
        self.rank_dtype = np.dtype(rank_memmap.dtype)
        set_memmap_advice(self.rank_values, "random")
        self.global_log_gmean = jax.device_put(global_log_gmean)
        self.global_expr_frac = jax.device_put(global_expr_frac)
        self.global_log_gmean.block_until_ready()
        self.global_expr_frac.block_until_ready()
        self._score_table = None
        self._expression_cutoffs = None
        self.no_expression_fraction = self.config.no_expression_fraction
        self.cell_type_rank_cache_limit_bytes = _MAX_CELL_TYPE_RANK_CACHE_BYTES
        self.rank_window_prefetch = getattr(device, "platform", "cpu") != "cpu"
        self.rank_window_adjacent_retention = True

        self._write_group, write_queue_size = _marker_write_plan(
            getattr(output_memmap, "marker_mirror", None) or output_memmap,
            self.marker_batch_size,
            self.config.mkscore_write_workers,
            self.config.writer_queue_size,
        )
        self.writer = ParallelMarkerScoreWriter(
            output_memmap,
            num_workers=self.config.mkscore_write_workers,
            queue_size=write_queue_size,
        )
        cache_gib = self.cell_type_rank_cache_limit_bytes / 1024**3
        logger.info(
            f"Resolved bounded rank-cache engine: batch={self.marker_batch_size}, "
            f"rank readers={self.rank_read_workers}, compute={self.compute_workers}, "
            f"writers={self.config.mkscore_write_workers}, "
            f"pending={self.compute_pending_limit}, "
            f"writer queue={write_queue_size}, batches/write={self._write_group}, advice=random, "
            f"cap={cache_gib:.1f} GiB, "
            f"multi-window prefetch={self.rank_window_prefetch}, "
            f"retention={self.rank_window_adjacent_retention}"
        )

    def _calculate_marker_scores_with_rank_cache(
        self,
        cell_type: str,
        neighbor_indices: np.ndarray | OrderedRows,
        neighbor_weights: np.ndarray | OrderedRows,
        output_rows: slice | np.ndarray,
    ) -> None:
        """Process every cell type through one bounded rank-cache engine.

        A fitting type uses one shape-bucketed cache window. A larger type is
        split into capacity-maximal windows. Both devices retain shared rows.
        GPUs prefetch the next slab; CPUs refill vacated slots in one host
        buffer after all consumers of the previous window have finished.
        """
        n_focal_cells = neighbor_indices.shape[0]
        if isinstance(output_rows, slice):
            output_start = 0 if output_rows.start is None else output_rows.start
            output_stop = output_rows.stop
            output_step = 1 if output_rows.step is None else output_rows.step
            if (
                output_stop is None
                or output_step != 1
                or output_stop - output_start != n_focal_cells
            ):
                raise ValueError("Contiguous marker output slice does not match focal cells")
        else:
            output_rows = np.asarray(output_rows)
            if output_rows.ndim != 1 or output_rows.size != n_focal_cells:
                raise ValueError("Marker output rows must match the number of focal cells")

        row_bytes = int(self.rank_shape[1]) * self.rank_dtype.itemsize
        max_cache_rows = self.cell_type_rank_cache_limit_bytes // row_bytes

        planning_started = time.perf_counter()
        windows = plan_rank_windows(
            neighbor_indices,
            max_cache_rows=max_cache_rows,
            global_rows=self.rank_shape[0],
        )
        planning_seconds = time.perf_counter() - planning_started
        multi_window = len(windows) > 1
        flat_gpu = (
            not multi_window
            and self.cross_slice_strategy is None
            and self.global_log_gmean.device.platform == "gpu"
        )
        cache_rows = max_cache_rows if multi_window else windows[0].unique_rows
        if not multi_window:
            cache_rows = _single_window_cache_rows(
                cache_rows, max_cache_rows, row_bytes, flat_gpu=flat_gpu
            )
        retain_adjacent = self.rank_window_adjacent_retention and multi_window
        prefetch = self.rank_window_prefetch and multi_window
        rank_index = (
            AdjacentRankWindowIndex(cache_rows, self.rank_shape[0]) if retain_adjacent else None
        )
        total_batches = sum(
            (window.end - window.start + self.marker_batch_size - 1) // self.marker_batch_size
            for window in windows
        )
        write_group = getattr(self, "_write_group", 1) if isinstance(output_rows, slice) else 1
        rows_per_write = self.marker_batch_size * write_group
        total_writes = sum(
            (w.end - w.start + rows_per_write - 1) // rows_per_write for w in windows
        )
        window_suffix = "s" if multi_window else ""
        cache_gib = cache_rows * row_bytes / 1024**3
        logger.info(
            f"Using {len(windows)} bounded rank-cache window{window_suffix} for "
            f"{cell_type} (device cache {cache_gib:.2f} GiB, planned in "
            f"{planning_seconds:.2f}s); prefetch={prefetch}, "
            f"adjacent retention={retain_adjacent}"
        )

        self.writer.reset_for_cell_type(cell_type)

        device_cache = None
        cpu_slots = None
        if retain_adjacent and not prefetch and jax.default_backend() == "cpu":
            # XLA can borrow a 64-byte aligned array. Keep a single cache and
            # use a small, private staging block only for noncontiguous slots.
            cpu_slots = _aligned_empty((cache_rows, self.rank_shape[1]), self.rank_dtype)
            cpu_slots[:] = 0
        elif multi_window:
            device_cache = jnp.zeros(
                (cache_rows, self.rank_shape[1]),
                dtype=self.rank_dtype,
            )
            device_cache.block_until_ready()
        batch_size = self.marker_batch_size
        read_workers = self.rank_read_workers
        read_memmap = self.rank_values
        on_scratch = getattr(self, "_rank_on_scratch", False)
        rank_read_options = {"max_overread": 1} if on_scratch else {}
        next_batch_id = 0
        total_unique_rows = 0
        total_new_rows = 0
        total_retained_rows = 0
        total_read_seconds = 0.0
        total_read_bytes = 0
        total_remap_seconds = 0.0
        total_update_seconds = 0.0
        compute_future_wait_seconds = 0.0
        writer_queue_wait_seconds = 0.0
        # Only the large V100 case uses the half-rounded, unrolled kernel.
        stream_v100 = (
            self.cross_slice_strategy == MarkerScoreCrossSliceStrategy.HIERARCHICAL_POOL
            and not self.no_expression_fraction
            and self.num_homogeneous_per_slice == 21
            and batch_size == 25
            and self.rank_shape[1] >= 8192
            and self.rank_dtype == neighbor_weights.dtype == np.float16
            and "v100" in self.global_log_gmean.device.device_kind.casefold()
        )

        def compile_first_window():
            # Compile from shape descriptors while the first window is being
            # read. No dummy rank matrix or extra execution on the GPU.
            spec = jax.ShapeDtypeStruct
            neighbors_shape = (batch_size, neighbor_indices.shape[1])
            if flat_gpu:
                compute_marker_scores_from_cache_jax.lower(
                    spec((cache_rows, self.rank_shape[1]), self.rank_dtype),
                    spec(neighbors_shape, np.int32),
                    spec(neighbors_shape, neighbor_weights.dtype),
                    batch_size,
                    neighbor_indices.shape[1],
                    self.global_log_gmean,
                    self.global_expr_frac,
                    self.no_expression_fraction,
                ).compile()
                return
            compute_marker_scores_3d_from_cache_jax.lower(
                spec((cache_rows, self.rank_shape[1]), self.rank_dtype),
                spec(neighbors_shape, np.int32),
                spec(neighbors_shape, neighbor_weights.dtype),
                batch_size,
                self.n_slices,
                self.num_homogeneous_per_slice,
                self.global_log_gmean,
                self.global_expr_frac,
                False,
                spec((cache_rows,), self.rank_dtype),
                True,
                True,
            ).compile()

        def prepare_window(
            window_index: int,
            bounds: RankWindow,
            read_executor: ThreadPoolExecutor,
        ) -> PreparedRankWindow:
            remap_started = time.perf_counter()
            mapping = (
                rank_index.map_window(neighbor_indices, bounds.start, bounds.end)
                if rank_index is not None
                else independent_rank_window_mapping(
                    neighbor_indices, self.rank_shape[0], bounds.start, bounds.end
                )
            )
            remap_seconds = time.perf_counter() - remap_started
            if mapping.unique_rows != bounds.unique_rows:
                raise RuntimeError(
                    f"Rank-window planner/remapper disagreement in window {window_index}: "
                    f"{bounds.unique_rows} != {mapping.unique_rows}"
                )

            new_rows = int(mapping.rows_to_read.size)
            bucket_rows = new_rows if multi_window else cache_rows
            if cpu_slots is not None:
                bucket_rows = cache_rows
            elif multi_window and new_rows:
                bucket_rows = min(
                    cache_rows,
                    (
                        (new_rows + _RANK_WINDOW_UPDATE_BUCKET_ROWS - 1)
                        // _RANK_WINDOW_UPDATE_BUCKET_ROWS
                        * _RANK_WINDOW_UPDATE_BUCKET_ROWS
                    ),
                )
            host_ranks = cpu_slots
            if host_ranks is None and bucket_rows:
                host_ranks = _aligned_empty((bucket_rows, self.rank_shape[1]), self.rank_dtype)
            read_started = time.perf_counter()
            chunks = plan_row_read_tasks(
                mapping.rows_to_read,
                row_bytes,
                batch_rows=_CELL_TYPE_CACHE_READ_CHUNK_ROWS,
                balance=not on_scratch and rank_reader.fd is not None and read_workers > 1,
            )

            def read_chunk(chunk: tuple[int, int]) -> int:
                if host_ranks is None:
                    raise RuntimeError("Missing host rank-window buffer")
                start, end = chunk
                if cpu_slots is not None:
                    slots = mapping.update_slots[start:end]
                    first = int(slots[0])
                    contiguous = np.all(np.diff(slots) == 1)
                    target = (
                        cpu_slots[first : first + len(slots)]
                        if contiguous
                        else np.empty((len(slots), self.rank_shape[1]), dtype=self.rank_dtype)
                    )
                    count = rank_reader.read_into(
                        mapping.rows_to_read[start:end], target, **rank_read_options
                    )
                    if not contiguous:
                        cpu_slots[slots] = target
                    return count
                return rank_reader.read_into(
                    mapping.rows_to_read[start:end], host_ranks[start:end], **rank_read_options
                )

            read_bytes = 0
            if chunks:
                read_bytes = sum(read_executor.map(read_chunk, chunks))
                if host_ranks is None:
                    raise RuntimeError("Missing populated host rank-window buffer")
                if cpu_slots is None and bucket_rows > new_rows:
                    host_ranks[new_rows:] = host_ranks[new_rows - 1]
            read_seconds = time.perf_counter() - read_started

            update_slots = mapping.update_slots
            if cpu_slots is None and multi_window and bucket_rows > update_slots.size:
                padded_slots = np.empty(bucket_rows, dtype=np.int32)
                padded_slots[: update_slots.size] = update_slots
                padded_slots[update_slots.size :] = update_slots[-1]
                update_slots = padded_slots

            return PreparedRankWindow(
                window_index=window_index,
                bounds=bounds,
                mapping=mapping,
                host_ranks=host_ranks,
                update_slots=update_slots,
                bucket_rows=bucket_rows,
                remap_seconds=remap_seconds,
                read_seconds=read_seconds,
                read_bytes=read_bytes,
            )

        def update_device_cache(prepared: PreparedRankWindow) -> float:
            nonlocal device_cache
            if not prepared.bucket_rows:
                return 0.0
            if prepared.host_ranks is None:
                raise RuntimeError("Host rank-window buffer was already released")
            update_started = time.perf_counter()
            device_rows = jax.device_put(prepared.host_ranks)
            if device_cache is None:
                device_cache = device_rows
            elif retain_adjacent:
                device_slots = jax.device_put(prepared.update_slots)
                device_cache = _update_rank_cache_slots_jax(
                    device_cache,
                    device_slots,
                    device_rows,
                )
                del device_slots
            else:
                device_cache = _update_rank_cache_prefix_jax(device_cache, device_rows)
            device_cache.block_until_ready()
            update_seconds = time.perf_counter() - update_started
            prepared.host_ranks = None
            del device_rows
            return update_seconds

        def padded_batch(
            prepared: PreparedRankWindow,
            start: int,
            end: int,
        ) -> tuple[np.ndarray, np.ndarray, slice | np.ndarray, int]:
            actual_size = end - start
            relative_start = prepared.bounds.start + start
            relative_end = prepared.bounds.start + end
            local_neighbors = prepared.mapping.slot_of_row[
                neighbor_indices[relative_start:relative_end]
            ]
            weights = neighbor_weights[relative_start:relative_end]
            if isinstance(output_rows, slice):
                marker_start = output_start + relative_start
                output_indices: slice | np.ndarray = slice(
                    marker_start,
                    marker_start + actual_size,
                )
            else:
                output_indices = output_rows[relative_start:relative_end]
            if actual_size < batch_size:
                pad = batch_size - actual_size
                local_neighbors = np.concatenate(
                    (local_neighbors, np.repeat(local_neighbors[-1:], pad, axis=0))
                )
                weights = np.concatenate((weights, np.repeat(weights[-1:], pad, axis=0)))
            return local_neighbors, weights, output_indices, actual_size

        def compute_window(
            prepared: PreparedRankWindow,
            compute_executor: ThreadPoolExecutor,
            progress: Progress,
            progress_task: int,
        ) -> None:
            nonlocal next_batch_id
            cache_for_window = device_cache
            if cache_for_window is None:
                raise RuntimeError("Rank cache was not transferred to the device")
            focal_cells = prepared.bounds.end - prepared.bounds.start
            # Expression filtering reuses a row minimum for every reference to
            # that rank row. Refresh after slot updates, including retained rows.
            # For short tails a direct gather reduces fewer rows than the cache.
            rank_minima = None
            stream_neighbors = cache_for_window.device.platform == "cpu"
            stream_gpu = stream_v100 and focal_cells >= _MIN_V100_STREAM_CELLS
            flat_cpu = (
                stream_neighbors
                and self.cross_slice_strategy is None
                and self.n_slices == 1
                and neighbor_indices.shape[1] == self.num_homogeneous_per_slice <= 32
                and cache_for_window.dtype == neighbor_weights.dtype == np.float16
                and (
                    getattr(self, "_score_table", None) is not None
                    or focal_cells * cache_for_window.shape[1] >= 32_000_000
                )
            )
            if (
                (
                    self.cross_slice_strategy == MarkerScoreCrossSliceStrategy.HIERARCHICAL_POOL
                    or flat_cpu
                )
                and not self.no_expression_fraction
                and focal_cells * neighbor_indices.shape[1] > cache_for_window.shape[0]
            ):
                rank_minima = jnp.min(cache_for_window, axis=1)
            if prepared.window_index == 0 and compile_future is not None:
                compile_future.result()

            table = None
            if (
                stream_neighbors
                and rank_minima is not None
                and cache_for_window.dtype == neighbor_weights.dtype == np.float16
                and self.num_homogeneous_per_slice <= 32
            ):
                table = getattr(self, "_score_table", None)
                if (
                    table is None
                    and focal_cells * self.n_slices * cache_for_window.shape[1] >= 32_000_000
                ):
                    table = self._score_table = _cpu_score_table(self.global_log_gmean)
                if table is not None and getattr(self, "_expression_cutoffs", None) is None:
                    self._expression_cutoffs = _minimum_expression_counts(
                        self.num_homogeneous_per_slice, self.global_expr_frac
                    )

            def calculate_batch(
                payload: tuple[int, int, int],
            ) -> tuple[int, np.ndarray, slice | np.ndarray]:
                batch_id, start, end = payload
                local_neighbors, weights, output_indices, actual_size = padded_batch(
                    prepared,
                    start,
                    end,
                )
                device_neighbors = jax.device_put(local_neighbors)
                device_weights = jax.device_put(weights)
                if table is not None and rank_minima is not None:
                    marker_scores = _score_from_table(
                        cache_for_window,
                        device_neighbors,
                        device_weights,
                        rank_minima,
                        (batch_size, self.n_slices, self.num_homogeneous_per_slice),
                        self.global_log_gmean,
                        self._expression_cutoffs,
                        table,
                    )
                elif self.cross_slice_strategy == MarkerScoreCrossSliceStrategy.HIERARCHICAL_POOL:
                    marker_scores = compute_marker_scores_3d_from_cache_jax(
                        cache_for_window,
                        device_neighbors,
                        device_weights,
                        batch_size,
                        self.n_slices,
                        self.num_homogeneous_per_slice,
                        self.global_log_gmean,
                        self.global_expr_frac,
                        self.no_expression_fraction,
                        rank_minima,
                        stream_neighbors or stream_gpu,
                        stream_gpu,
                    )
                else:
                    marker_scores = compute_marker_scores_from_cache_jax(
                        cache_for_window,
                        device_neighbors,
                        device_weights,
                        batch_size,
                        neighbor_indices.shape[1],
                        self.global_log_gmean,
                        self.global_expr_frac,
                        self.no_expression_fraction,
                    )
                output = np.asarray(marker_scores, dtype=np.float16)[:actual_size]
                return batch_id, output, output_indices

            pending = deque()
            blocks = []

            def finish_one() -> None:
                nonlocal compute_future_wait_seconds, writer_queue_wait_seconds
                wait_started = time.perf_counter()
                batch_id, marker_scores, output_indices = pending.popleft().result()
                compute_future_wait_seconds += time.perf_counter() - wait_started
                self.writer.check_errors()
                progress.advance(progress_task)
                # Futures are drained in submission order. Only sequential
                # output can be combined, and never across cache windows.
                if write_group > 1:
                    blocks.append(marker_scores)
                    if len(blocks) < write_group and (
                        output_indices.stop < output_start + prepared.bounds.end
                    ):
                        return
                    marker_scores = (
                        np.concatenate(blocks, axis=0) if len(blocks) > 1 else blocks[0]
                    )
                    blocks.clear()
                    output_indices = slice(
                        output_indices.stop - len(marker_scores), output_indices.stop
                    )
                wait_started = time.perf_counter()
                self.writer.write_queue.put((batch_id, marker_scores, output_indices))
                writer_queue_wait_seconds += time.perf_counter() - wait_started

            for start in range(0, focal_cells, batch_size):
                end = min(start + batch_size, focal_cells)
                payload = (next_batch_id, start, end)
                next_batch_id += 1
                pending.append(compute_executor.submit(calculate_batch, payload))
                if len(pending) >= self.compute_pending_limit:
                    finish_one()
            while pending:
                finish_one()

        started = time.perf_counter()
        # Some low-level callers construct this calculator without invoking
        # __init__; keep the cache engine independently usable in that case.
        progress_console = getattr(self, "console", None) or Console()
        show_rich_output = getattr(self, "show_rich_output", is_interactive_output())
        with (
            MatrixRowReader(read_memmap) as rank_reader,
            Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=progress_console,
                disable=not show_rich_output,
                refresh_per_second=10,
            ) as progress,
        ):
            task = progress.add_task(
                f"[bold]{cell_type} (rank cache)[/bold]",
                total=total_batches,
            )
            with (
                ThreadPoolExecutor(max_workers=read_workers) as read_executor,
                ThreadPoolExecutor(max_workers=self.compute_workers) as compute_executor,
            ):
                compile_future = None
                precompile_3d = (
                    stream_v100
                    and windows[0].end >= _MIN_V100_STREAM_CELLS
                    and windows[0].end * neighbor_indices.shape[1] > cache_rows
                )
                precompile_flat = flat_gpu and n_focal_cells >= 1024
                if (precompile_flat or precompile_3d) and not jax.config.jax_disable_jit:
                    compile_future = compute_executor.submit(compile_first_window)
                if prefetch:
                    with ThreadPoolExecutor(max_workers=1) as prefetch_executor:
                        current = prepare_window(0, windows[0], read_executor)
                        next_future = None
                        for window_index, bounds in enumerate(windows):
                            if window_index:
                                if next_future is None:
                                    raise RuntimeError("Missing prefetched rank window")
                                current = next_future.result()
                            update_seconds = update_device_cache(current)
                            next_future = (
                                prefetch_executor.submit(
                                    prepare_window,
                                    window_index + 1,
                                    windows[window_index + 1],
                                    read_executor,
                                )
                                if window_index + 1 < len(windows)
                                else None
                            )
                            compute_window(current, compute_executor, progress, task)
                            total_unique_rows += current.mapping.unique_rows
                            total_new_rows += current.mapping.rows_to_read.size
                            total_retained_rows += current.mapping.retained_rows
                            total_read_seconds += current.read_seconds
                            total_read_bytes += current.read_bytes
                            total_remap_seconds += current.remap_seconds
                            total_update_seconds += update_seconds
                else:
                    for window_index, bounds in enumerate(windows):
                        current = prepare_window(window_index, bounds, read_executor)
                        update_seconds = update_device_cache(current)
                        compute_window(current, compute_executor, progress, task)
                        if cpu_slots is not None:
                            # compute_window drained every future into host
                            # scores. End the borrow before mutating slots.
                            device_cache.delete()
                            device_cache = None
                        total_unique_rows += current.mapping.unique_rows
                        total_new_rows += current.mapping.rows_to_read.size
                        total_retained_rows += current.mapping.retained_rows
                        total_read_seconds += current.read_seconds
                        total_read_bytes += current.read_bytes
                        total_remap_seconds += current.remap_seconds
                        total_update_seconds += update_seconds

        drain_started = time.perf_counter()
        self.writer.write_queue.join()
        writer_drain_seconds = time.perf_counter() - drain_started
        self.writer.check_errors()
        completed = self.writer.get_completed_count()
        if completed != total_writes or next_batch_id != total_batches:
            raise RuntimeError(
                f"Rank-cache marker scores: {completed}/{total_writes} writes, "
                f"{next_batch_id}/{total_batches} compute batches"
            )
        elapsed = time.perf_counter() - started
        cells_per_second = n_focal_cells / elapsed
        logger.info(
            f"Completed rank-cache marker scores for {cell_type}: {elapsed:.2f}s, "
            f"{cells_per_second:.0f} cells/s; unique/new/retained rows="
            f"{total_unique_rows}/{total_new_rows}/{total_retained_rows}, "
            f"remap/read/update={total_remap_seconds:.2f}/"
            f"{total_read_seconds:.2f}/{total_update_seconds:.2f}s"
        )
        logger.info(
            f"Marker pipeline waits for {cell_type}: "
            f"compute futures={compute_future_wait_seconds:.2f}s, "
            f"writer queue={writer_queue_wait_seconds:.2f}s, "
            f"writer drain={writer_drain_seconds:.2f}s; "
            f"output backend={getattr(self.writer, 'io_backend', 'in-memory')}. "
            "These are host wait times, not GPU kernel durations."
        )
        logger.info(
            f"Rank input for {cell_type}: {total_read_bytes / 1024**3:.2f} GiB read for "
            f"{total_new_rows * row_bytes / 1024**3:.2f} GiB selected; "
            f"{total_read_bytes / max(total_read_seconds, 1e-9) / 1024**2:.0f} MiB/s "
            "during cache loading (includes any page-cache hits)."
        )

    def _find_homogeneous_spots(
        self,
        adata: ad.AnnData,
        cell_type: str,
        annotation_key: str | None,
        coords: np.ndarray | None,
        emb_niche: np.ndarray,
        emb_indv: np.ndarray,
        slice_ids: np.ndarray | None,
        rank_shape: tuple[int, int],
        high_quality_mask: np.ndarray,
    ) -> tuple[OrderedRows, OrderedRows, np.ndarray] | None:
        """Return rank indices, cell weights and source rows in processing order.

        The neighbor matrices stay in ``adata`` only; the returned views read them
        in processing order.
        """
        # Get cells of this type, excluding NaN values
        if annotation_key is None:
            cell_mask = np.ones(adata.n_obs, dtype=bool)
        else:
            cell_mask = (adata.obs[annotation_key] == cell_type) & (
                adata.obs[annotation_key].notna()
            )
        cell_indices = np.where(cell_mask)[0]
        n_cells = len(cell_indices)

        # Check minimum cells
        min_cells = self.config.min_cells_per_type
        if n_cells < min_cells:
            logger.warning(f"Skipping {cell_type}: only {n_cells} cells (min: {min_cells})")
            return None

        logger.info(f"Processing {cell_type}: {n_cells} cells")

        # Build connectivity matrix
        logger.info("Building connectivity matrix...")
        neighbor_indices, cell_sims, niche_sims = (
            self.connectivity_builder.build_connectivity_matrix(
                coords=coords,
                emb_niche=emb_niche,
                emb_indv=emb_indv,
                cell_mask=cell_mask,
                high_quality_mask=high_quality_mask,
                slice_ids=slice_ids,
                k_central=self.config.spatial_neighbors,
                k_adjacent=self.config.adjacent_slice_spatial_neighbors,
                n_adjacent_slices=self.config.n_adjacent_slices,
            )
        )
        # Validate neighbor indices
        if neighbor_indices.size == 0:
            raise ValueError(f"No homogeneous-neighbor slots were generated for {cell_type}")
        max_valid_idx = rank_shape[0] - 1
        min_neighbor_idx = int(neighbor_indices.min())
        max_neighbor_idx = int(neighbor_indices.max())
        if min_neighbor_idx < -1 or max_neighbor_idx > max_valid_idx:
            raise IndexError(
                "Homogeneous-neighbor indices are outside the rank matrix: "
                f"observed=[{min_neighbor_idx}, {max_neighbor_idx}], "
                f"allowed=[-1, {max_valid_idx}]"
            )

        # Missing neighbors stay -1 in the saved matrices, never in rank indices.
        missing_count = 0
        if min_neighbor_idx < 0:
            block_rows = max(1, (1 << 20) // neighbor_indices.shape[1])
            for start in range(0, n_cells, block_rows):
                block = slice(start, start + block_rows)
                missing = neighbor_indices[block] < 0
                if np.any(cell_sims[block][missing] != 0):
                    raise ValueError(
                        "Invalid homogeneous neighbors must have zero marker-score weight"
                    )
                missing_count += int(missing.sum())

        counts = self._save_homogeneous_data_to_adata(
            adata=adata,
            neighbor_indices=neighbor_indices,
            cell_sims=cell_sims,
            niche_sims=niche_sims,
            cell_indices_sorted=cell_indices,
            has_real_niche_embedding=self.config.latent_representation_niche is not None,
        )
        # From here on the matrices are read from adata, the only copy.
        del neighbor_indices, cell_sims, niche_sims
        few_neighbors = np.count_nonzero(counts <= 5)
        if few_neighbors:
            logger.warning(
                f"Cell type {cell_type}: {few_neighbors} cells can't find enough homogeneous neighbors"
            )
        if missing_count:
            # The replacement has zero weight, so it only makes rank access safe.
            logger.info(
                f"Reading {missing_count} zero-weight missing-neighbor slots as focal rank rows"
            )

        def in_order(rows, row_map=None):
            return (
                OrderedRows(
                    adata.obsm["gsMap_homo_indices"], rows, missing_as_self=True, row_map=row_map
                ),
                OrderedRows(adata.obsm["gsMap_homo_cell_sims"], rows),
            )

        # Spatial locality gives better rank-row reuse than the sequential
        # central-neighbor walk and is orders of magnitude cheaper to construct.
        if coords is not None:
            logger.info("Ordering rows by spatial Morton signature...")
            if slice_ids is None:
                raise RuntimeError("Spatial ordering requires slice IDs")
            row_order = optimize_spatial_row_order(
                coords[cell_indices],
                slice_ids=slice_ids[cell_indices],
                dataset_type=self.config.dataset_type,
                z_scale=self.config.cross_slice_z_scale
                if self.config.n_adjacent_slices > 0
                else 1.0,
            )
        else:
            logger.info("Optimizing non-spatial row order for cache efficiency...")
            neighbor_indices, cell_sims = in_order(cell_indices)
            row_order = optimize_row_order_jax(
                neighbor_indices=neighbor_indices[:][:, : self.config.homogeneous_neighbors],
                cell_indices=cell_indices,
                neighbor_weights=cell_sims[:][:, : self.config.homogeneous_neighbors],
            )

        # Only the rank reader needs physical addresses. Saved neighbors and
        # marker-row metadata always refer to the original observations.
        rows = cell_indices[row_order]
        return *in_order(rows, getattr(self, "_rank_rows", None)), rows

    def _save_homogeneous_data_to_adata(
        self,
        adata: ad.AnnData,
        neighbor_indices: np.ndarray,
        cell_sims: np.ndarray,
        niche_sims: np.ndarray | None,
        cell_indices_sorted: np.ndarray,
        has_real_niche_embedding: bool,
    ) -> np.ndarray:
        """Write neighbors to the supplied observation rows and return their valid counts."""
        matrices = {
            "gsMap_homo_indices": (neighbor_indices, -1),
            "gsMap_homo_cell_sims": (cell_sims, 0),
        }
        # Only store niche_sims if niche embedding was provided (not dummy)
        if has_real_niche_embedding and niche_sims is not None:
            matrices["gsMap_homo_niche_sims"] = (niche_sims, 0)
        for key, (values, missing) in matrices.items():
            stored = adata.obsm.get(key)
            if len(cell_indices_sorted) == adata.n_obs:
                # The cells are in observation order, so the result needs no copy.
                stored = values
            else:
                if stored is None or stored.shape[1] != values.shape[1]:
                    stored = np.full((adata.n_obs, values.shape[1]), missing, dtype=values.dtype)
                stored = assign_rows_without_overflow(stored, cell_indices_sorted, values)
            adata.obsm[key] = stored

        # Niche values are selected by the *cell* weights, not their own sign.
        counts, cells, niches = _neighbor_statistics(
            cell_sims, niche_sims if has_real_niche_embedding else None
        )
        columns = {
            "gsMap_homo_neighbor_count": (counts, 0),
            "gsMap_homo_cell_sims_median": (cells, np.nan),
        }
        if has_real_niche_embedding:
            columns["gsMap_homo_niche_sims_median"] = (
                np.nan if niches is None else niches,
                np.nan,
            )
        for key, (values, missing) in columns.items():
            column = (
                adata.obs[key].to_numpy(copy=True)
                if key in adata.obs
                else np.full(adata.n_obs, missing)
            )
            column[cell_indices_sorted] = values
            adata.obs[key] = column
        return counts

    def _calculate_marker_scores_by_cell_type(
        self,
        adata: ad.AnnData,
        cell_type: str,
        coords: np.ndarray | None,
        emb_niche: np.ndarray,
        emb_indv: np.ndarray,
        annotation_key: str | None,
        slice_ids: np.ndarray | None = None,
        high_quality_mask: np.ndarray = None,
    ) -> None:
        """Find homogeneous neighbors and score one cell type."""

        # Find homogeneous spots
        prepared = self._find_homogeneous_spots(
            adata,
            cell_type,
            annotation_key,
            coords,
            emb_niche,
            emb_indv,
            slice_ids,
            self.rank_shape,
            high_quality_mask,
        )
        if prepared is None:
            return

        neighbor_indices, cell_sims, cell_indices_sorted = prepared
        marker_rows = self.marker_row_writer.append(cell_indices_sorted)
        self._calculate_marker_scores_with_rank_cache(
            cell_type,
            neighbor_indices,
            cell_sims,
            marker_rows,
        )

    def calculate_marker_scores(
        self,
        adata_path: str,
        rank_memmap_path: str | Path | MemMapDense,
        mean_frac_path: str,
        output_path: str | Path | None = None,
    ) -> str | Path:
        """
        Main execution function for marker score calculation

        Args:
            adata_path: Path to concatenated latent adata
            rank_memmap_path: Path to rank memory map
            mean_frac_path: Path to mean expression fraction parquet
            output_path: Optional output path for marker scores

        Returns:
            Path to output marker score memory map file
        """
        logger.info("Starting marker score calculation...")
        self.console = Console()
        self.show_rich_output = is_interactive_output()

        if self.show_rich_output:
            self.console.print(
                Panel.fit(
                    "[bold cyan]Marker Score Calculation Stage[/bold cyan]",
                    subtitle="gsMap Stage 2",
                    border_style="cyan",
                )
            )

        # Use config path if not specified
        if output_path is None:
            output_path = Path(self.config.marker_scores_memmap_path)
        else:
            output_path = Path(output_path)

        rank_memmap = None
        output_memmap = None
        self.marker_row_writer = None
        self.writer = None
        completed = False
        try:
            # Load all input data
            (
                adata,
                rank_memmap,
                global_log_gmean,
                global_expr_frac,
                n_cells,
                n_genes,
                high_quality_mask,
            ) = self._load_input_data(adata_path, rank_memmap_path, mean_frac_path)

            # Initialize output memory map
            output_memmap = MemMapDense(
                output_path,
                shape=(n_cells, n_genes),
                dtype=np.float16,  # Use float16 to save memory
                mode="w",
                # ParallelMarkerScoreWriter owns output writes. Starting the
                # MemMapDense asynchronous pool here creates idle duplicate threads.
                num_write_workers=0,
                tmp_dir=self.config.memmap_tmp_dir,
            )
            output_memmap.start_marker_mirror()
            self.marker_row_writer = SequentialMarkerRowWriter(output_path, n_cells)

            # Get cell types to process
            cell_types = self._get_cell_types(adata)
            annotation_key = self.config.annotation
            self._clear_homogeneous_outputs(adata)

            # Display summary
            self._display_input_summary(adata, cell_types, n_cells, n_genes)

            # Prepare embeddings and initialize the bounded processing pipeline.
            coords, emb_niche, emb_indv, slice_ids = self._prepare_embeddings(adata)
            # The input file still has these; keep only the normalized matrices.
            source_arrays = list(adata.obsm)
            for key in source_arrays:
                del adata.obsm[key]
            self._initialize_pipeline(
                rank_memmap,
                output_memmap,
                global_log_gmean,
                global_expr_frac,
            )

            # Process each cell type. Marker output is contiguous in this
            # processing order; the companion permutation preserves alignment
            # to the unchanged concatenated AnnData.
            for cell_type in cell_types:
                self.writer.flush_scratch_before_search(self.marker_row_writer.cursor)
                self._calculate_marker_scores_by_cell_type(
                    adata,
                    cell_type,
                    coords,
                    emb_niche,
                    emb_indv,
                    annotation_key,
                    slice_ids,
                    high_quality_mask,
                )

            # Surface background failures before publishing either the row
            # permutation or the completed marker memmap.
            logger.info("Closing the marker-score writer...")
            self.writer.close()
            # Do not replace the observation metadata or publish scores for
            # an incomplete project-side rank checkpoint.
            rank_memmap.finish_copy()

            logger.info(f"Saving updated AnnData with homogeneous spot matrices to {adata_path}")
            # This file was already published by the rank step; replace it atomically so
            # an interrupted write cannot leave a truncated file that later runs trust.
            from gsMap.utils.atomic_io import atomic_output

            with atomic_output(adata_path) as temporary:
                adata.write_h5ad(temporary)
                with h5py.File(adata_path, "r") as source, h5py.File(temporary, "a") as target:
                    for key in source_arrays:
                        source.copy(f"obsm/{key}", target["obsm"], name=key)
            row_layout = self.marker_row_writer.finalize()
            output_memmap.publish(
                metadata_updates={
                    "marker_score_layout_version": MARKER_SCORE_LAYOUT_VERSION,
                    "row_layout": row_layout,
                }
            )
            hook = marker_publish_hook.get()
            if output_memmap.using_tmp and hook is not None:
                hook(output_memmap)
            output_memmap.close()
            completed = True
        finally:
            # Cleanup must also run for JAX errors, asynchronous writer errors,
            # failed AnnData writes, and user interrupts. Never publish a partial
            # marker matrix or leave scratch mappings/background threads alive.
            if not completed:
                cleanup_actions = []
                if self.writer is not None:
                    cleanup_actions.append(("marker writer", self.writer.abort))
                if self.marker_row_writer is not None:
                    cleanup_actions.append(("row-layout writer", self.marker_row_writer.abort))
                    if self.marker_row_writer.finalized:
                        cleanup_actions.append(
                            (
                                "published row layout",
                                lambda: self.marker_row_writer.final_path.unlink(missing_ok=True),
                            )
                        )
                if output_memmap is not None:
                    cleanup_actions.append(("marker memmap", output_memmap.abort))
                for label, cleanup in cleanup_actions:
                    try:
                        cleanup()
                    except Exception as cleanup_error:  # noqa: BLE001
                        logger.error(f"Failed to clean up {label}: {cleanup_error}")
            if rank_memmap is not None:
                try:
                    rank_memmap.close()
                except Exception as cleanup_error:
                    if completed:
                        raise
                    logger.error(f"Failed to close rank memmap: {cleanup_error}")

        if self.show_rich_output:
            self.console.print(
                Panel.fit(
                    "[bold green]✓ Marker score calculation complete![/bold green]",
                    border_style="green",
                )
            )

        logger.info(f"Results saved to {output_path}")

        return str(output_path)
