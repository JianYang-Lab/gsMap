from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gsMap.config import MarkerScoreCrossSliceStrategy
from gsMap.latent2gene.marker_scores import (
    MarkerScoreCalculator,
    _marker_write_plan,
    _stream_slice_stats,
    compute_marker_scores_3d_from_cache_jax,
    compute_marker_scores_from_cache_jax,
)


@pytest.mark.parametrize("half_products", [False, True])
def test_streaming_precision_and_masked_rows(half_products):
    cache = jnp.array([[8.7, 9.125, 8.25], [8.25, 8.625, 8.9], [8.5, 8.3, 9.6]], dtype=jnp.float16)
    indices = jnp.array([[0, 1, 2, 0, 0, 0]])
    weights = jnp.array([[1, 3, 3, 0, 0, 0]], dtype=jnp.float16)
    total, sums, fraction = _stream_slice_stats(
        cache, indices, weights, cache.min(axis=1), (1, 2, 3), half_products=half_products
    )
    precision = np.float16 if half_products else np.float32
    normalized = np.asarray(weights[0, :3] / 7).astype(precision)
    products = np.asarray(cache).astype(precision) * normalized[:, None]
    expected = products.sum(axis=0, dtype=np.float32).astype(np.float16)
    np.testing.assert_array_equal(total[0, 0], expected)
    np.testing.assert_array_equal(total[0, 1], 0)
    np.testing.assert_array_equal(sums.ravel(), [7, 0])
    np.testing.assert_allclose(fraction[0, 0], 2 / 3, atol=5e-4)
    np.testing.assert_array_equal(fraction[0, 1], 0)


def test_grouped_marker_write_plan_bounds_memory():
    output = SimpleNamespace(
        using_tmp=False, filesystem_type="lustre", shape=(200000, 15201), dtype=np.float16
    )
    group, capacity = _marker_write_plan(output, 25, 2, 20)
    assert group == 4
    assert capacity > 0
    assert group * (capacity + 2 + 2) <= 20 + 2
    assert _marker_write_plan(output, 200, 2, 20) == (1, 20)
    assert _marker_write_plan(output, 25, 2, 1) == (1, 1)
    output.using_tmp = True
    assert _marker_write_plan(output, 25, 2, 20) == (1, 20)
    output.using_tmp = False
    output.filesystem_type = "ext4"
    assert _marker_write_plan(output, 25, 2, 20) == (1, 20)


class _ImmediateWriteQueue:
    def __init__(self, writer):
        self.writer = writer

    def put(self, item):
        _, marker_scores, cell_indices = item
        self.writer.output[cell_indices] = marker_scores
        self.writer.completed += 1

    def join(self):
        return None


class _Writer:
    def __init__(self, shape):
        self.output = np.zeros(shape, dtype=np.float16)
        self.completed = 0
        self.write_queue = _ImmediateWriteQueue(self)

    def reset_for_cell_type(self, cell_type):
        del cell_type
        self.completed = 0

    def check_errors(self):
        return None

    def get_completed_count(self):
        return self.completed


@pytest.mark.parametrize(
    "cache_rows", [3, 5, 4096], ids=["multiple-windows", "one-window", "padded-window"]
)
@pytest.mark.parametrize(("prefetch", "retain"), [(False, False), (True, True), (False, True)])
@pytest.mark.parametrize(
    ("output_rows", "expected_rows"),
    [
        (np.asarray([2, 0, 3, 1], dtype=np.int64), np.asarray([2, 0, 3, 1])),
        (slice(1, 5), np.arange(1, 5)),
    ],
    ids=["indexed-output", "sequential-output"],
)
def test_unified_rank_cache_matches_full_rank_matrix(
    cache_rows,
    prefetch,
    retain,
    output_rows,
    expected_rows,
):
    ranks = np.asarray(
        [
            [0.10, 0.20, 0.30],
            [0.15, 0.25, 0.35],
            [0.20, 0.30, 0.40],
            [0.25, 0.35, 0.45],
            [0.30, 0.40, 0.50],
        ],
        dtype=np.float16,
    )
    neighbors = np.asarray([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int32)
    weights = np.ones(neighbors.shape, dtype=np.float16)

    calculator = object.__new__(MarkerScoreCalculator)
    calculator.rank_values = ranks
    calculator.rank_shape = ranks.shape
    calculator.rank_dtype = ranks.dtype
    calculator.writer = _Writer(ranks.shape)
    calculator._write_group = 3
    calculator.marker_batch_size = 1
    calculator.rank_read_workers = 2
    calculator.compute_workers = 2
    calculator.compute_pending_limit = 2
    calculator.cross_slice_strategy = None
    calculator.n_slices = 1
    calculator.num_homogeneous_per_slice = 2
    calculator.global_log_gmean = jnp.zeros(ranks.shape[1], dtype=jnp.float32)
    calculator.global_expr_frac = jnp.zeros(ranks.shape[1], dtype=jnp.float32)
    calculator.no_expression_fraction = True
    calculator.cell_type_rank_cache_limit_bytes = (
        cache_rows * ranks.shape[1] * ranks.dtype.itemsize
    )
    calculator.rank_window_prefetch = prefetch
    calculator.rank_window_adjacent_retention = retain

    calculator._calculate_marker_scores_with_rank_cache(
        "synthetic",
        neighbors,
        weights,
        output_rows,
    )

    expected_in_trace_order = np.asarray(
        compute_marker_scores_from_cache_jax(
            jax.device_put(ranks),
            jax.device_put(neighbors),
            jax.device_put(weights),
            neighbors.shape[0],
            neighbors.shape[1],
            calculator.global_log_gmean,
            calculator.global_expr_frac,
            True,
        ),
        dtype=np.float16,
    )
    expected = np.zeros_like(ranks)
    expected[expected_rows] = expected_in_trace_order

    assert np.array_equal(calculator.writer.output, expected)
    assert calculator.writer.completed == (2 if isinstance(output_rows, slice) else 4)


@pytest.mark.parametrize("prefetch", [True, False])
def test_hierarchical_rank_minima_follow_reused_slots(prefetch):
    rng = np.random.default_rng(47)
    ranks = rng.random((8, 19)).astype(np.float16)
    # Each successive window retains two rows but overwrites the other slots.
    neighbors = np.arange(6, dtype=np.int32)[:, None] + np.arange(3, dtype=np.int32)
    weights = np.ones_like(neighbors, dtype=np.float16)
    weights[3, 2] = 0
    calc = object.__new__(MarkerScoreCalculator)
    calc.rank_values = ranks
    calc.rank_shape = ranks.shape
    calc.rank_dtype = ranks.dtype
    calc.writer = _Writer((len(neighbors), ranks.shape[1]))
    calc.marker_batch_size = 3
    calc.rank_read_workers = calc.compute_workers = calc.compute_pending_limit = 2
    calc.cross_slice_strategy = MarkerScoreCrossSliceStrategy.HIERARCHICAL_POOL
    calc.n_slices = 3
    calc.num_homogeneous_per_slice = 1
    calc.global_log_gmean = jnp.zeros(ranks.shape[1], dtype=jnp.float32)
    calc.global_expr_frac = jnp.zeros_like(calc.global_log_gmean)
    calc.no_expression_fraction = False
    calc.cell_type_rank_cache_limit_bytes = 4 * ranks.strides[0]
    calc.rank_window_prefetch = prefetch
    calc.rank_window_adjacent_retention = True
    calc._calculate_marker_scores_with_rank_cache(
        "synthetic", neighbors, weights, slice(0, len(neighbors))
    )
    reference = compute_marker_scores_3d_from_cache_jax(
        ranks,
        neighbors,
        weights,
        len(neighbors),
        3,
        1,
        calc.global_log_gmean,
        calc.global_expr_frac,
    )
    np.testing.assert_array_equal(calc.writer.output, reference)
