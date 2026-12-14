from types import SimpleNamespace

import numpy as np

from gsMap.config import DatasetType, LatentToGeneConfig, MarkerScoreCrossSliceStrategy
from gsMap.latent2gene import marker_scores
from gsMap.latent2gene.marker_scores import (
    _automatic_cached_marker_batch_size,
    compute_marker_scores_3d_from_cache_jax,
    compute_marker_scores_3d_hierarchical_pool_jax,
    compute_marker_scores_from_cache_jax,
    compute_marker_scores_jax,
)


def test_single_window_gpu_cache_reuses_shapes_with_bounded_padding():
    padded = marker_scores._single_window_cache_rows
    row_bytes = 16_328 * 2
    assert padded(2050, 8192, row_bytes, flat_gpu=True) == 4096
    assert padded(3500, 8192, row_bytes, flat_gpu=True) == 4096
    assert padded(2050, 3000, row_bytes, flat_gpu=True) == 3000
    assert padded(2050, 8192, row_bytes, flat_gpu=False) == 3072
    for rows in (1, 1025, 2048):
        assert padded(rows, 8192, row_bytes, flat_gpu=True) == padded(
            rows, 8192, row_bytes, flat_gpu=False
        )
    for size in (2, 50_000, 150_000_000):
        result = padded(4097, 8192, size, flat_gpu=True)
        assert result >= 4097
        assert (result - 4097) * size < 128 << 20


def test_flat_cpu_lookup_matches_normalized_weight_gate_and_full_dot():
    import jax
    import pytest

    if jax.config.jax_platforms and "cpu" not in jax.config.jax_platforms.split(","):
        pytest.skip("CPU-only log-rank table")
    rng = np.random.default_rng(182)
    with jax.default_device(jax.devices("cpu")[0]):
        gm = rng.uniform(8, 9.3, 513).astype("f")
        gf = rng.random(len(gm), dtype=np.float32)
        ranks = rng.uniform(7, 10, (98, len(gm))).astype("f2")
        ranks[:, 0] = 7
        ranks[0, 1] = 7
        ranks[1, 1] = 10
        gm[1], gf[1] = 8, 0.75
        table = marker_scores._cpu_score_table(gm)
        for k in (1, 3, 21, 32):
            idx = rng.integers(0, len(ranks), (9, k), dtype=np.int32)
            w = rng.random(idx.shape).astype("f2")
            w[0] = 0
            if k >= 3:
                idx[1], w[1] = 0, np.nextafter(np.float16(0), np.float16(1))
                idx[1, :3], w[1, :3] = 1, 1
            expected = compute_marker_scores_from_cache_jax(ranks, idx, w, 9, k, gm, gf)
            scores = marker_scores._score_from_table(
                ranks,
                idx,
                w,
                ranks.min(axis=1),
                (9, 1, k),
                gm,
                marker_scores._minimum_expression_counts(k, gf),
                table,
            )
            np.testing.assert_array_equal(scores, expected)


def test_cached_standard_kernel_matches_direct_kernel_exactly():
    ranks = np.log1p(np.arange(8 * 6, dtype=np.float16).reshape(8, 6))
    local_neighbors = np.array([[0, 2, 1], [3, 1, 2]], dtype=np.int32)
    weights = np.array([[0.5, 0.3, 0.2], [0.25, 0.25, 0.5]], dtype=np.float16)
    global_mean = np.zeros(6, dtype=np.float32)
    global_fraction = np.zeros(6, dtype=np.float32)

    direct = compute_marker_scores_jax(
        ranks[local_neighbors.reshape(-1)],
        weights,
        2,
        3,
        global_mean,
        global_fraction,
        False,
    )
    cached = compute_marker_scores_from_cache_jax(
        ranks,
        local_neighbors,
        weights,
        2,
        3,
        global_mean,
        global_fraction,
        False,
    )

    assert np.array_equal(np.asarray(cached), np.asarray(direct))


def test_cached_hierarchical_kernel_matches_direct_kernel_exactly():
    ranks = np.log1p(np.arange(9 * 6, dtype=np.float16).reshape(9, 6))
    local_neighbors = np.array([[0, 2, 1, 4], [3, 1, 2, 5]], dtype=np.int32)
    weights = np.array([[0.5, 0.5, 0.75, 0.25], [0.25, 0.75, 0.6, 0.4]], dtype=np.float16)
    global_mean = np.zeros(6, dtype=np.float32)
    global_fraction = np.zeros(6, dtype=np.float32)

    direct = compute_marker_scores_3d_hierarchical_pool_jax(
        ranks[local_neighbors.reshape(-1)],
        weights,
        2,
        2,
        2,
        global_mean,
        global_fraction,
        False,
    )
    cached = compute_marker_scores_3d_from_cache_jax(
        ranks,
        local_neighbors,
        weights,
        2,
        2,
        2,
        global_mean,
        global_fraction,
        False,
    )

    assert np.array_equal(np.asarray(cached), np.asarray(direct))

    with_minima = compute_marker_scores_3d_from_cache_jax(
        ranks,
        local_neighbors,
        weights,
        2,
        2,
        2,
        global_mean,
        global_fraction,
        False,
        ranks.min(axis=1),
    )
    np.testing.assert_array_equal(with_minima, direct)


def test_streamed_cpu_hierarchical_reduction_handles_missing_slices_and_ties():
    import jax
    import pytest

    platforms = jax.config.jax_platforms
    if platforms and "cpu" not in platforms.split(","):
        pytest.skip("CPU-only reduction requires a JAX CPU backend")

    rng = np.random.default_rng(20261212)
    with jax.default_device(jax.devices("cpu")[0]):
        for slices, k in [(3, 2), (17, 21), (5, 32)]:
            ranks = np.log1p(rng.integers(0, 500, (97, 257))).astype(np.float16)
            ranks[:, :10] = 0
            indices = rng.integers(0, len(ranks), (5, slices * k), dtype=np.int32)
            weights = rng.random(indices.shape).astype(np.float16)
            weights[:, :k] = 0
            weights[0] = 0
            weights[1, ::2] = 0
            args = (
                ranks,
                indices,
                weights,
                len(indices),
                slices,
                k,
                ranks.mean(axis=0, dtype=np.float32),
                rng.random(257, dtype=np.float32),
                False,
                ranks.min(axis=1),
            )
            reference = compute_marker_scores_3d_from_cache_jax(*args)
            streamed = compute_marker_scores_3d_from_cache_jax(*args, stream_neighbors=True)
            np.testing.assert_array_equal(streamed, reference)


def test_expression_cutoffs_match_original_for_all_half_fraction_boundaries():
    import jax.numpy as jnp

    k = 32
    n = jnp.arange(k + 1)[:, None]
    expressed = jnp.arange(k + 1, dtype=jnp.int32)[None, :]
    valid = np.asarray(expressed <= n)
    fractions = np.asarray(jnp.where(n > 0, expressed.astype(jnp.float16) / n, 0.0))
    boundaries = np.unique(fractions[valid]).astype(np.float32)
    genes = np.r_[
        boundaries,
        np.nextafter(boundaries, np.float32(-np.inf)),
        np.nextafter(boundaries, np.float32(np.inf)),
        np.float32(np.nan),
    ]
    cutoffs = np.asarray(marker_scores._minimum_expression_counts(k, genes))
    for neighbors in range(k + 1):
        possible = np.arange(neighbors + 1)
        expected = fractions[neighbors, possible, None] > genes
        np.testing.assert_array_equal(possible[:, None] >= cutoffs[neighbors], expected)


def _assert_short_window_pooling(actual, reference, offsets, sums, table):
    # The short-window kernel adds sections in order. Check this independently
    # of XLA's reduction tree, including missing slices and post-mean clipping.
    offsets = np.asarray(offsets)
    valid = (np.asarray(sums) != 0) & ~np.isnan(offsets)
    indices = np.clip(np.nan_to_num(offsets), 0, len(table) - 1).astype(np.int32)
    values = np.where(valid, np.asarray(table)[indices], 0.0)
    total = np.add.accumulate(values, axis=1, dtype=np.float32)[:, -1]
    mean = total / np.maximum(valid.sum(axis=1), 1).astype(np.float32)
    sequential = np.minimum(mean, np.finfo(np.float16).max).astype(np.float16)
    np.testing.assert_array_equal(np.asarray(actual), sequential, strict=True)

    # JAX 0.12.1 can reassociate the float32 nanmean. Only allow adjacent
    # float16 results at rounding boundaries, never a change in the zero mask.
    np.testing.assert_array_equal(actual == 0, reference == 0)
    np.testing.assert_array_max_ulp(np.asarray(actual), np.asarray(reference), maxulp=1)


def test_cpu_table_pooling_matches_nanmean_for_short_and_wide_windows():
    import jax
    import jax.numpy as jnp
    import pytest

    platforms = jax.config.jax_platforms
    if platforms and "cpu" not in platforms.split(","):
        pytest.skip("CPU-only log-rank table")

    @jax.jit
    def reference(offsets, sums, table):
        scores = jnp.take(table, offsets.astype(jnp.int32), mode="clip")
        scores = jnp.where(jnp.isnan(offsets), jnp.nan, scores)
        return marker_scores._average_slice_scores(scores, sums)

    rng = np.random.default_rng(50)
    with jax.default_device(jax.devices("cpu")[0]):
        table = rng.uniform(0, 5000, 8192).astype(np.float32)
        table[0], table[-1] = 0, np.inf
        for sections in (3, 17, 33):
            offsets = rng.integers(-100, 8191, (7, sections, 4097)).astype(np.float32)
            offsets[:, :, 0] = np.nan
            offsets[:, 1::2, 1] = np.nan
            offsets[:, :, 2] = 10000
            sums = rng.integers(0, 4, (7, sections, 1)).astype(np.float16)
            sums[-1] = 0
            expected = reference(offsets, sums, table)
            actual = marker_scores._pool_table_scores(offsets, sums, table)
            if sections <= 17:
                _assert_short_window_pooling(actual, expected, offsets, sums, table)
            else:
                np.testing.assert_array_equal(actual, expected)


def test_score_lookup_uses_exact_float_grid_and_preserves_saturation_and_missing_slices():
    import jax
    import pytest

    platforms = jax.config.jax_platforms
    if platforms and "cpu" not in platforms.split(","):
        pytest.skip("CPU-only log-rank table")

    # The score is discontinuous between a negative delta and exactly zero.
    gm = np.array([8, 8 + 2**-20, 8, 8, 8, 8, 8, 8], dtype=np.float32)
    with jax.default_device(jax.devices("cpu")[0]):
        table = marker_scores._cpu_score_table(gm)
        assert table.shape == (3 * 2**20 + 2,)
        assert np.isinf(np.asarray(table[-1]))
        ranks = np.array(
            [[8, 8, 8.03125, 9, 10, 11, 12, 6], [8.5, 8, 9, 8, 8, 8, 8, 6]], dtype=np.float16
        )
        idx = np.array([[0, 0, 1], [0, 1, 1]], dtype=np.int32)
        weights = np.array([[1, 0, 0], [0, 0, 0]], dtype=np.float16)
        gf = np.zeros(len(gm), dtype=np.float32)
        minima = ranks.min(axis=1)
        offsets, sums = marker_scores._slice_score_offsets(
            ranks,
            idx,
            weights,
            minima,
            (2, 3, 1),
            gm,
            marker_scores._minimum_expression_counts(1, gf),
        )
        scores = np.asarray(marker_scores._pool_table_scores(offsets, sums, table))
        expected = compute_marker_scores_3d_from_cache_jax(
            ranks, idx, weights, 2, 3, 1, gm, gf, False, minima, True
        )
        np.testing.assert_array_equal(scores, expected)
        assert scores[0, 0] > 0
        assert scores[0, 1] == 0
        assert np.all(scores[0, 4:7] == 65504)
        assert scores[0, 7] == 0
        assert not scores[1].any()

        # Include both sub-grid negatives and arbitrary float32 means above
        # 8, varying missing slots, and a slice where every weight is zero.
        rng = np.random.default_rng(1337)
        shape = (7, 17, 21)
        gm = rng.uniform(8, 9.5, 513).astype(np.float32)
        ranks = rng.uniform(7, 11, (101, len(gm))).astype(np.float16)
        gf = rng.random(len(gm), dtype=np.float32)
        ranks[:, :6] = np.float16(7)
        idx = rng.integers(0, len(ranks), (shape[0], shape[1] * shape[2]), dtype=np.int32)
        weights = rng.random(idx.shape).astype(np.float16)
        weights[:, : shape[2]] = 0
        weights[0] = 0
        weights[2, 1::2] = 0
        minima = ranks.min(axis=1)
        cutoffs = marker_scores._minimum_expression_counts(21, gf)
        scores = marker_scores._score_from_table(
            ranks, idx, weights, minima, shape, gm, cutoffs, table
        )
        expected = compute_marker_scores_3d_from_cache_jax(
            ranks, idx, weights, *shape, gm, gf, False, minima, True
        )
        offsets, sums = marker_scores._slice_score_offsets(
            ranks, idx, weights, minima, shape, gm, cutoffs
        )
        _assert_short_window_pooling(scores, expected, offsets, sums, table)


def test_score_lookup_falls_back_without_an_exact_grid():
    for value in [np.nan, np.inf, np.nextafter(np.float32(8), np.float32(0))]:
        assert marker_scores._cpu_score_table(np.array([value], dtype=np.float32)) is None
    assert marker_scores._cpu_score_table(np.array([8.0], dtype=np.float64)) is None


def test_wide_v100_batch_adjustment_is_limited_to_hierarchical_gathers():
    def auto(genes, hierarchical=True):
        return _automatic_cached_marker_batch_size(
            genes, np.float16, 357, "Tesla V100-SXM2-32GB", hierarchical=hierarchical
        )

    assert auto(15_201) == 25
    assert auto(15_201, False) == 10
    assert auto(30_000) == 10
    assert auto(1_000) == auto(1_000, False)


def test_cached_batch_size_uses_a100_specific_measured_target():
    assert _automatic_cached_marker_batch_size(12_253, np.float16, 100, "NVIDIA A100") == 200
    assert _automatic_cached_marker_batch_size(12_253, np.float16, 100, "NVIDIA A40") == 50
    assert _automatic_cached_marker_batch_size(12_253, np.float16, 100, "cpu") == 50


def test_global_pool_sizes_flat_gather_for_all_sections(monkeypatch):
    config = object.__new__(LatentToGeneConfig)
    config.dataset_type = DatasetType.SPATIAL_3D
    config.cross_slice_marker_score_strategy = MarkerScoreCrossSliceStrategy.GLOBAL_POOL
    config.homogeneous_neighbors = 21
    config.n_adjacent_slices = 8
    config.mkscore_batch_size = 0
    ranks = SimpleNamespace(shape=(1, 12_253), dtype=np.float16, memmap=None)
    monkeypatch.setattr(marker_scores, "set_memmap_advice", lambda *args: None)
    monkeypatch.setattr(marker_scores, "ParallelMarkerScoreWriter", lambda *a, **kw: None)
    calculator = marker_scores.MarkerScoreCalculator(config)
    calculator._initialize_pipeline(ranks, None, np.zeros(12_253), np.ones(12_253))
    kind = marker_scores.jax.devices()[0].device_kind
    assert calculator.marker_batch_size == _automatic_cached_marker_batch_size(
        12_253, np.float16, 21 * 17, kind
    )
    assert calculator.cross_slice_strategy is None
