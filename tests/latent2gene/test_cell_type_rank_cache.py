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
            ranks, idx, weights, minima, (2, 3, 1), gm, gf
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
        offsets, sums = marker_scores._slice_score_offsets(
            ranks, idx, weights, minima, shape, gm, gf
        )
        expected = compute_marker_scores_3d_from_cache_jax(
            ranks, idx, weights, *shape, gm, gf, False, minima, True
        )
        np.testing.assert_array_equal(
            marker_scores._pool_table_scores(offsets, sums, table), expected
        )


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
