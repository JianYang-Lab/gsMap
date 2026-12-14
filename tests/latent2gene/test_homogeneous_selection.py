from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gsMap.latent2gene import connectivity
from gsMap.latent2gene.connectivity import (
    _find_homogeneous_3d_memory_efficient,
    _find_homogeneous_spot_dual_embedding_batch_jit,
    find_spatial_neighbors_with_slices,
)


@pytest.mark.parametrize("per_slice", [True, False])
def test_streamed_connectivity_keeps_full_section_pools(monkeypatch, per_slice):
    rng = np.random.default_rng(11)
    slices = np.array([1, 2, 4, 1, 2, 4, 1, 2, 4, 1, 2, 4])
    config = SimpleNamespace(
        dataset_type=connectivity.DatasetType.SPATIAL_3D,
        homogeneous_selection_mode=connectivity.HomogeneousSelectionMode.SOFT_PRIORITY,
        fix_cross_slice_homogenous_neighbors=per_slice,
        homogeneous_neighbors=1,
        total_homogeneous_neighbor_per_cell=3,
        cell_embedding_similarity_threshold=0.0,
        spatial_domain_similarity_threshold=0.6,
        find_homogeneous_batch_size=4,
    )
    builder = connectivity.ConnectivityMatrixBuilder(config)
    data = dict(
        coords=rng.random((12, 2)),
        emb_indv=rng.random((12, 5)),
        emb_niche=rng.random((12, 4)),
        cell_mask=np.arange(12) != 6,
        high_quality_mask=np.arange(12) % 4 != 0,
        slice_ids=slices,
        k_central=3,
        k_adjacent=2,
        n_adjacent_slices=1,
    )
    monkeypatch.setattr(connectivity, "jax", SimpleNamespace(default_backend=lambda: "cpu"))
    expected = builder._build_spatial_connectivity(**data)
    # Force two buffers of 3 rows each, a short tail and coalesced adjacent slots.
    monkeypatch.setattr(connectivity, "available_cpu_count", lambda: 4)
    monkeypatch.setattr(connectivity, "_CANDIDATE_BYTES", 2 * 3 * 7 * 4)
    monkeypatch.setattr(connectivity, "jax", SimpleNamespace(default_backend=lambda: "gpu"))
    actual = builder._build_spatial_connectivity(**data)
    for ref, result in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(result, ref)


def test_block_prefetch_propagates_search_errors_and_joins_on_close():
    from threading import Event

    finished = Event()

    def blocks():
        yield 1
        finished.set()
        raise ValueError("search failed")

    stream = connectivity._prefetch_spatial_blocks(blocks())
    assert next(stream) == 1
    with pytest.raises(ValueError, match="search failed"):
        next(stream)
    finished.clear()
    stream = connectivity._prefetch_spatial_blocks(blocks())
    assert next(stream) == 1
    stream.close()
    assert finished.is_set()


@pytest.mark.parametrize("selection", ["ordinal", "physical_window"])
def test_parallel_section_queries_preserve_ties_sparse_neighbors_and_short_tail(
    monkeypatch, selection
):
    rng = np.random.default_rng(1047)
    count = 2053
    slices = rng.choice([0, 1, 2, 6, 7], count)
    # Intentionally tied physical coordinates and interleaved section rows.
    coords = np.column_stack((rng.integers(0, 8, (count, 2)), slices))
    high_quality = rng.random(count) > 0.7
    data = dict(
        coords=coords,
        slice_ids=slices,
        high_quality_cell_mask=high_quality,
        k_central=65,
        k_adjacent=50,
        n_adjacent_slices=2,
        cross_slice_selection_mode=selection,
        cross_slice_max_distance=1.5,
    )
    cell, niche = [rng.normal(size=(count, 13)).astype(np.float16) for _ in range(2)]

    def run(workers):
        monkeypatch.setattr(connectivity, "available_cpu_count", lambda: workers)
        neighbors, _ = find_spatial_neighbors_with_slices(**data)
        scores = _find_homogeneous_3d_memory_efficient(
            niche, cell, neighbors, niche, cell, 7, 65, 50, 2, 0.0, 0.6, False, 100
        )
        return neighbors, *scores

    for ref, actual in zip(run(1), run(4), strict=True):
        np.testing.assert_array_equal(actual, ref)


def _selection_fixture() -> tuple[np.ndarray, ...]:
    query_niche = np.asarray([[1.0, 0.0]], dtype=np.float32)
    query_cell = np.asarray([[1.0, 0.0]], dtype=np.float32)
    spatial_neighbors = np.asarray([[0, 1, 2, 3]], dtype=np.int32)
    all_niche = np.asarray(
        [
            [0.0, 1.0],
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    all_cell = np.asarray(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.6, 0.8],
            [0.9, np.sqrt(0.19)],
        ],
        dtype=np.float32,
    )
    return query_niche, query_cell, spatial_neighbors, all_niche, all_cell


def _select(hard_niche_filter: bool) -> tuple[np.ndarray, ...]:
    query_niche, query_cell, spatial_neighbors, all_niche, all_cell = _selection_fixture()
    result = _find_homogeneous_spot_dual_embedding_batch_jit(
        emb_niche_batch_norm=query_niche,
        emb_indv_batch_norm=query_cell,
        spatial_neighbors=spatial_neighbors,
        all_emb_niche_norm=all_niche,
        all_emb_indv_norm=all_cell,
        homogeneous_neighbors=3,
        cell_embedding_similarity_threshold=0.0,
        spatial_domain_similarity_threshold=0.6,
        hard_niche_filter=hard_niche_filter,
    )
    return tuple(np.asarray(value) for value in result)


def test_soft_priority_fills_remaining_neighbor_slots() -> None:
    indices, cell_sims, niche_sims = _select(hard_niche_filter=False)

    np.testing.assert_array_equal(indices[0, :2], [1, 2])
    assert np.count_nonzero(cell_sims > 0) == 3
    assert niche_sims[0, 2] < 0.6


def test_hard_niche_filter_reproduces_historical_zero_weight_rule() -> None:
    indices, cell_sims, niche_sims = _select(hard_niche_filter=True)

    np.testing.assert_array_equal(indices[0, :2], [1, 2])
    np.testing.assert_allclose(cell_sims[0, :2], [0.8, 0.6], atol=1e-6)
    assert np.count_nonzero(cell_sims > 0) == 2
    assert cell_sims[0, 2] == 0
    assert niche_sims[0, 2] < 0.6


def _normalized_vectors(similarities, dtype=np.float32):
    similarities = np.asarray(similarities, dtype=dtype)
    return np.column_stack((similarities, np.sqrt(1 - similarities**2))).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize(
    ("excluded_similarity", "threshold"), [(0.0, 0.0), (-0.5, 0.0), (0.25, 0.5)]
)
def test_zero_weight_niche_match_cannot_displace_positive_fallback(
    dtype, excluded_similarity, threshold
) -> None:
    # Candidate 0 passes the niche threshold but cannot contribute any weight.
    # Candidate 1 fails the niche threshold but is a usable soft-priority fallback.
    indices, weights, niches = _find_homogeneous_spot_dual_embedding_batch_jit(
        _normalized_vectors([1.0], dtype),
        _normalized_vectors([1.0], dtype),
        np.array([[0, 1]], dtype=np.int32),
        _normalized_vectors([1.0, 0.0], dtype),
        _normalized_vectors([excluded_similarity, 0.75], dtype),
        homogeneous_neighbors=1,
        cell_embedding_similarity_threshold=threshold,
        spatial_domain_similarity_threshold=0.6,
    )
    np.testing.assert_array_equal(indices, [[1]])
    np.testing.assert_allclose(weights, [[0.75]])
    np.testing.assert_array_equal(niches, [[0.0]])


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("hard_niche_filter", [False, True])
@pytest.mark.parametrize("has_eligible_neighbor", [False, True])
def test_ineligible_selected_slots_are_explicitly_missing(
    dtype, hard_niche_filter, has_eligible_neighbor
) -> None:
    # Positive similarity exactly at the configured threshold remains eligible.
    # Zero, negative, below-threshold and padding candidates must be missing.
    indices, weights, niches = _find_homogeneous_spot_dual_embedding_batch_jit(
        _normalized_vectors([1.0], dtype),
        _normalized_vectors([1.0], dtype),
        np.array([[0, 1, 2, 3, 4, -1]], dtype=np.int32),
        _normalized_vectors([1.0] * 5, dtype),
        _normalized_vectors([0.5 if has_eligible_neighbor else 0.0, 0.0, -0.5, 0.25, 0.0], dtype),
        homogeneous_neighbors=6,
        cell_embedding_similarity_threshold=0.5,
        spatial_domain_similarity_threshold=0.6,
        hard_niche_filter=hard_niche_filter,
    )
    first_index = 0 if has_eligible_neighbor else -1
    np.testing.assert_array_equal(indices, [[first_index, -1, -1, -1, -1, -1]])
    np.testing.assert_array_equal(
        weights, [[0.5 if has_eligible_neighbor else 0.0, 0, 0, 0, 0, 0]]
    )
    np.testing.assert_array_equal(niches, [[1.0 if has_eligible_neighbor else 0.0, 0, 0, 0, 0, 0]])


def test_selection_preserves_high_quality_annotation_and_section_pool() -> None:
    coords = np.array([[0, 0], [1, 0], [2, 0], [0, 0], [1, 0]], dtype=np.float32)
    cell_mask = np.array([True, True, True, False, True])
    neighbors, _ = find_spatial_neighbors_with_slices(
        coords,
        slice_ids=np.array([0, 0, 0, 1, 1]),
        query_cell_mask=cell_mask,
        high_quality_cell_mask=np.array([False, True, True, True, False]),
        k_central=3,
        n_adjacent_slices=0,
    )
    embeddings = _normalized_vectors([1.0] * 5)
    indices, weights, _ = _find_homogeneous_spot_dual_embedding_batch_jit(
        embeddings[cell_mask], embeddings[cell_mask], neighbors, embeddings, embeddings, 3
    )
    indices, weights = np.asarray(indices), np.asarray(weights)
    for row in indices[:3]:
        assert set(row[row >= 0]) == {1, 2}
    # Section 1 has an HQ bin of another annotation, but no eligible same-label bin.
    # Neither borrowing from section 0 nor a low-quality self fallback is allowed.
    np.testing.assert_array_equal(indices[-1], [-1, -1, -1])
    np.testing.assert_array_equal(weights[-1], [0, 0, 0])


def test_constrained_3d_selection_applies_eligibility_in_each_slice() -> None:
    query = _normalized_vectors([1.0], np.float16)
    indices, weights, niches = _find_homogeneous_3d_memory_efficient(
        emb_niche_masked_jax=query,
        emb_indv_masked_jax=query,
        spatial_neighbors=np.array([[0, 1, -1, 2, 3, -1, -1, -1, -1]], dtype=np.int32),
        all_emb_niche_norm_jax=_normalized_vectors([1.0, 0.0, 1.0, 0.0], np.float16),
        all_emb_indv_norm_jax=_normalized_vectors([0.0, 0.5, -0.5, 0.75], np.float16),
        num_homogeneous_per_slice=1,
        k_central=3,
        k_adjacent=3,
        n_adjacent_slices=1,
        cell_embedding_similarity_threshold=0.0,
        spatial_domain_similarity_threshold=0.6,
        hard_niche_filter=False,
        find_homogeneous_batch_size=1,
    )
    np.testing.assert_array_equal(indices, [[1, 3, -1]])
    np.testing.assert_array_equal(weights, [[0.5, 0.75, 0.0]])
    np.testing.assert_array_equal(niches, [[0.0, 0.0, 0.0]])


def test_half_precision_bonus_ties_preserve_candidate_order_and_weights() -> None:
    # Adjacent half values differ before the soft bonus but tie afterwards.
    # A wider top-k input must not widen the addition itself.
    first = np.float16(0.5)
    second = np.nextafter(first, np.float16(1))
    query = _normalized_vectors([1.0], np.float16)
    indices, weights, niches = _find_homogeneous_spot_dual_embedding_batch_jit(
        query,
        query,
        np.array([[1, 0, -1]], dtype=np.int32),
        _normalized_vectors([1.0, 1.0], np.float16),
        _normalized_vectors([second, first], np.float16),
        homogeneous_neighbors=1,
    )
    np.testing.assert_array_equal(indices, [[1]])
    np.testing.assert_array_equal(weights, [[first]])
    assert weights.dtype == np.float16
    assert niches.dtype == np.float16


@pytest.mark.parametrize("batch_size", [2, 8])
def test_tied_scores_keep_candidate_order_and_trim_tail(batch_size):
    embeddings = _normalized_vectors([1.0] * 3, np.float16)
    neighbors = np.array([[2, 0, 1], [-1, 2, -1], [1, 0, 2]], dtype=np.int32)
    indices, weights, niches = _find_homogeneous_3d_memory_efficient(
        embeddings,
        embeddings,
        neighbors,
        embeddings,
        embeddings,
        num_homogeneous_per_slice=2,
        k_central=3,
        k_adjacent=0,
        n_adjacent_slices=0,
        cell_embedding_similarity_threshold=0.0,
        spatial_domain_similarity_threshold=0.6,
        hard_niche_filter=False,
        find_homogeneous_batch_size=batch_size,
    )
    np.testing.assert_array_equal(indices, [[2, 0], [2, -1], [1, 0]])
    np.testing.assert_array_equal(weights, [[1, 1], [1, 0], [1, 1]])
    np.testing.assert_array_equal(niches, weights)
