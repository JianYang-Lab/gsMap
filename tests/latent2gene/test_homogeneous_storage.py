from __future__ import annotations

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from gsMap.latent2gene.marker_scores import MarkerScoreCalculator, _neighbor_statistics


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("k", [0, 1, 4, 21, 357, 700])
def test_neighbor_statistics_match_masked_medians(dtype, k):
    rng = np.random.default_rng(35)
    weights = rng.uniform(-0.2, 1, size=(25, k)).astype(dtype)
    weights[0] = 0
    weights[1] = 1
    weights[2, ::2] = np.nan
    niche = rng.uniform(-1, 1, size=weights.shape).astype(dtype)
    niche[1, ::3] = np.nan
    niche[3] = np.nan
    weights.setflags(write=False)
    niche.setflags(write=False)

    counts, cells, niches = _neighbor_statistics(weights, niche)
    valid = weights > 0
    np.testing.assert_array_equal(counts, valid.sum(axis=1))
    for values, actual in [(weights, cells), (niche, niches)]:
        expected = np.full(len(weights), np.nan, dtype=dtype)
        nonempty = np.any(valid & ~np.isnan(values), axis=1)
        if nonempty.any():
            expected[nonempty] = np.nanmedian(
                np.where(valid[nonempty], values[nonempty], np.nan), axis=1
            )
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_neighbor_statistics_cross_blocks_without_niche():
    weights = np.full((3000, 357), 0.5, np.float16)
    weights[-1] = 0.25
    weights[0, 0] = 0
    counts, cells, niches = _neighbor_statistics(weights, None)
    assert niches is None
    np.testing.assert_array_equal(counts, [356] + [357] * 2999)
    np.testing.assert_array_equal(cells, [0.5] * 2999 + [0.25])


def test_clear_homogeneous_outputs_removes_only_recalculated_fields() -> None:
    adata = ad.AnnData(
        X=np.ones((3, 2), dtype=np.float32),
        obs=pd.DataFrame(index=["a", "b", "c"]),
    )
    adata.obsm["emb"] = np.ones((3, 2), dtype=np.float32)
    adata.obsm["gsMap_homo_indices"] = np.full((3, 4), 7, dtype=np.int32)
    adata.obsm["gsMap_homo_cell_sims"] = np.ones((3, 4), dtype=np.float32)
    adata.obsm["gsMap_homo_niche_sims"] = np.ones((3, 4), dtype=np.float32)
    adata.obs["gsMap_homo_neighbor_count"] = 4
    adata.obs["gsMap_homo_cell_sims_median"] = 0.5
    adata.obs["gsMap_homo_niche_sims_median"] = 0.5

    MarkerScoreCalculator._clear_homogeneous_outputs(adata)

    assert set(adata.obsm) == {"emb"}
    assert not any(column.startswith("gsMap_homo_") for column in adata.obs)


def test_unprocessed_rows_receive_explicit_invalid_neighbor_indices() -> None:
    adata = ad.AnnData(
        X=np.ones((3, 2), dtype=np.float32),
        obs=pd.DataFrame(index=["a", "b", "c"]),
    )
    calculator = object.__new__(MarkerScoreCalculator)
    neighbor_indices = np.asarray([[0, 2, -1], [2, 0, 1]], dtype=np.int32)
    cell_sims = np.asarray([[1.0, 0.7, 0.0], [1.0, 0.6, 0.2]], dtype=np.float32)
    niche_sims = np.asarray([[1.0, 0.8, 0.0], [1.0, 0.7, 0.4]], dtype=np.float32)

    calculator._save_homogeneous_data_to_adata(
        adata=adata,
        neighbor_indices=neighbor_indices,
        cell_sims=cell_sims,
        niche_sims=niche_sims,
        cell_indices_sorted=np.asarray([0, 2]),
        has_real_niche_embedding=True,
    )

    np.testing.assert_array_equal(adata.obsm["gsMap_homo_indices"][1], [-1, -1, -1])
    np.testing.assert_array_equal(adata.obsm["gsMap_homo_cell_sims"][1], [0, 0, 0])
    np.testing.assert_array_equal(adata.obsm["gsMap_homo_niche_sims"][1], [0, 0, 0])
    assert adata.obs.loc["b", "gsMap_homo_neighbor_count"] == 0
    assert np.isnan(adata.obs.loc["b", "gsMap_homo_cell_sims_median"])
    assert np.isnan(adata.obs.loc["b", "gsMap_homo_niche_sims_median"])


def test_missing_neighbor_is_read_safe_but_remains_invalid_in_anndata() -> None:
    adata = ad.AnnData(
        X=np.ones((2, 2), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "A"]}, index=["a", "b"]),
    )
    calculator = object.__new__(MarkerScoreCalculator)
    calculator.config = SimpleNamespace(
        dataset_type="spatial2D",
        min_cells_per_type=1,
        spatial_neighbors=2,
        adjacent_slice_spatial_neighbors=1,
        n_adjacent_slices=0,
        homogeneous_neighbors=2,
        latent_representation_niche="niche",
        cross_slice_z_scale=1.0,
    )

    class ConnectivityBuilder:
        @staticmethod
        def build_connectivity_matrix(**kwargs):
            del kwargs
            return (
                np.array([[0, -1], [1, 0]], dtype=np.int32),
                np.array([[1.0, 0.0], [1.0, 0.5]], dtype=np.float32),
                np.array([[1.0, 0.0], [1.0, 0.5]], dtype=np.float32),
            )

    calculator.connectivity_builder = ConnectivityBuilder()
    compute_neighbors, _, cell_indices = calculator._find_homogeneous_spots(
        adata=adata,
        cell_type="A",
        annotation_key="cell_type",
        coords=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
        emb_niche=np.ones((2, 1), dtype=np.float32),
        emb_indv=np.ones((2, 1), dtype=np.float32),
        slice_ids=np.zeros(2, dtype=np.int32),
        rank_shape=(2, 2),
        high_quality_mask=np.ones(2, dtype=bool),
    )

    np.testing.assert_array_equal(cell_indices, [0, 1])
    np.testing.assert_array_equal(compute_neighbors[:], [[0, 0], [1, 0]])
    np.testing.assert_array_equal(adata.obsm["gsMap_homo_indices"], [[0, -1], [1, 0]])
