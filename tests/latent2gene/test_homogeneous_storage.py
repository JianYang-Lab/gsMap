from __future__ import annotations

from types import SimpleNamespace

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest

from gsMap.latent2gene import neighbor_store
from gsMap.latent2gene.marker_scores import MarkerScoreCalculator, _neighbor_statistics
from gsMap.latent2gene.neighbor_store import NeighborStore


def _saved_obsm(store, directory):
    """Return obsm as AnnData reads it, and check the file matches AnnData's own format."""
    path = directory / "saved.h5ad"
    ad.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(store.n_obs)])).write_h5ad(path)
    with h5py.File(path, "a") as target:
        store.write(target["obsm"])
    store.close()
    adata = ad.read_h5ad(path)
    adata.write_h5ad(directory / "reference.h5ad")
    with h5py.File(path) as saved, h5py.File(directory / "reference.h5ad") as reference:
        for key in reference["obsm"]:
            assert dict(saved["obsm"][key].attrs) == dict(reference["obsm"][key].attrs)
            assert saved["obsm"][key].chunks == reference["obsm"][key].chunks
    return adata.obsm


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


def test_unprocessed_rows_receive_explicit_invalid_neighbor_indices(tmp_path) -> None:
    adata = ad.AnnData(
        X=np.ones((3, 2), dtype=np.float32),
        obs=pd.DataFrame(index=["a", "b", "c"]),
    )
    calculator = object.__new__(MarkerScoreCalculator)
    neighbor_indices = np.asarray([[0, 2, -1], [2, 0, 1]], dtype=np.int32)
    cell_sims = np.asarray([[1.0, 0.7, 0.0], [1.0, 0.6, 0.2]], dtype=np.float32)
    niche_sims = np.asarray([[1.0, 0.8, 0.0], [1.0, 0.7, 0.4]], dtype=np.float32)

    calculator.neighbor_store = NeighborStore(tmp_path, adata.n_obs)
    calculator._save_homogeneous_data(
        adata=adata,
        neighbor_indices=neighbor_indices,
        cell_sims=cell_sims,
        niche_sims=niche_sims,
        cell_indices_sorted=np.asarray([0, 2]),
        has_real_niche_embedding=True,
    )

    obsm = _saved_obsm(calculator.neighbor_store, tmp_path)
    np.testing.assert_array_equal(obsm["gsMap_homo_indices"], [[0, 2, -1], [-1] * 3, [2, 0, 1]])
    np.testing.assert_array_equal(obsm["gsMap_homo_cell_sims"][1], [0, 0, 0])
    np.testing.assert_array_equal(obsm["gsMap_homo_niche_sims"][1], [0, 0, 0])
    assert adata.obs.loc["b", "gsMap_homo_neighbor_count"] == 0
    assert np.isnan(adata.obs.loc["b", "gsMap_homo_cell_sims_median"])
    assert np.isnan(adata.obs.loc["b", "gsMap_homo_niche_sims_median"])


@pytest.mark.parametrize("block_bytes", [1, 100, neighbor_store._BLOCK_BYTES])
def test_neighbor_store_matches_arrays_filled_in_memory(tmp_path, monkeypatch, block_bytes):
    monkeypatch.setattr(neighbor_store, "_BLOCK_BYTES", block_bytes)
    rng = np.random.default_rng(4)
    types = rng.integers(0, 5, size=97)  # the cells of type 4 are never stored
    expected = {
        "indices": np.full((97, 6), -1, dtype=np.int32),
        "weights": np.zeros((97, 6), dtype=np.float16),
    }
    store = NeighborStore(tmp_path, 97)
    for cell_type in (2, 0, 3, 1):
        rows = np.flatnonzero(types == cell_type)
        # Indices of a small cell type may be stored in a narrower type.
        dtype = np.int32 if cell_type == 3 else np.int16
        indices = rng.integers(-1, 97, size=(len(rows), 6), dtype=dtype)
        if cell_type == 3:
            indices[0, 0] = 70_000
        weights = rng.random((len(rows), 6)).astype(np.float16)
        store.append("indices", rows, indices, missing=-1)
        store.append("weights", rows, weights, missing=0)
        expected["indices"][rows] = indices
        expected["weights"][rows] = weights
    assert not list(tmp_path.iterdir())  # nothing to clean up after a crash

    saved = _saved_obsm(store, tmp_path)
    for key, values in expected.items():
        np.testing.assert_array_equal(saved[key], values)
        assert saved[key].dtype == values.dtype


def test_neighbor_store_rejects_unordered_rows_and_changing_widths(tmp_path) -> None:
    store = NeighborStore(tmp_path, 5)
    values = np.zeros((2, 3), dtype=np.int32)
    with pytest.raises(ValueError, match="ascending"):
        store.append("indices", np.array([3, 1]), values, missing=-1)
    store.append("indices", np.array([1, 3]), values, missing=-1)
    with pytest.raises(ValueError, match="shape of indices"):
        store.append("indices", np.array([0, 2]), values[:, :2], missing=-1)


def test_missing_neighbor_is_read_safe_but_remains_invalid_in_anndata(tmp_path) -> None:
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
    calculator.neighbor_store = NeighborStore(tmp_path, adata.n_obs)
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
    saved = _saved_obsm(calculator.neighbor_store, tmp_path)
    np.testing.assert_array_equal(saved["gsMap_homo_indices"], [[0, -1], [1, 0]])
