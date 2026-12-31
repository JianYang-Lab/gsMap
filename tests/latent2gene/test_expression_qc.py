from types import SimpleNamespace

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from gsMap.latent2gene import rank_calculator as rank
from gsMap.latent2gene.rank_calculator import RankCalculator, filter_cells
from gsMap.utils.expression_qc import expression_row_metrics, h5_expression_row_metrics


def _noncanonical_counts():
    # Two bad rows have >=20 stored entries but only ONE actually expressed gene.
    return sp.csr_matrix(
        (
            np.concatenate(([1], np.zeros(24), np.ones(25 + 20 + 25))).astype(np.float32),
            np.concatenate((np.arange(25), np.zeros(25, dtype=int), np.arange(20), np.arange(25))),
            np.asarray([0, 25, 50, 70, 95]),
        ),
        shape=(4, 25),
    )


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_unsorted_rank_input_keeps_distinct_columns_even_after_permutation(
    tmp_path, monkeypatch, dtype
):
    monkeypatch.setattr(rank, "_UNSORTED_CSR_SCAN_MIN_NNZ", 0)
    matrix = sp.csr_matrix(
        (np.array([5, 0, 2, 1, 5, -3], dtype=dtype), [3, 0, 2, 3, 1, 0], [0, 3, 3, 6]),
        shape=(3, 4),
    )
    path = tmp_path / "unsorted.h5ad"
    ad.AnnData(matrix).write_h5ad(path)
    with h5py.File(path, "r") as f:
        x = f["X"]
        with pytest.raises(ValueError, match="nonnegative"):
            rank._rank_feature_counts(x, allow_negative=False)
        for rows in (1, 3):
            counts = rank._rank_feature_counts(x, allow_negative=True, chunk_rows=rows)
            np.testing.assert_array_equal(counts, [2, 0, 3])

    loaded = rank._read_rank_input(
        rank._RankInputRequest(
            "e16", path, 0, np.array([True, False, True]), "X", ("1", "0", "2", "3")
        )
    ).X
    (loaded,) = loaded.blocks(2)
    assert loaded.dtype == np.float32
    assert loaded.nnz == 5
    assert not loaded.has_sorted_indices
    assert not loaded.has_canonical_format
    np.testing.assert_array_equal(loaded.toarray(), matrix.toarray()[[0, 2]][:, [1, 0, 2, 3]])
    canonical = loaded.sorted_indices()
    tables = rank._build_log_rank_lookup(4)

    def rank_arrays(m):
        return rank._sparse_log_rank_bits(m.indptr, m.indices, m.data, 4, *tables)

    for actual, expected in zip(rank_arrays(loaded), rank_arrays(canonical), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_duplicate_csr_rank_columns_use_original_reduction(tmp_path, monkeypatch):
    monkeypatch.setattr(rank, "_UNSORTED_CSR_SCAN_MIN_NNZ", 0)
    matrix = sp.csr_matrix(
        (np.array([3, 1, -3, 2, 0, 5, 4]), [2, 0, 2, 1, 2, 0, 1], [0, 3, 7]), shape=(2, 3)
    )
    path = tmp_path / "duplicates.h5ad"
    ad.AnnData(matrix).write_h5ad(path)
    with h5py.File(path, "r") as f:
        counts = rank._rank_feature_counts(f["X"], allow_negative=True, chunk_rows=1)
        np.testing.assert_array_equal(counts, [1, 2])
        with pytest.raises(ValueError, match="nonnegative"):
            rank._rank_feature_counts(f["X"], allow_negative=False)
    loaded = rank._read_rank_input(
        rank._RankInputRequest("e16", path, 0, np.ones(2, dtype=bool), "X", ("2", "0", "1"))
    ).X
    (loaded,) = loaded.blocks(2)
    assert loaded.has_canonical_format
    assert loaded.nnz == 3
    np.testing.assert_array_equal(loaded.toarray(), matrix.toarray()[:, [2, 0, 1]])


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_unsorted_qc_rejects_nonfinite_values_even_for_signed_layers(
    tmp_path, monkeypatch, bad_value
):
    monkeypatch.setattr(rank, "_UNSORTED_CSR_SCAN_MIN_NNZ", 0)
    matrix = sp.csr_matrix(([bad_value, -2.0], [1, 0], [0, 2]), shape=(1, 2))
    path = tmp_path / "nonfinite.h5ad"
    ad.AnnData(matrix).write_h5ad(path)
    with h5py.File(path, "r") as f, pytest.raises(ValueError, match="finite"):
        rank._rank_feature_counts(f["X"], allow_negative=True)


def test_rank_column_scan_bounds_and_fallback(monkeypatch):
    ptr = np.asarray([0, 2], dtype=np.int32)
    with pytest.raises(ValueError, match="gene index"):
        rank._unique_row_columns(ptr, np.array([2, 3], dtype=np.int32), 3)
    with pytest.raises(ValueError, match="row pointers"):
        rank._unique_row_columns(ptr, np.array([0], dtype=np.int32), 1)
    # Wide and tiny unsorted inputs must not allocate a gene-sized timestamp table.
    narrow = sp.csr_matrix(([1, 2], [1, 0], ptr), shape=(1, 2))
    assert not rank._rank_columns_unique(narrow)
    monkeypatch.setattr(rank, "_UNSORTED_CSR_SCAN_MIN_NNZ", 0)
    assert rank._rank_columns_unique(narrow)
    wide = sp.csr_matrix(([1, 2], [1, 0], ptr), shape=(1, (1 << 20) + 1))
    assert not rank._rank_columns_unique(wide)


@pytest.mark.parametrize("encoding", ["csr", "csc", "dense"])
def test_qc_counts_distinct_positive_genes_with_bounded_reads(tmp_path, encoding):
    x = _noncanonical_counts()
    converted = {"csr": lambda: x, "csc": x.tocsc, "dense": x.toarray}[encoding]()
    data = ad.AnnData(converted)
    path = tmp_path / "input.h5ad"
    data.write_h5ad(path)
    with h5py.File(path, "r") as handle:
        genes, totals = h5_expression_row_metrics(handle["X"], chunk_rows=1)
    np.testing.assert_array_equal(genes, [1, 1, 20, 25])
    np.testing.assert_array_equal(totals, [1, 25, 20, 25])
    obs = pd.DataFrame(index=["a", "b", "c", "d"])
    filtered, stats, mask = filter_cells(obs, X=x, min_genes=20)
    assert filtered.index.tolist() == ["c", "d"]
    assert stats["low_gene_count_removed"] == 2
    np.testing.assert_array_equal(mask, [False, False, True, True])


def test_row_metrics_never_request_more_than_the_chunk_size():
    class Reader:
        shape = (50, 30)

        def __getitem__(self, rows):
            assert rows.stop - rows.start <= 7
            return np.ones((rows.stop - rows.start, 30))

    genes, counts = expression_row_metrics(Reader(), chunk_rows=7)
    np.testing.assert_array_equal(genes, np.full(50, 30))
    np.testing.assert_array_equal(counts, np.full(50, 30))


@pytest.mark.parametrize("bad_value", [-1.0, np.nan, np.inf, -np.inf])
def test_default_count_qc_rejects_negative_and_nonfinite_values(bad_value):
    with pytest.raises(ValueError, match="Expression QC requires finite"):
        expression_row_metrics(np.asarray([[1.0, bad_value]]))


@pytest.mark.parametrize("encoding", ["csr", "csc", "dense"])
def test_explicit_noncounts_qc_counts_signed_nonzero_features(tmp_path, encoding):
    dense = np.asarray([[-2, 0, 4, -1], [0, 0, 0, 0]], dtype=np.float32)
    matrix = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "dense": np.asarray}[encoding](dense)
    path = tmp_path / "signed.h5ad"
    ad.AnnData(matrix).write_h5ad(path)
    with h5py.File(path, "r") as handle:
        features, row_sums = h5_expression_row_metrics(
            handle["X"], chunk_rows=1, allow_negative=True
        )
    np.testing.assert_array_equal(features, [3, 0])
    np.testing.assert_array_equal(row_sums, [1, 0])


def test_noncounts_qc_canonicalizes_duplicate_and_cancelled_features():
    matrix = sp.csr_matrix(
        (np.asarray([-2, 2, -3, -4, 0, 5]), np.asarray([0, 0, 1, 1, 2, 3]), [0, 6]),
        shape=(1, 4),
    )
    features, row_sums = expression_row_metrics(matrix, allow_negative=True)
    np.testing.assert_array_equal(features, [2])
    np.testing.assert_array_equal(row_sums, [-2])
    # Opt-in canonicalization must not weaken the default pre-sum count check.
    with pytest.raises(ValueError, match="nonnegative"):
        expression_row_metrics(matrix)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_noncounts_qc_still_rejects_nonfinite_values(bad_value):
    with pytest.raises(ValueError, match="finite"):
        expression_row_metrics(np.asarray([[-1.0, bad_value]]), allow_negative=True)


def test_standalone_latent2gene_does_not_trust_upstream_qc_or_sparse_storage_counts(tmp_path):
    counts = _noncanonical_counts()
    data = ad.AnnData(
        X=sp.csr_matrix(counts.shape),
        obs=pd.DataFrame(
            {"cell_qc_n_genes": [9999] * 4},
            index=["bad_zero", "bad_duplicate", "good_a", "good_b"],
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(25)]),
    )
    data.layers["counts"] = counts
    data.obsm["emb_cell"] = np.ones((4, 2), dtype=np.float32)
    data.uns["cell_qc"] = {"n_retained": 4}  # Deliberately stale upstream information.
    path = tmp_path / "external_embeddings.h5ad"
    data.write_h5ad(path)
    out = tmp_path / "ranks"
    config = SimpleNamespace(
        latent_dir=tmp_path,
        latent2gene_dir=out,
        concatenated_latent_adata_path=out / "concatenated.h5ad",
        rank_memmap_path=out / "rank_memmap",
        mean_frac_path=out / "mean_frac.parquet",
        sample_h5ad_dict={"external": path},
        annotation=None,
        min_cells_per_type=1,
        rank_batch_size=2,
        rank_write_interval=1,
        mkscore_write_workers=1,
        memmap_tmp_dir=None,
    )
    outputs = RankCalculator(config).calculate_ranks_and_concatenate(data_layer="counts")
    outputs["rank_memmap_handle"].close()
    observed = ad.read_h5ad(config.concatenated_latent_adata_path)
    assert observed.obs_names.tolist() == ["good_a|external", "good_b|external"]
    assert observed.shape == (2, 25)
    assert not (tmp_path / "find_latent_representations").exists()


def test_noncounts_rank_stage_uses_feature_qc_and_log_ranks_without_changing_input(tmp_path):
    import hashlib

    from scipy.stats import rankdata

    dense = np.vstack((np.arange(-12, 13), np.ones(25), -np.ones(25), [1] + [0] * 24)).astype(
        np.float32
    )
    data = ad.AnnData(
        X=sp.csr_matrix(dense),
        obs=pd.DataFrame(index=["signed", "positive", "negative", "few_features"]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(25)]),
    )
    data.obsm["cell_emb_pca"] = np.ones((4, 2), dtype=np.float32)
    path = tmp_path / "external_pca.h5ad"
    data.write_h5ad(path)
    original_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    out = tmp_path / "ranks"
    config = SimpleNamespace(
        expression_data_type="noncounts",
        no_expression_fraction=True,
        latent_dir=tmp_path,
        latent2gene_dir=out,
        concatenated_latent_adata_path=out / "concatenated.h5ad",
        rank_memmap_path=out / "rank_memmap",
        mean_frac_path=out / "mean_frac.parquet",
        sample_h5ad_dict={"external": path},
        annotation=None,
        min_cells_per_type=1,
        rank_batch_size=2,
        rank_write_interval=1,
        mkscore_write_workers=1,
        memmap_tmp_dir=None,
    )
    outputs = RankCalculator(config).calculate_ranks_and_concatenate(data_layer="X")
    outputs["rank_memmap_handle"].close()
    observed = ad.read_h5ad(config.concatenated_latent_adata_path)
    assert observed.obs_names.tolist() == [
        "signed|external",
        "positive|external",
        "negative|external",
    ]
    assert observed.shape == (3, 25)
    actual = np.memmap(
        config.rank_memmap_path.with_suffix(".dat"), dtype=np.float16, mode="r", shape=(3, 25)
    )
    expected = np.log(rankdata(dense[:3], method="average", axis=1)).astype(np.float16)
    np.testing.assert_array_equal(actual, expected)
    assert np.isfinite(actual).all()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_sha
