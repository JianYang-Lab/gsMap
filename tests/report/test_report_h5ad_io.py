"""Report input reads must not materialize expression or homogeneous-neighbor arrays."""

import json
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from gsMap.report.report_data import _prepare_umap_data, _read_diagnostic_marker_values
from gsMap.utils import h5ad


@pytest.fixture
def source(tmp_path):
    data = ad.AnnData(
        X=np.ones((8, 3)),
        obs=pd.DataFrame(
            {
                "sample_name": pd.Categorical(["001"] * 4 + ["002"] * 4),
                "domain": pd.Categorical(["01", "02", "NA", None] * 2),
                "irrelevant": np.arange(8),
            },
            index=pd.Index([f"spot-{i}" for i in range(8)], name="cell_id"),
        ),
        var=pd.DataFrame(index=["a", "b", "c"]),
    )
    data.obsm["cell"] = np.arange(32, dtype=np.float32).reshape(8, 4)
    data.obsm["niche"] = data.obsm["cell"] + 100
    data.obsm["X_umap"] = data.obsm["cell"][:, :2].copy()
    data.obsm["X_umap_niche"] = data.obsm["niche"][:, :2].copy()
    data.obsm["unused_neighbors"] = np.ones((8, 200))
    data.layers["counts"] = data.X.copy()
    data.uns["kept"] = "metadata"
    data.varm["kept"] = np.ones((3, 2))
    path = tmp_path / "input.h5ad"
    data.write_h5ad(path)
    return path, data


def test_selected_metadata_never_reads_unused_arrays(source, monkeypatch):
    path, original = source
    read_elem = h5ad.read_elem
    reads = []

    def guard(node):
        reads.append(node.name)
        assert node.name not in {"/X", "/layers", "/obsm", "/obsm/unused_neighbors", "/obs"}
        return read_elem(node)

    monkeypatch.setattr(h5ad, "read_elem", guard)
    result = h5ad.read_h5ad_metadata(
        path, obs_columns=["sample_name", "domain", "cell_id"], obsm_keys=["cell", None, "missing"]
    )
    assert result.X is None
    assert not result.isbacked
    assert list(result.obsm) == ["cell"]
    assert not result.layers
    assert not result.uns
    assert not result.varm
    pd.testing.assert_frame_equal(result.obs, original.obs[["sample_name", "domain"]])
    pd.testing.assert_frame_equal(result.var, original.var)
    np.testing.assert_array_equal(result.obsm["cell"], original.obsm["cell"])
    assert "/obsm/cell" in reads


def test_named_index_can_also_be_a_declared_column(tmp_path):
    ids = pd.Index(["spot-1", "spot-2"], name="barcode")
    obs = pd.DataFrame({"barcode": ids, "sample_name": ["A", "B"]}, index=ids)
    path = tmp_path / "named_index.h5ad"
    ad.AnnData(obs=obs).write_h5ad(path)
    projected = h5ad.read_h5ad_metadata(path, obs_columns=["barcode"])
    pd.testing.assert_frame_equal(projected.obs, obs[["barcode"]])
    rows = np.array([1, 0])
    sampled, _ = h5ad.read_sampled_obs(path, ["barcode"], lambda _: rows)
    pd.testing.assert_frame_equal(sampled, obs.iloc[rows][["sample_name", "barcode"]])


def test_sampled_obs_does_not_decode_full_index(tmp_path, monkeypatch):
    n = 8192
    obs = pd.DataFrame(
        {
            "sample_name": pd.Categorical(["001", "002"] * (n // 2)),
            "domain": pd.Categorical(["01", "NA", None, "脑"] * (n // 4)),
            "label": [None if i == 0 else f"zone-{i}" for i in range(n)],
        },
        index=pd.Index([f"点-{i}" for i in range(n)], name="barcode"),
    )
    path = tmp_path / "sampled.h5ad"
    ad.AnnData(obs=obs).write_h5ad(path, convert_strings_to_categoricals=False)
    read_elem = h5ad.read_elem

    def guard(node):
        assert node.name not in {"/obs", "/obs/barcode", "/obs/label"}
        return read_elem(node)

    monkeypatch.setattr(h5ad, "read_elem", guard)
    rows = np.r_[0, np.random.default_rng(71).choice(n, size=575, replace=False), 0]
    sampled, actual_rows = h5ad.read_sampled_obs(
        path, ["domain", "label", "absent", "barcode"], lambda _: rows
    )
    np.testing.assert_array_equal(actual_rows, rows)
    pd.testing.assert_frame_equal(sampled, obs.iloc[rows])


def test_metadata_wrapper_can_keep_uns_and_varm_without_obsm(source):
    path, original = source
    result = h5ad.read_h5ad_metadata(path, include_uns=True, include_varm=True)
    pd.testing.assert_frame_equal(result.obs, original.obs)
    assert result.uns["kept"] == "metadata"
    np.testing.assert_array_equal(result.varm["kept"], original.varm["kept"])
    assert not result.obsm


@pytest.mark.parametrize("encoding", ["dense", "csr", "csc", "dataframe"])
def test_embedding_subset_preserves_unsorted_and_duplicate_rows(tmp_path, encoding):
    matrix = np.arange(100001 * 3, dtype=np.float32).reshape(100001, 3)
    data = ad.AnnData(obs=pd.DataFrame(index=[f"s{i}" for i in range(len(matrix))]))
    value = {
        "dense": lambda: matrix,
        "csr": lambda: sparse.csr_matrix(matrix),
        "csc": lambda: sparse.csc_matrix(matrix),
        "dataframe": lambda: pd.DataFrame(matrix, index=data.obs_names, columns=["a", "b", "c"]),
    }[encoding]()
    data.obsm["embedding"] = value
    path = tmp_path / f"{encoding}.h5ad"
    data.write_h5ad(path)
    rows = np.array([100000, 4, 65536, 1, 65535, 4, 0])
    result = h5ad.read_obsm_rows(path, ["embedding", None, "missing"], rows)["embedding"]
    actual = result.toarray() if sparse.issparse(result) else np.asarray(result)
    np.testing.assert_array_equal(actual, matrix[rows])
    empty = h5ad.read_obsm_rows(path, ["embedding"], np.array([], dtype=int))["embedding"]
    assert empty.shape == (0, 3)
    with pytest.raises(IndexError):
        h5ad.read_obsm_rows(path, ["embedding"], np.array([-1]))
    with pytest.raises(IndexError):
        h5ad.read_obsm_rows(path, ["embedding"], np.array([len(matrix)]))


@pytest.mark.parametrize("limit", [4, 20])
def test_umap_preparation_uses_only_selected_embeddings_and_preserves_traits(
    source, monkeypatch, tmp_path, limit
):
    path, original = source
    config = SimpleNamespace(
        concatenated_latent_adata_path=path,
        latent_representation_cell="cell",
        latent_representation_niche="niche",
        annotation_list=["domain"],
        trait_name_list=["IQ", "Height"],
        downsampling_n_spots_umap=limit,
    )
    metadata = pd.DataFrame(
        {"spot": original.obs_names, "IQ": np.arange(8) + 0.2, "Height": np.arange(8) + 20.2}
    )
    seen = []

    def calculate(data, key, umap_key):
        assert data.X is None
        assert data.n_vars == 0
        assert set(data.obsm) == {"cell", "niche", "X_umap", "X_umap_niche"}
        rows = original.obs_names.get_indexer(data.obs_names)
        np.testing.assert_array_equal(data.obsm[key], original.obsm[key][rows])
        seen.append(data.obs_names.tolist())
        return data.obsm[umap_key].copy()

    monkeypatch.setattr("gsMap.report.report_data._calculate_umap_from_embeddings", calculate)
    monkeypatch.setattr(ad, "read_h5ad", lambda *args, **kwargs: pytest.fail("Full H5AD read"))
    info = _prepare_umap_data(config, metadata, tmp_path)
    result = pd.read_csv(
        tmp_path / "umap_data.csv", converters={"domain": str, "sample_name": str}
    )
    expected = metadata.set_index("spot").loc[result.spot]
    np.testing.assert_allclose(result.IQ, expected.IQ)
    np.testing.assert_allclose(result.Height, expected.Height)
    assert seen[0] == seen[1] == result.spot.tolist()
    assert info["n_points"] == min(limit, 8)
    assert set(result.sample_name) == {"001", "002"}


@pytest.mark.parametrize("n_workers", [1, 8])
@pytest.mark.parametrize("layout", ["source", "permuted", "offset", "view", "dense", "sparse"])
def test_diagnostic_marker_read_preserves_wrapper_order(tmp_path, layout, monkeypatch, n_workers):
    from gsMap.report import report_data

    read_rows = report_data._read_marker_score_rows
    calls = []

    def tracked(*args, **kwargs):
        calls.append(kwargs["n_workers"])
        return read_rows(*args, **kwargs)

    monkeypatch.setattr(report_data, "_read_marker_score_rows", tracked)
    values = np.arange(60, dtype=np.float32).reshape(12, 5)
    obs = pd.DataFrame(index=[f"spot-{i}" for i in range(12)])
    var = pd.DataFrame(index=[f"gene-{i}" for i in range(5)])
    if layout == "permuted":
        order = np.array([8, 3, 11, 2, 0, 6, 7, 9, 1, 10, 5, 4])
        values = values[order]
        obs = obs.iloc[order]
    path = tmp_path / "markers.dat"
    offset = 64 if layout == "offset" else 0
    matrix = np.memmap(path, mode="w+", dtype=np.float32, shape=values.shape, offset=offset)
    matrix[:] = values
    matrix.flush()
    x = matrix
    if layout == "view":
        x, obs = matrix[2:], obs.iloc[2:]
    elif layout == "dense":
        x = values.copy()
    elif layout == "sparse":
        x = sparse.csr_matrix(values)
    data = ad.AnnData(X=x, obs=obs, var=var)
    spots = [data.obs_names[7], data.obs_names[2], data.obs_names[7], data.obs_names[0]]
    genes = ["gene-4", "gene-0", "gene-2"]
    expected = np.asarray(x.toarray() if sparse.issparse(x) else x)[
        np.ix_(data.obs_names.get_indexer(spots), data.var_names.get_indexer(genes))
    ]
    result = _read_diagnostic_marker_values(data, spots, genes, n_workers=n_workers)
    np.testing.assert_array_equal(
        result.toarray() if sparse.issparse(result) else result, expected
    )
    assert calls == ([n_workers] if layout in {"source", "permuted"} else [])
    matrix._mmap.close()


def test_projected_diagnostic_genes_preserve_marker_order_and_bound_memory(tmp_path, monkeypatch):
    from gsMap.report import report_data as rd

    matrix = np.memmap(tmp_path / "markers.dat", mode="w+", dtype=np.float16, shape=(4101, 1024))
    matrix[:] = 0
    matrix[:, 10] = np.arange(len(matrix)) % 313
    matrix[:, -1] = np.arange(len(matrix)) % 7
    matrix.flush()
    source = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=[f"spot-{i}" for i in reversed(range(len(matrix)))]),
        var=pd.DataFrame(index=[f"g-{i}" for i in range(matrix.shape[1])]),
    )
    genes = ["g-1023", "g-10"]
    project = rd._project_diagnostic_markers
    assert project(source, genes, 8, len(matrix)) is source
    monkeypatch.setattr(rd, "_DIAGNOSTIC_STREAM_MIN_BYTES", 1)
    assert project(source, genes, 8, 100) is source
    assert project(source, genes, 2, len(matrix)) is source
    assert project(source, ["not in panel"], 8, len(matrix)) is source
    result = project(source, genes, 8, len(matrix))
    assert result is not source
    assert result.obs_names.equals(source.obs_names)
    assert result.var_names.tolist() == genes
    np.testing.assert_array_equal(result.X, matrix[:, [-1, 10]])
    spots = ["spot-2", "spot-4100", "spot-0", "spot-2"]
    np.testing.assert_array_equal(
        _read_diagnostic_marker_values(result, spots, genes[::-1]),
        _read_diagnostic_marker_values(source, spots, genes[::-1]),
    )
    monkeypatch.setattr(rd, "_DIAGNOSTIC_CACHE_BYTES", 1024)
    assert project(source, genes, 8, len(matrix)) is source
    matrix._mmap.close()


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "embedding_source",
        "embedding_key",
        "annotations",
        "traits",
        "trait_values",
        "limit",
        "missing_js",
        "edited_csv",
        "corrupt_manifest",
        "non_dict_manifest",
        "force",
        "removed_embedding",
        "removed_source",
    ],
)
def test_umap_coordinate_cache_tracks_inputs_and_removes_stale_payloads(
    source, tmp_path, monkeypatch, change
):
    import h5py

    from gsMap.report import report_data

    path, original = source
    manager = report_data.ReportDataManager.__new__(report_data.ReportDataManager)
    manager.report_config = SimpleNamespace(
        concatenated_latent_adata_path=path,
        latent_representation_cell="cell",
        latent_representation_niche="niche",
        annotation_list=["domain"],
        trait_name_list=["IQ"],
        downsampling_n_spots_umap=8,
    )
    manager.report_data_dir = tmp_path / "data"
    manager.js_data_dir = tmp_path / "js"
    manager.report_data_dir.mkdir()
    manager.js_data_dir.mkdir()
    manager.force_re_run = False
    manager.metadata = pd.DataFrame(
        {
            "spot": original.obs_names,
            "IQ": np.arange(8) + 0.2,
            "Height": np.arange(8) + 1.2,
        }
    )
    prepare = report_data._prepare_umap_data
    calls = []

    def tracked(*args):
        calls.append(True)
        return prepare(*args)

    monkeypatch.setattr(report_data, "_prepare_umap_data", tracked)
    manager.prepare_umap_data()
    csv = manager.report_data_dir / "umap_data.csv"
    js = manager.js_data_dir / "umap_data.js"
    manifest = manager.report_data_dir / "umap_coordinates_manifest.json"
    if change == "embedding_source":
        with h5py.File(path, "r+") as handle:
            handle["obsm/X_umap"][0, 0] += 100
    elif change == "embedding_key":
        manager.report_config.latent_representation_cell = "niche"
    elif change == "annotations":
        manager.report_config.annotation_list = []
    elif change == "traits":
        manager.report_config.trait_name_list = ["Height"]
    elif change == "trait_values":
        manager.metadata.loc[0, "IQ"] = 42
    elif change == "limit":
        manager.report_config.downsampling_n_spots_umap = 4
    elif change == "missing_js":
        js.unlink()
    elif change == "edited_csv":
        csv.write_text("incomplete")
    elif change == "corrupt_manifest":
        manifest.write_text("{")
    elif change == "non_dict_manifest":
        manifest.write_text("[]")
    elif change == "force":
        manager.force_re_run = True
    elif change == "removed_embedding":
        manager.report_config.latent_representation_cell = "absent"
    elif change == "removed_source":
        path.unlink()
    if change in {"traits", "trait_values"}:
        # Cached coordinates are independent of trait order and values.
        monkeypatch.setattr(
            report_data,
            "_compute_umap_layout",
            lambda *args: pytest.fail("Recomputed UMAP for a trait-only refresh"),
        )
        manager.metadata = manager.metadata.iloc[::-1]
    manager.prepare_umap_data()
    assert len(calls) == (1 if change in {"none", "missing_js"} else 2)
    if change in {"removed_embedding", "removed_source"}:
        assert manager.umap_info is None
        assert not csv.exists()
        assert not js.exists()
        assert not manifest.exists()
        assert not (manager.js_data_dir / "umap_export_manifest.json").exists()
    else:
        payload = json.loads(js.read_text().split("=", 1)[1].rstrip(";"))
        assert len(payload["spot"]) == (4 if change == "limit" else 8)
        if change == "trait_values":
            assert payload["IQ"][0] == 42
        elif change == "embedding_source":
            assert payload["umap_cell_x"][0] == 100
        elif change == "traits":
            assert "Height" in payload
            assert "IQ" not in payload
            np.testing.assert_allclose(payload["Height"], np.arange(8) + 1.2)


def test_umap_early_worker_uses_only_sample_and_skips_cache_hits(tmp_path, monkeypatch):
    from gsMap.report import report_data as rd

    m = rd.ReportDataManager.__new__(rd.ReportDataManager)
    m.report_data_dir = tmp_path
    m.report_config = SimpleNamespace(downsampling_n_spots_umap=50_000)
    m.ldsc_results = range(10_000)
    m.force_re_run = False
    data = ad.AnnData(shape=(10_000, 0), obsm={"cell": np.ones((10_000, 3))})
    sample = data, "cell", None
    calls = []
    pool = SimpleNamespace(submit=lambda *args: calls.append(args))
    monkeypatch.setattr(rd, "_available_cpu_count", lambda: 6)
    monkeypatch.setattr(rd, "_load_umap_sample", lambda config: sample)
    monkeypatch.setattr(
        rd, "_diagnostic_plot_pool", lambda workers: pool if workers == 1 else None
    )
    assert m._start_umap() is pool
    ((func, part, embedding_key, dest),) = calls
    assert func is rd._calculate_umap_from_embeddings
    assert part.X is None
    assert part.obs.empty
    assert list(part.obsm) == ["cell"]
    assert (embedding_key, dest) == ("cell", "X_umap")
    data.obsm["X_umap"] = np.ones((10_000, 2))
    assert m._start_umap() is None
    assert m._umap_sample is sample
    monkeypatch.setattr(rd, "_load_umap_sample", lambda config: pytest.fail("Unexpected read"))
    monkeypatch.setattr(rd, "_available_cpu_count", lambda: 2)
    assert m._start_umap() is None
    monkeypatch.setattr(rd, "_available_cpu_count", lambda: 6)
    (tmp_path / "umap_data.csv").write_text("a")
    (tmp_path / "umap_coordinates_manifest.json").write_text("{}")
    assert m._start_umap() is None


@pytest.mark.parametrize("finished", [False, True])
def test_report_failure_closes_owned_layout_and_marker_handles(tmp_path, monkeypatch, finished):
    from unittest.mock import Mock

    from gsMap.report.report_data import ReportDataManager

    manager = ReportDataManager(
        SimpleNamespace(
            report_data_dir=tmp_path / "data", web_report_dir=tmp_path / "web", sample_h5ad_dict={}
        )
    )
    pool, memmap = Mock(), Mock()
    manager.gss_adata = SimpleNamespace(uns={"memmap_manager": memmap})
    manager._umap_job = SimpleNamespace(done=lambda: finished)
    monkeypatch.setattr(manager, "prepare_base_metadata", lambda: None)
    monkeypatch.setattr(manager, "_start_umap", lambda: pool)

    def interrupted():
        raise OSError("interrupted marker read")

    monkeypatch.setattr(manager, "prepare_gss_stats", interrupted)
    with pytest.raises(OSError, match="interrupted marker read"):
        manager.run()
    pool.shutdown.assert_called_once_with(wait=True, kill_workers=not finished)
    memmap.close.assert_called_once_with()
    assert manager._umap_job is None
    assert manager.gss_adata is None
    assert not (manager.web_report_dir / "report_meta.json").exists()


def test_prefetch_revalidates_sampled_rows_and_arrays():
    from gsMap.report.report_data import _same_layout_inputs

    data = ad.AnnData(shape=(4, 0), obsm={"cell": np.ones((4, 2), dtype=np.float32)})
    sample = (data, "cell", None)
    after = data.copy()
    after.obs["current_label"] = ["a", "b", "a", "a"]
    assert _same_layout_inputs(sample, (after, "cell", None))
    assert not _same_layout_inputs(sample, (after[::-1].copy(), "cell", None))
    assert not _same_layout_inputs(sample, (after, "other", None))
    after.obsm["cell"][1, 0] = 0
    assert not _same_layout_inputs(sample, (after, "cell", None))
    after.obsm["cell"] = np.ones((4, 2), dtype=np.float64)
    assert not _same_layout_inputs(sample, (after, "cell", None))
    after.obsm["cell"] = data.obsm["cell"].copy()
    after.obsm["X_umap"] = np.zeros((4, 2))
    assert not _same_layout_inputs(sample, (after, "cell", None))


def test_early_layout_is_scoped_to_pipeline_and_closed_on_ldsc_failure(tmp_path, monkeypatch):
    from concurrent.futures import Future

    from gsMap.report import report_data as rd

    src = tmp_path / "input.h5ad"
    src.touch()
    config = SimpleNamespace(
        concatenated_latent_adata_path=src,
        report_data_dir=tmp_path,
        annotation_list=["domain"],
        latent_representation_cell="cell",
        latent_representation_niche="niche",
        downsampling_n_spots_umap=50_000,
        ldsc_compute_workers=6,
        ldsc_gwas_workers=16,
        ldsc_share_ld=True,
    )
    data = ad.AnnData(
        shape=(20_000, 0),
        obsm={key: np.ones((20_000, 4)) for key in ("cell", "niche")},
    )
    events = []

    def pool(workers):
        events.append(workers)
        return SimpleNamespace(
            submit=lambda *args: Future(),
            shutdown=lambda **kwargs: events.append(kwargs),
        )

    monkeypatch.setattr(rd, "_diagnostic_plot_pool", pool)
    monkeypatch.setattr(rd, "_load_umap_sample", lambda _: (data, "cell", "niche"))
    monkeypatch.setattr(rd, "_available_cpu_count", lambda: 6)
    with rd.prefetch_report_umap(config, n_traits=3):
        assert rd._prefetched_umap.get() is None  # No spare CPU.
    assert not events
    monkeypatch.setattr(rd, "_available_cpu_count", lambda: 8)
    with rd.prefetch_report_umap(config, n_traits=10):
        assert rd._prefetched_umap.get() is None  # All CPUs needed for trait parsing.

    with rd.prefetch_report_umap(config, n_traits=3, during_markers=True):
        src.write_bytes(b"marker stage refreshed diagnostics")
        new_data = data.copy()
        new_data.obs["domain"] = "updated"
        monkeypatch.setattr(rd, "_load_umap_sample", lambda _: (new_data, "cell", "niche"))
        with rd.prefetch_report_umap(config, n_traits=3):
            m = rd.ReportDataManager.__new__(rd.ReportDataManager)
            m.report_data_dir = tmp_path
            m.report_config = config
            m.force_re_run = False
            m.ldsc_results = range(20_000)
            assert m._start_umap() is None
            assert m._umap_job.sample[0] is new_data
            assert events == [2]
    assert events == [2, {"wait": True, "kill_workers": True}]
    events.clear()

    def failing_pipeline():
        with rd.prefetch_report_umap(config, n_traits=3):
            m = rd.ReportDataManager.__new__(rd.ReportDataManager)
            m.report_data_dir = tmp_path
            m.report_config = config
            m.force_re_run = False
            m.ldsc_results = range(20_000)
            assert m._start_umap() is None  # The pipeline owns the one shared pool.
            assert m._umap_job.active_workers() == 2
            assert events == [2]
            raise RuntimeError("LDSC failed")

    with pytest.raises(RuntimeError, match="LDSC failed"):
        failing_pipeline()
    assert events == [2, {"wait": True, "kill_workers": True}]
    assert rd._prefetched_umap.get() is None

    def unreadable_sample(_):
        raise OSError("Cannot read sample yet")

    monkeypatch.setattr(rd, "_load_umap_sample", unreadable_sample)
    with rd.prefetch_report_umap(config, n_traits=3):
        assert rd._prefetched_umap.get() is None
    assert len(events) == 2
