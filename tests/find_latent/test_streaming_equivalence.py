"""Bounded-memory code paths must reproduce the whole-matrix computation exactly."""

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler, TensorDataset

from gsMap.find_latent.find_latent_representation import (
    ShuffledBatches,
    _stream_latent_representation_outputs,
)
from gsMap.find_latent.gnn.gcn import GCN, build_graph_for_mode
from gsMap.find_latent.gnn.propagation import (
    _HopWindow,
    iter_propagated_blocks,
    spatial_processing_order,
)
from gsMap.find_latent.gnn.st_model import StEmbeding
from gsMap.find_latent.section_data import SectionDataSource
from gsMap.find_latent.st_process import (
    InferenceData,
    convert_to_human_genes,
)
from gsMap.utils.csr_rows import select_columns, stack_rows


def _expression(n_cells, n_genes, seed=0, density=0.2):
    rng = np.random.default_rng(seed)
    matrix = sp.random(n_cells, n_genes, density, "csr", np.float32, rng)
    matrix.data[:] = rng.integers(1, 30, matrix.nnz)
    return matrix


def _assert_same_anndata(observed, expected):
    pd.testing.assert_frame_equal(observed.obs, expected.obs, check_exact=True)
    pd.testing.assert_frame_equal(observed.var, expected.var, check_exact=True)
    assert set(observed.layers) == set(expected.layers)
    pairs = [(observed.X, expected.X)]
    pairs += [(observed.layers[key], expected.layers[key]) for key in expected.layers]
    for left, right in pairs:
        for part in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(left, part), getattr(right, part))
        assert left.dtype == right.dtype
    assert set(observed.obsm) == set(expected.obsm)
    for key, values in expected.obsm.items():
        np.testing.assert_array_equal(observed.obsm[key], values)
        assert observed.obsm[key].dtype == values.dtype
    assert set(observed.uns) == set(expected.uns)
    for key, value in expected.uns.items():
        np.testing.assert_equal(observed.uns[key], value)


@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize(
    ("mode", "options"),
    [
        ("symmetric_knn", {}),
        ("weighted_radius", {"radius": 2.0, "sigma": 0.7}),
        ("section_aware_3d", {}),
    ],
)
def test_streamed_propagation_matches_whole_graph(mode, options, depth):
    rng = np.random.default_rng(1)
    sections = np.repeat(np.arange(3), 200)
    coords = np.column_stack([rng.random((600, 2)) * 20, sections * 0.5])
    if mode == "section_aware_3d":
        options = {"section_labels": sections}
    else:
        coords = coords[:, :2]
    graph = build_graph_for_mode(coords, np.arange(600), mode, 6, **options)
    expression = _expression(600, 37)
    weights = None if graph.weights is None else torch.from_numpy(graph.weights)
    dense = torch.from_numpy(expression.toarray())
    expected = GCN(depth)(dense, torch.from_numpy(graph.edges.T), weights)

    for rows in (spatial_processing_order(coords), rng.permutation(600)[:151]):
        results = {}
        for block_rows in (64, 1000):
            observed = torch.full((len(rows), depth * 37), torch.nan)
            for selection, focal, propagated in iter_propagated_blocks(
                expression, graph, depth, rows, block_rows=block_rows
            ):
                torch.testing.assert_close(focal, dense[rows[selection]], rtol=0, atol=0)
                observed[selection] = propagated
            torch.testing.assert_close(observed, expected[rows], rtol=2e-6, atol=1e-6)
            results[block_rows] = observed
        assert torch.equal(results[64], results[1000])


def test_propagation_window_is_bounded_in_spatial_order(monkeypatch):
    side = 60
    coords = np.stack(np.divmod(np.arange(side**2), side), axis=1).astype(float)
    shuffled = np.random.default_rng(0).permutation(side**2)
    coords = coords[shuffled]
    graph = build_graph_for_mode(coords, np.arange(side**2), "symmetric_knn", 8)
    capacities = []
    original = _HopWindow.__init__

    def record(self, *args):
        original(self, *args)
        capacities.append(self.capacity)

    monkeypatch.setattr(_HopWindow, "__init__", record)
    blocks = iter_propagated_blocks(
        _expression(side**2, 5), graph, 3, spatial_processing_order(coords), block_rows=2 * side
    )
    assert sum(len(focal) for _, focal, _ in blocks) == side**2
    assert len(capacities) == 2
    assert max(capacities) <= 10 * side


@pytest.mark.parametrize("variational", [True, False])
def test_embeddings_do_not_depend_on_block_order(tmp_path, variational):
    model = StEmbeding(
        input_size=[6, 6],
        hidden_size=16,
        embedding_size=4,
        batch_embedding_size=4,
        out_put_size=6,
        batch_size=1,
        class_size=1,
        distribution="nb",
        module_dim=4,
        hidden_gmf=16,
        n_modules=2,
        nhead=2,
        n_enc_layer=1,
        use_tf=False,
        variational=variational,
    )
    expression = torch.rand(1100, 6)
    params = SimpleNamespace(embedding_size=4, latent_dir=tmp_path)
    inference = InferenceData(["g"], 1, model, None, params, SimpleNamespace(classes_=["only"]))

    torch.manual_seed(3)
    expected = []
    with torch.inference_mode():
        for batch in expression.split(512):
            batch = batch.to(inference.device)
            expected.append([z.cpu() for z in model.eval().encode([batch, batch])])
    order = np.concatenate((np.random.default_rng(0).permutation(1024), np.arange(1024, 1100)))
    blocks = ((rows, expression[rows], expression[rows]) for rows in np.split(order, [512, 1024]))
    torch.manual_seed(3)
    observed = inference._encode_rows(np.zeros(1100, dtype=np.int64), blocks)
    for index in range(2):
        np.testing.assert_allclose(
            observed[index], torch.cat([z[index] for z in expected]), rtol=2e-5, atol=2e-6
        )


def test_index_batches_match_row_wise_loading():
    dataset = TensorDataset(torch.arange(103), torch.rand(103, 3))
    subset = torch.randperm(103)[:80]

    def batches(loader):
        torch.manual_seed(5)
        return [batch for _ in range(2) for batch in loader]

    expected = batches(DataLoader(dataset, batch_size=16, sampler=SubsetRandomSampler(subset)))
    observed = batches(DataLoader(dataset, sampler=ShuffledBatches(subset, 16), batch_size=None))
    assert len(expected) == len(observed) == 2 * len(ShuffledBatches(subset, 16))
    for left, right in zip(expected, observed, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(left, right, strict=True))


def test_csr_selection_and_stacking_match_scipy():
    matrix = _expression(50, 40)
    columns = np.random.default_rng(0).permutation(40)[:17]
    selected = select_columns(matrix, columns)
    assert selected.has_canonical_format
    np.testing.assert_array_equal(selected.toarray(), matrix[:, columns].toarray())
    targets = np.random.default_rng(1).permutation(50)
    blocks = [matrix[:20], matrix[20:21], matrix[21:]]
    stacked = stack_rows(blocks, targets)
    assert not blocks
    np.testing.assert_array_equal(stacked[targets].toarray(), matrix.toarray())


@pytest.mark.parametrize("layer", ["X", "counts"])
def test_streamed_section_output_equals_in_memory_output(tmp_path, layer):
    counts = _expression(60, 420, density=0.4)
    counts[7] = 0
    counts.eliminate_zeros()
    other = counts.copy()
    other.data = np.log1p(other.data)
    data = ad.AnnData(
        counts if layer == "X" else other,
        obs=pd.DataFrame(
            # The only cell of the last category fails QC.
            {"kind": pd.Categorical(np.where(np.arange(60) == 7, "z", ["a", "b"] * 30))},
            index=[f"c{i}" for i in range(60)],
        ),
        layers={"other": other} | ({} if layer == "X" else {layer: counts}),
        obsm={"spatial": np.random.default_rng(0).random((60, 2))},
        uns={"note": "kept", "kind_colors": ["#000000", "#111111", "#222222"]},
    )
    data.var_names = [f"g{i}" for i in range(420)]
    data.write_h5ad(tmp_path / "s.h5ad")
    # Reordered genes, one gene without a homolog and one repeated human symbol.
    homologs = {f"g{i}": f"H{i}" for i in reversed(range(1, 420))} | {"g3": "H9"}
    params = SimpleNamespace(
        data_layer=layer, cell_qc_chunk_size=13, latent_dir=None, spatial_key="spatial"
    )
    source = SectionDataSource(tmp_path / "s.h5ad", params)
    source.summary()
    embeddings = {"emb": np.arange(59.0)[:, None]}

    expected = convert_to_human_genes(source.load(all_obsm=True), homologs, species="MOUSE")
    if layer == "counts":
        expected.obs["depth"] = np.asarray(expected.layers[layer].sum(axis=1)).ravel()
    expected.obsm.update(embeddings)
    expected.write_h5ad(tmp_path / "expected.h5ad")

    config = SimpleNamespace(latent_dir=tmp_path, species="MOUSE", data_layer=layer)
    output = _stream_latent_representation_outputs(
        source, embeddings, homologs, sample_name="s", config=config
    )
    expected = ad.read_h5ad(tmp_path / "expected.h5ad")
    observed = ad.read_h5ad(output["s"])
    assert list(observed.uns["kind_colors"]) == ["#000000", "#111111"]
    assert observed.shape == (59, 418)
    for matrix in (expected.X, *expected.layers.values()):
        matrix.sort_indices()
    _assert_same_anndata(observed, expected)
