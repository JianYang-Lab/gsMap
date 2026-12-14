"""Four-column fast path: exact trait masks/weights and bounded CPU/GPU paths."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
from scipy.special import log_ndtr

from gsMap.spatial_ldsc.backends.cpu_moments import CPUMomentRegression
from gsMap.spatial_ldsc.backends.moment_design import (
    gene_hsq,
    prepare_moment_design,
    supports_moments,
)
from gsMap.spatial_ldsc.execution.shared import _select_moments


def fixture_data(blocks=7, cells=17, traits=3):
    rng = np.random.default_rng(987)
    rows, genes = blocks * 140, 23
    a = sparse.random(rows, genes, density=0.2, random_state=rng, dtype=np.float32).tocsr()
    marker = rng.uniform(0.1, 4, (genes, cells)).astype(np.float32)
    prepared = []
    for t in range(traits):
        size = rows - t * blocks * 2
        idx = rng.permutation(rows)[:size].astype(np.int32)
        n = rng.uniform(10000, 50000, size).astype(np.float32)
        nbar = np.float32(n.mean() + 123)  # pre-truncation mean, not recomputed
        bs = rng.uniform(0.1, 4, (size, 2)).astype(np.float32)
        y = rng.chisquare(2, size).astype(np.float32)
        if t == 1:
            y *= 0.1  # initializer clips at zero
        if t == 2:
            y *= 100  # initializer clips at one
        base = np.column_stack((bs * n[:, None] / nbar, np.ones(size, np.float32)))
        prepared.append(
            dict(
                indices=idx,
                N=n,
                Nbar=nbar,
                baseline=base,
                baseline_sum=bs.sum(1),
                chisq=y,
                w_ld=rng.uniform(0.2, 8, size).astype(np.float32),
            )
        )
    return a, marker, prepared


def reference(a, marker, prepared, blocks):
    import jax
    import jax.numpy as jnp

    from gsMap.spatial_ldsc.execution.shared import PARAMETER_KEYS
    from gsMap.spatial_ldsc.kernels.jax_regression import process_spatial_ldsc_batch

    ld = np.asarray(a @ marker, dtype=np.float32)
    return np.asarray(
        [
            jax.device_get(
                process_spatial_ldsc_batch(
                    blocks,
                    jnp.asarray(ld[d["indices"]]),
                    *(jnp.asarray(d[k]) for k in PARAMETER_KEYS),
                )
            )
            for d in prepared
        ]
    )


def compare(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    assert (actual[:, 1] > 0).all()
    logp = -log_ndtr(-actual[:, 0] / actual[:, 1]) / np.log(10)
    old = -log_ndtr(-expected[:, 0] / expected[:, 1]) / np.log(10)
    assert np.max(np.abs(logp - old)) < 0.1
    np.testing.assert_allclose(actual, expected, rtol=0.008, atol=2e-7)


@pytest.mark.parametrize(
    ("blocks", "cells", "traits"), [(3, 1, 1), (7, 17, 3), (11, 37, 5), (200, 7, 2)]
)
def test_cpu_moments(blocks, cells, traits):
    from numba import get_num_threads

    a, marker, prepared = fixture_data(blocks, cells, traits)
    old_threads = get_num_threads()
    backend = CPUMomentRegression(a, prepared, blocks, threads=2, trait_batch=2)
    expected = reference(a, marker, prepared, blocks)
    result = backend.compute(marker)
    compare(result, expected)
    assert get_num_threads() == old_threads
    # Tail changes and buffer reuse cannot mutate a completed result.
    saved = result.copy()
    compare(backend.compute(marker[:, :1]), reference(a, marker[:, :1], prepared, blocks))
    np.testing.assert_array_equal(result, saved)
    backend.close()


def test_cpu_grouped_moments_preserve_single_row_updates_and_partial_sums():
    from gsMap.spatial_ldsc.backends.cpu_moments import _add_rows

    # The same kernel takes only the scalar tail when called for one SNP.
    # Nonzero starts, gaps in positions and a prior partial sum are intentional.
    rng = np.random.default_rng(789)
    spatial = rng.random((399, 19), dtype=np.float32)
    positions = np.arange(13, 13 + 160 * 2, 2, dtype=np.int32)[None, :]
    features = rng.random((1, 6, 160), dtype=np.float32)
    features[:, 0] *= 50_000
    features[:, 5] += 1
    h = rng.random((1, 19), dtype=np.float32)
    args = (spatial, positions, features, np.array([25123], np.float32), h, 13, 0)
    initial = rng.random((14, 19), dtype=np.float32)
    reference = initial.copy()
    for row in range(3, 140):
        _add_rows(reference, *args, row, row + 1)
        if row < 20 or row >= 129:
            actual = initial.copy()
            _add_rows(actual, *args, 3, row + 1)
            np.testing.assert_array_equal(actual, reference)


def test_streamed_cpu_matches_materialized_across_masked_blocks_and_tail():
    # Non-divisible block sizes, holes between SNPs, a tiny tail and a block
    # spanning multiple 512-SNP tiles. Force the reference via trait grouping.
    blocks = 17
    a, marker, prepared = fixture_data(blocks, 23, 3)
    a = sparse.vstack([a] * 28, format="csr")
    for t, d in enumerate(prepared):
        rows = np.flatnonzero(np.arange(a.shape[0]) % (7 + t) != t)
        n = len(rows) // blocks * blocks
        d["indices"] = rows[:n].astype(np.int32)
        for key in ("baseline", "N", "chisq", "baseline_sum", "w_ld"):
            d[key] = d[key][np.arange(n) % len(d[key])]
    streamed = CPUMomentRegression(a, prepared, blocks, threads=3)
    reference_backend = CPUMomentRegression(a, prepared, blocks, threads=3, trait_batch=2)
    assert streamed._tile_plan is not None
    assert reference_backend._tile_plan is None
    for x in (marker, marker[:, :1]):
        np.testing.assert_array_equal(streamed.compute(x), reference_backend.compute(x))
        assert streamed.output is None
        assert reference_backend.output.shape == (a.shape[0], x.shape[1])


def test_stream_plan_balances_nonzeros_without_reordering_blocks():
    from gsMap.spatial_ldsc.backends.cpu_moments import _plan_streaming

    rows = np.arange(80000, dtype=np.int32)
    design = {"lengths": [len(rows)], "positions": rows[None, :]}
    nnz = np.where(rows < 40000, 25, 1)
    indptr = np.r_[0, nnz.cumsum()]
    plan = _plan_streaming(design, len(rows), 8, 2, 4, indptr)
    assert plan[0, 1] < 4
    np.testing.assert_array_equal(plan[0, [1, 3]], plan[1, [0, 2]])
    np.testing.assert_array_equal(plan[:, 2:], plan[:, :2] * 10000)
    assert plan[0, 0] == 0
    assert plan[-1, 1] == 8


def test_stream_plan_rejects_unordered_and_disjoint_trait_masks():
    from gsMap.spatial_ldsc.backends.cpu_moments import _plan_streaming

    rows = np.arange(32768, dtype=np.int32)
    design = {"lengths": [len(rows)] * 2, "positions": np.stack([rows, rows + len(rows)])}
    assert _plan_streaming(design, 65536, 8, 4, 4) is None
    design["positions"][1] = rows
    assert _plan_streaming(design, 65536, 8, 4, 4) is not None
    design["positions"][1, :2] = [1, 0]
    assert _plan_streaming(design, 65536, 8, 4, 4) is None


def test_ordered_gene_projection_matches_selected_csr_product_exactly():
    a, _, prepared = fixture_data()
    for trait in prepared:
        trait["indices"].sort()
    design = prepare_moment_design(a, prepared, 7)
    for i, trait in enumerate(prepared):
        n = trait["N"].astype(np.float64)
        expected = a[trait["indices"]].T @ n / len(n)
        np.testing.assert_array_equal(design["q"][i], expected.astype(np.float32))
        np.testing.assert_array_equal(
            design["features"][i, 5, : len(n)], np.maximum(trait["w_ld"], 1)
        )


def test_gene_projection_and_validation():
    a, marker, prepared = fixture_data()
    design = prepare_moment_design(a, prepared, 7)
    expected = []
    for d in prepared:
        ld = (a @ marker)[d["indices"]]
        expected.append(
            np.clip(
                10000
                * (d["chisq"].mean() - 1)
                / np.mean(d["N"][:, None] * (ld + d["baseline_sum"][:, None]), axis=0),
                0,
                1,
            )
        )
    np.testing.assert_allclose(gene_hsq(design, marker), expected, rtol=2e-5, atol=1e-7)
    np.testing.assert_array_equal(design["nbar"], [d["Nbar"] for d in prepared])
    for invalid in (-1, a.shape[0]):
        bad = [{**prepared[0], "indices": prepared[0]["indices"].copy()}]
        bad[0]["indices"][0] = invalid
        with pytest.raises(ValueError, match="mapping"):
            prepare_moment_design(a, bad, 7)
    bad = [{**prepared[0], "indices": np.zeros_like(prepared[0]["indices"])}]
    with pytest.raises(ValueError, match="mapping"):
        prepare_moment_design(a, bad, 7)
    with pytest.raises(ValueError, match="blocks"):
        prepare_moment_design(a, prepared, 1)


def test_small_gpu_solver_matches_independent_double_precision_delete_block_fits():
    import jax

    from gsMap.spatial_ldsc.kernels.packed_jackknife import finish_moments

    # Keep the input tiles FP32, like Triton. This tiny layout also exercises
    # multiple traits, the 14-field ordering and a near-collinear spatial term.
    rng = np.random.default_rng(572)
    traits, blocks, tiles, cells = 2, 200, 3, 4
    x = rng.normal(size=(traits, blocks, tiles, cells, 12, 4))
    x[..., 3] = 1.0
    x[..., 0] = x[..., 1] + 0.3 * x[..., 0]
    y = rng.normal(size=x.shape[:-1] + (1,))
    xt = x.swapaxes(-2, -1)
    xx = xt @ x
    xy = (xt @ y)[..., 0]
    r, c = np.triu_indices(4)
    packed = np.concatenate((xx[..., r, c], xy), axis=-1).swapaxes(-1, -2).astype("f4")
    nbar = np.array([14000, 97000], dtype=np.float32)
    was_enabled = jax.config.x64_enabled
    result = np.asarray(finish_moments(blocks, packed, nbar))
    assert was_enabled == jax.config.x64_enabled
    assert result.dtype == np.float32
    # The independent fit below uses the original (unpacked) design products.
    xx, xy = xx.sum(axis=2), xy.sum(axis=2)
    total, rhs = xx.sum(axis=1, keepdims=True), xy.sum(axis=1, keepdims=True)
    full = np.linalg.solve(total, rhs[..., None])[..., 0, 0]
    deleted = np.linalg.solve(total - xx, (rhs - xy)[..., None])[..., 0, 0]
    pseudo = blocks * full - (blocks - 1) * deleted
    expected = np.stack(
        (pseudo.mean(axis=1), pseudo.std(axis=1, ddof=1) / np.sqrt(blocks)), axis=1
    )
    np.testing.assert_allclose(result * nbar[:, None, None], expected, rtol=2e-5, atol=1e-7)


def test_general_fallback():
    a, marker, prepared = fixture_data()
    config = SimpleNamespace(ldsc_regression_backend="auto", n_blocks=7, ldsc_trait_batch_size=4)
    extra = [
        {**d, "baseline": np.column_stack((d["baseline"], np.ones(len(d["N"]))))} for d in prepared
    ]
    assert not supports_moments(a, extra)
    assert _select_moments(config, a, extra, None, "cpu") is None
    assert _select_moments(config, None, prepared, None, "gpu") is None
    config.ldsc_regression_backend = "moments"
    with pytest.raises(ValueError, match="Moments require"):
        _select_moments(config, a, extra, None, "cpu")
    backend = CPUMomentRegression(a, prepared, 7)
    with pytest.raises(ValueError):
        backend.compute(marker[:-1])
    with pytest.raises(ValueError, match="Non-finite"):
        backend.compute(marker * np.nan)


def test_moment_cli_controls():
    import click
    from typer.main import get_command

    from gsMap.cli import app
    from gsMap.config.spatial_ldsc_config import SpatialLDSCComputeConfig

    assert SpatialLDSCComputeConfig().ldsc_regression_backend == "auto"
    for command_name in ("spatial-ldsc", "quick-mode"):
        command = get_command(app).commands[command_name]
        options = {p.name: p for p in command.params}
        with click.Context(command) as ctx:
            option = options["ldsc_regression_backend"]
            assert option.get_default(ctx) == "auto"
            for value in ("jax", "moments"):
                assert option.process_value(ctx, value) == value
            with pytest.raises(click.BadParameter):
                option.process_value(ctx, "typo")


def test_prefetch_is_bounded_ordered_and_joins_on_close():
    import threading

    from gsMap.spatial_ldsc.execution.shared import _prefetched_chunks

    calls = []
    lock = threading.Lock()

    def fetch(index, deferred):
        assert deferred
        with lock:
            calls.append(index)
        return index

    source = SimpleNamespace(
        marker_score_adata=SimpleNamespace(X=np.ones((20, 2))),
        chunk_starts=list(range(20)),
        fetch_chunk=fetch,
    )
    stream = _prefetched_chunks(source, SimpleNamespace(ldsc_read_workers=4))
    assert next(stream) == 0
    stream.close()
    assert len(calls) <= 9  # depth8 plus the next slot, never all20
    assert len(calls) == len(set(calls))
    assert set(calls).issubset(range(9))
    assert list(_prefetched_chunks(source, SimpleNamespace(ldsc_read_workers=1))) == list(
        range(20)
    )


def test_failure_discards_partial_results(tmp_path, monkeypatch):
    from gsMap.spatial_ldsc.data.chunks import SpatialLDChunkSource
    from gsMap.spatial_ldsc.execution import shared as multitrait

    a, marker, prepared = fixture_data(blocks=3, cells=7, traits=1)
    prepared[0]["name"] = "trait"
    config = SimpleNamespace(
        project_name="bad",
        sample_filter=None,
        cell_indices_range=None,
        n_blocks=3,
        ldsc_trait_batch_size=4,
        ldsc_regression_backend="auto",
    )
    source = SpatialLDChunkSource(
        "weight_matrix",
        [0, 3, 6],
        3,
        7,
        np.arange(7),
        np.array([f"s{i}" for i in range(7)]),
        ldscore_snp_positions=np.arange(a.shape[0]),
        marker_score_adata=SimpleNamespace(X=marker.T),
        marker_score_gene_indices=np.arange(marker.shape[0]),
    )
    calls = []

    class InvalidMoments:
        def compute(self, g):
            return np.full((1, 2, g.shape[1]), np.nan)

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(multitrait, "_select_moments", lambda *args: InvalidMoments())
    with pytest.raises(FloatingPointError, match="invalid"):
        multitrait.run_shared_chunks(source, config, prepared, a, tmp_path, 7)
    assert calls == ["closed"]
    assert not list(tmp_path.glob("*.csv.gz"))
    assert not list(tmp_path.glob("*.partial*"))


@pytest.mark.skipif(os.environ.get("JAX_PLATFORMS") != "cuda", reason="CUDA opt-in required")
def test_direct_csr_dispatch_requires_compact_v100_panel(monkeypatch):
    import torch

    from gsMap.spatial_ldsc.backends.gpu_moments import _use_direct_csr
    from gsMap.spatial_ldsc.backends.ldscore import TorchLDScoreBackend

    monkeypatch.delenv("GSMAP_GPU_LDSCORE_BACKEND", raising=False)
    backend = object.__new__(TorchLDScoreBackend)
    backend.device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Tesla V100-SXM2-32GB")
    panel = sparse.csr_matrix(
        (np.ones(256), (np.zeros(256, dtype=int), np.arange(256))), shape=(65537, 257)
    )
    assert _use_direct_csr(panel, backend)
    assert not _use_direct_csr(panel[:1000], backend)
    long_row = sparse.csr_matrix(
        (np.ones(257), (np.zeros(257, dtype=int), np.arange(257))), shape=panel.shape
    )
    assert not _use_direct_csr(long_row, backend)
    wide = panel.copy()
    wide.indptr = wide.indptr.astype(np.int64)
    assert not _use_direct_csr(wide, backend)
    strided = panel.copy()
    strided.data = np.ones(512)[::2]
    assert not _use_direct_csr(strided, backend)
    monkeypatch.setenv("GSMAP_GPU_LDSCORE_BACKEND", "torch")
    assert not _use_direct_csr(panel, backend)
    monkeypatch.delenv("GSMAP_GPU_LDSCORE_BACKEND")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "NVIDIA A100")
    assert not _use_direct_csr(panel, backend)


@pytest.mark.skipif(os.environ.get("JAX_PLATFORMS") != "cuda", reason="CUDA opt-in required")
def test_direct_csr_matches_double_reference_with_empty_odd_and_tail_rows(monkeypatch):
    from gsMap.spatial_ldsc.backends.gpu_moments import _multiply_csr, _use_direct_csr
    from gsMap.spatial_ldsc.backends.ldscore import TorchLDScoreBackend

    rng = np.random.default_rng(741)
    mat = rng.standard_normal((11, 257), dtype=np.float32)
    mat[0] = mat[9] = 0
    for row, length in [(1, 1), (3, 2), (4, 17), (8, 256), (10, 5)]:
        mat[row, length:] = 0
    a = sparse.csr_matrix(mat)
    marker = rng.standard_normal((257, 128), dtype=np.float32)
    ld = TorchLDScoreBackend(a)
    try:
        assert not _use_direct_csr(a, ld)
        expected = (a.astype(np.float64) @ marker.astype(np.float64)).astype(np.float32)
        got, _ = ld.compute_torch(marker, csr_kernel=_multiply_csr)
        assert np.array_equal(got.cpu().numpy(), expected)
        normal, _ = ld.compute_torch(marker[:, :7])
        np.testing.assert_allclose(normal.cpu().numpy(), expected[:, :7], rtol=2e-5, atol=3e-5)
        monkeypatch.setenv("GSMAP_GPU_LDSCORE_BACKEND", "torch")
        assert not _use_direct_csr(a, ld)
    finally:
        ld.close()


@pytest.mark.skipif(os.environ.get("JAX_PLATFORMS") != "cuda", reason="CUDA opt-in required")
@pytest.mark.parametrize(
    ("blocks", "cells", "traits"),
    [(3, 1, 1), (7, 17, 3), (11, 37, 5), (200, 100, 4), (7, 7, 19), (8, 128, 5), (11, 128, 3)],
)
def test_gpu_moments(blocks, cells, traits):
    import jax
    import torch

    from gsMap.spatial_ldsc.backends.gpu_moments import GPUMomentRegression
    from gsMap.spatial_ldsc.backends.ldscore import TorchLDScoreBackend

    assert jax.default_backend() == "gpu"
    a, marker, prepared = fixture_data(blocks, cells, traits)
    ld = TorchLDScoreBackend(a)
    backend = GPUMomentRegression(a, prepared, blocks, ld, trait_batch=4)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        results, owners = backend.compute(marker)
        assert torch.backends.cuda.matmul.allow_tf32
        compare(np.concatenate(jax.device_get(results)), reference(a, marker, prepared, blocks))
        torch.cuda.empty_cache()
        tail, tail_owners = backend.compute(marker[:, :1])
        compare(
            np.concatenate(jax.device_get(tail)), reference(a, marker[:, :1], prepared, blocks)
        )
        if cells == 128 and traits == 3:
            # Force the direct kernel even with this small synthetic panel.
            backend.direct_csr = True
            half = marker.astype(np.float16)
            for width in (128, 7):
                slab = half[:, :width]
                expected, _ = backend.compute(slab.astype(np.float32))
                actual, keepalive = backend.compute(slab)
                assert keepalive[1].dtype == torch.float32
                np.testing.assert_array_equal(keepalive[1].cpu().numpy(), slab)
                np.testing.assert_array_equal(
                    np.concatenate(jax.device_get(actual)),
                    np.concatenate(jax.device_get(expected)),
                )
            for bad in (np.nan, np.inf, -np.inf):
                half[-1, -1] = bad
                with pytest.raises(ValueError, match="Non-finite marker"):
                    backend.compute(half)
    finally:
        jax.effects_barrier()
        backend.close()
        ld.close()
