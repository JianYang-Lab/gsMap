"""Shared numeric input and read-through cache must not change trait statistics."""

import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gsMap.spatial_ldsc.data import gwas_cache, loading
from gsMap.spatial_ldsc.data.traits import prepare_shared_trait_arrays, prepare_snp_data_for_blocks


@pytest.fixture
def panel(tmp_path):
    rows = pd.Index(["r4", "r1", "r2", "absent", "r3", "r5", "r6", "r7", "r8"], name="SNP")
    ref = SimpleNamespace(obs_names=rows)
    rng = np.random.default_rng(554)
    baseline = pd.DataFrame(rng.random((len(rows), 2)).astype(np.float32), index=rows)
    weights = pd.DataFrame({"LD_weights": rng.random(len(rows))}, index=rows)
    # The off-panel SNP sets the default cutoff, the second r2 is a
    # duplicate, and the valid final row changes Nbar but can be truncated.
    path = tmp_path / "trait.tsv"
    path.write_text(
        "SNP\tN\tZ\n"
        "outside\t1000000\t3\nr1\t5000\t10\nr2\t2000\t2\nr3\t3000\t1.0276892345\n"
        "r4\t4000\t2\nr2\t9999999\t7\nr5\t-1\t4\nr6\t2\t.\nr7\t.\t2\nr8\t16000\t1\n"
    )
    return baseline, weights, ref, path


def pack(data, blocks, reference=None):
    return prepare_shared_trait_arrays(
        prepare_snp_data_for_blocks(data, blocks),
        name="t",
        filename="t.csv.gz",
        n_ref=9,
        reference=reference,
    )


def same(actual, expected):
    assert actual.keys() == expected.keys()
    for name in actual:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


@pytest.mark.parametrize("cached", [False, True])
def test_shared_reference_matches_individual_and_reapplies_qc(
    panel, tmp_path, monkeypatch, cached
):
    bl, w, ref, path = panel
    cache = tmp_path / "private"
    for cutoff, blocks in [(None, 2), (80, 2), (None, 3)]:
        cfg = SimpleNamespace(chisq_max=cutoff)
        expected, _ = loading.prepare_trait_data(cfg, "a", path, bl, w, ref)
        source = loading.SharedGWASReference.build(bl, w, ref.obs_names, cache if cached else None)
        data = source.prepare(cfg, "a", path)
        same(pack(data, blocks, source), pack(expected, blocks))
        assert data["Nbar"] == np.float32(6000 if cutoff is None else 6250)
        if cached:
            assert len(list(cache.rglob("*.npz"))) == 1
            monkeypatch.setattr(
                gwas_cache, "read_reference_arrays", lambda *a: pytest.fail("cache miss")
            )
        else:
            assert not cache.exists()
    # Baseline values and weights are not cached: a new ST reference
    # with the same SNP IDs must use the current values.
    new_bl, new_w = bl * 2, w * 3
    src = loading.SharedGWASReference.build(
        new_bl, new_w, ref.obs_names, cache if cached else None
    )
    expected, _ = loading.prepare_trait_data(cfg, "a", path, new_bl, new_w, ref)
    same(pack(src.prepare(cfg, "a", path), 2, src), pack(expected, 2))


def test_matrix_with_extra_or_reordered_snps_shares_the_reference(panel):
    bl, w, ref, path = panel
    cfg = SimpleNamespace(chisq_max=None)
    matrix = pd.Index(["extra", *ref.obs_names[::-1], "last"])
    matrix_ref = SimpleNamespace(obs_names=matrix)
    source = loading.SharedGWASReference.build(bl, w, matrix)
    expected, _ = loading.prepare_trait_data(cfg, "t", path, bl, w, matrix_ref)
    data = source.prepare(cfg, "t", path)
    np.testing.assert_array_equal(data["snp_positions"], expected["snp_positions"])
    actual, expected = (
        prepare_shared_trait_arrays(
            prepare_snp_data_for_blocks(d, 2), name="t", filename="f", n_ref=11, reference=r
        )
        for d, r in [(data, source), (expected, None)]
    )
    same(actual, expected)


def test_cache_invalidation_and_corruption(panel, tmp_path):
    bl, w, ref, path = panel
    cfg = SimpleNamespace(chisq_max=None)
    src = loading.SharedGWASReference.build(bl, w, ref.obs_names, tmp_path)
    original = src.prepare(cfg, "t", path)
    (entry,) = tmp_path.rglob("*.npz")
    assert entry.stat().st_mode & 0o077 == 0
    entry.write_bytes(b"incomplete file")
    same(src.prepare(cfg, "t", path), original)
    with np.load(entry, allow_pickle=False) as archive:
        assert archive["mask"].dtype == np.uint8
        assert len(archive["mask"]) == (len(bl) + 7) // 8
    # Reordering the reference invalidates offsets. Renaming a file into
    # the same path with the same length and timestamp must not hit either.
    rev = loading.SharedGWASReference.build(
        bl.iloc[::-1], w.iloc[::-1], ref.obs_names[::-1], tmp_path
    )
    expected, _ = loading.prepare_trait_data(
        cfg, "t", path, bl.iloc[::-1], w.iloc[::-1], SimpleNamespace(obs_names=ref.obs_names[::-1])
    )
    same(pack(rev.prepare(cfg, "t", path), 2, rev), pack(expected, 2))
    assert len(list(tmp_path.rglob("*.npz"))) == 2
    replacement = tmp_path / "new.tsv"
    replacement.write_text(path.read_text().replace("16000", "26000"))
    os.utime(replacement, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
    replacement.replace(path)
    assert src.prepare(cfg, "t", path)["Nbar"] == np.float32(8000)
    assert len(list(tmp_path.rglob("*.npz"))) == 3
    path.unlink()
    with pytest.raises(FileNotFoundError):
        src.prepare(cfg, "t", path)


def test_cache_simultaneous_fill_and_readonly_fallback(panel, tmp_path, monkeypatch):
    bl, w, ref, path = panel
    cfg = SimpleNamespace(chisq_max=None)
    src = loading.SharedGWASReference.build(bl, w, ref.obs_names, tmp_path / "cache")
    expected = loading.SharedGWASReference.build(bl, w, ref.obs_names).prepare(cfg, "t", path)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for item in pool.map(lambda n: src.prepare(cfg, str(n), path), range(12)):
            same(item, expected)
    assert len(list(tmp_path.rglob("*.npz"))) == 1
    assert not list(tmp_path.rglob("*.partial"))

    def fail(*a, **kw):
        raise OSError("no space")

    monkeypatch.setattr(gwas_cache.np, "savez", fail)
    src = loading.SharedGWASReference.build(bl, w, ref.obs_names, tmp_path / "full")
    same(src.prepare(cfg, "t", path), expected)
    assert not list((tmp_path / "full").rglob("*.partial"))


def test_misaligned_and_non_tabular_inputs_use_original_reader(panel, tmp_path):
    bl, w, ref, path = panel
    build = loading.SharedGWASReference.build
    assert build(bl, w.iloc[::-1], ref.obs_names) is None
    assert build(bl, w, ref.obs_names[1:]) is None  # a reference SNP without a matrix row
    assert build(bl, w, ref.obs_names.append(ref.obs_names[:1])) is None
    assert build(bl.assign(extra=1), w, ref.obs_names) is None
    for index in [pd.RangeIndex(len(bl)), pd.Index([1, *bl.index[1:]])]:
        assert build(bl.set_axis(index), w.set_axis(index), index) is None
        assert loading.read_reference_sumstats(path, index) is None
    path.write_text("SNP N Z\nr2 5000 2\nr1 5001 1\n")
    src = build(bl, w, ref.obs_names, tmp_path)
    assert src.prepare(SimpleNamespace(chisq_max=None), "t", path) is None
    assert not list(tmp_path.rglob("*.npz"))


def test_packed_cache_constant_sample_size_and_empty_matches(panel, tmp_path):
    bl, w, ref, path = panel
    src = loading.SharedGWASReference.build(bl, w, ref.obs_names, tmp_path)
    cfg = SimpleNamespace(chisq_max=None)
    path.write_text("SNP\tN\tZ\nr1\t2000\t1.25\nr8\t2000\t1.4\n")
    initial = src.prepare(cfg, "first", path)
    same(src.prepare(cfg, "second", path), initial)
    (entry,) = tmp_path.rglob("*.npz")
    with np.load(entry, allow_pickle=False) as f:
        assert f["n"].size == 1
    np.testing.assert_array_equal(initial["snp_positions"], [1, 8])
    path.write_text("SNP\tN\tZ\nmissing\t1000\t2\n")
    assert src.prepare(cfg, "first", path)["N"].size == 0
    assert src.prepare(cfg, "second", path)["N"].size == 0
