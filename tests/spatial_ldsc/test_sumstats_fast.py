"""Early SNP pruning must not change full-file QC or reference alignment."""

import bz2
import gzip
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from gsMap.spatial_ldsc.data import loading, sumstats
from gsMap.spatial_ldsc.data.sumstats import read_reference_sumstats


def first_rows(snps, reference):
    ids = sumstats._StringColumn(1)  # also covers growing columns
    for chunk in [*snps.chunks, *getattr(reference, "chunks", [reference])]:
        ids.append(chunk)
    return sumstats._reference_rows(ids, len(snps))


def test_exact_utf8_lookup_with_chunk_offsets_and_hash_collisions(monkeypatch):
    # 'ab' and 'bX' produce the same decimal hash; 'ab' is duplicated.
    snps = pa.chunked_array(
        [pa.array(["skip", "ab", "bX", "rs1"])[1:], pa.array(["chr1:1:A:T", "ab", "é", "0" * 130])]
    )
    reference = pa.chunked_array([["bX", "absent", "ab"], ["0" * 130, "é", "ab"]])
    expected = first_rows(snps, reference)
    monkeypatch.setattr(sumstats, "_MIN_FAST_LOOKUP_ROWS", 1)
    actual = first_rows(snps, reference)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(actual[1], [1, -1, 0, 6, 5, 0])


def test_packed_lookup_skips_other_tags_but_returns_first_exact_row(monkeypatch):
    # Four rows give an eight-slot table. These two keys have identical
    # low three bits, distinct high tags, and both occur twice.
    snps = pa.chunked_array([["rs1", "rs9"], ["rs9", "rs1"]])
    reference = pa.array(["rs9", "rs1", "rs1", "no-match"])
    monkeypatch.setattr(sumstats, "_MIN_FAST_LOOKUP_ROWS", 1)
    keep, indices = first_rows(snps, reference)
    np.testing.assert_array_equal(keep, [True, True, False, False])
    np.testing.assert_array_equal(indices, [1, 0, 0, -1])
    # A future change in the fast lookup limit must never truncate an ID.
    assert sumstats._lookup_utf8(np.empty(0, np.uint8), np.empty(0, np.int32), 1 << 25, 8) is None


def test_reference_lookup_fallback_after_probe_limit(monkeypatch):
    # IDs ending in ten identical characters all start at the same slot
    # in a 256-slot table, exhausting the bounded probe count.
    ids = [f"{i}0000000000" for i in range(140)]
    snps = pa.chunked_array([ids, [ids[0]]])
    reference = pa.array([ids[-1], ids[0], "missing"])
    monkeypatch.setattr(sumstats, "_MIN_FAST_LOOKUP_ROWS", 1)
    keep, indices = first_rows(snps, reference)
    np.testing.assert_array_equal(indices, [139, 0, -1])
    assert keep.sum() == 140
    assert not keep[-1]


def test_parallel_reference_reads_keep_snp_order_and_values(tmp_path, monkeypatch):
    monkeypatch.setattr(loading, "available_cpu_count", lambda: 4)
    path = tmp_path / "panel.h5ad"
    matrix = ad.AnnData(np.arange(12).reshape(6, 2))
    matrix.obs_names = [f"r{c}_{i}" for c in (1, 2, 10) for i in (1, 2)]
    matrix.write_h5ad(path)
    for c in (2, 10, 1):
        pd.DataFrame(
            {"CHR": c, "SNP": [f"r{c}_2", f"r{c}_1"], "BP": [2, 1], "LD": [2 * c, c]}
        ).to_csv(tmp_path / f"weights.{c}.l2.ldscore.gz", index=False, sep="\t")
    config = SimpleNamespace(w_ld_dir=tmp_path, ldsc_read_workers=1)
    serial, _ = loading._read_ld_inputs(config, path)
    config.ldsc_read_workers = 8
    parallel, loaded = loading._read_ld_inputs(config, path)
    pd.testing.assert_frame_equal(serial, parallel)
    assert parallel.index.equals(matrix.obs_names)
    np.testing.assert_array_equal(loaded.X, matrix.X)
    np.testing.assert_array_equal(parallel.LD_weights, [1, 2, 2, 4, 10, 20])


def test_reference_lookup_spans_arrow_chunks_and_preserves_global_null_qc(tmp_path):
    path = tmp_path / "multi_chunk.tsv"
    path.write_text(
        "SNP\tN\tZ\nrs1\t1000\t2\n.\t3000\t1\n"
        + "outside\t2000\t3\n" * 80000
        + "rs1\t999999\t100\nNA\t999999\t80\nrs2\t1500\t6\n"
    )
    actual, nmax, gc = read_reference_sumstats(path, pd.Index(["rs2", "absent", "rs1"]))
    assert actual.SNP.tolist() == ["rs2", "rs1"]
    assert actual.Z.tolist() == [6, 2]
    assert nmax == 3000
    assert gc == pytest.approx(6.5 / 0.4559364)


@pytest.mark.parametrize("suffix", [".txt", ".gz", ".bz2", ".concat.gz"])
def test_fast_reader_preserves_first_duplicates_global_qc_and_fp32(tmp_path, suffix):
    text = (
        b"SNP\tA1\tN\tZ\n"
        b"outside\tA\t1000000\t3\n"
        b"rs1\tC\t1000\t10\n"
        b"rs2\tT\t2000\t0.123456789\n"
        b"rs1\tG\t90000000\t100\n"
        b"rs3\tA\t.\t.\n"
        b"outside\tC\t999999999\t999\n"
        b"rs4\tA\t45678.123456789\t-1.23456789\n"
        b"rs5\tC\t12345\t2.3\n"
    )
    path = tmp_path / ("trait" + suffix)
    if suffix == ".concat.gz":
        split = text.index(b"rs1")
        payload = gzip.compress(text[:split]) + gzip.compress(text[split:])
    elif suffix == ".gz":
        payload = gzip.compress(text)
    elif suffix == ".bz2":
        payload = bz2.compress(text)
    else:
        payload = text
    path.write_bytes(payload)
    reference = pd.Index(["rs5", "rs3", "rs2", "absent", "rs1", "rs4", "rs2"])
    actual, nmax, gc = read_reference_sumstats(path, reference)
    old = loading._read_sumstats(path, float_dtype=np.float32)
    expected = old.set_index("SNP").loc[["rs5", "rs3", "rs2", "rs1", "rs4"]]
    pd.testing.assert_frame_equal(actual.set_index("SNP")[expected.columns], expected)
    assert nmax == old.N.max() == 1000000
    assert np.isnan(gc)
    assert np.isnan(np.median(old.Z**2))


@pytest.mark.parametrize("reordered", ["none", "weights", "reference"])
def test_pruning_does_not_lower_automatic_chisq_threshold(tmp_path, monkeypatch, reordered):
    path = tmp_path / "trait.gz"
    pd.DataFrame(
        {
            "SNP": ["outside", "r1", "r2", "r3", "r4"],
            "N": [1000000, 1000, 2000, 3000, 4000],
            "Z": [3, 10, 2, 1, 2],
        }
    ).to_csv(path, sep="\t", index=False)
    reference = pd.Index(["r4", "r1", "r2", "r3"])
    baseline = pd.DataFrame({"base": [1.0, 2.0, 3.0, 4.0]}, index=reference)
    weights = pd.DataFrame({"LD_weights": [1.0, 2.0, 3.0, 4.0]}, index=reference)
    config = SimpleNamespace(chisq_max=None)
    ref = SimpleNamespace(obs_names=reference)
    if reordered == "weights":
        weights = weights.iloc[::-1]
    if reordered == "reference":
        ref.obs_names = pd.Index(["extra", "r2", "r4", "r1", "r3"])
    actual, common = loading.prepare_trait_data(config, "trait", path, baseline, weights, ref)
    monkeypatch.setattr(loading, "read_reference_sumstats", lambda *a: None)
    expected, old_common = loading.prepare_trait_data(
        config, "trait", path, baseline, weights, ref
    )
    pd.testing.assert_index_equal(common, old_common)
    assert "r1" in common  # chi2=100 passes full-file cutoff=1000, not subset cutoff=80
    for key, value in expected.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(actual[key], value[actual[key].columns])
        else:
            np.testing.assert_equal(actual[key], value)


@pytest.mark.parametrize("separator", [" ", "  ", " \t "])
def test_nonstandard_whitespace_falls_back(tmp_path, separator):
    path = tmp_path / "trait.txt"
    path.write_text(separator.join(["SNP", "N", "Z"]) + "\nr1 100 1\n")
    assert read_reference_sumstats(path, pd.Index(["r1"])) is None
    assert len(loading._read_sumstats(path)) == 1


def test_growing_columns_keep_empty_ids_nulls_and_slices(tmp_path):
    ids = sumstats._StringColumn(1)
    chunks = [
        pa.array(["drop", "", None, "é", "rs1"])[1:],
        pa.array([], type=pa.string()),
        pa.array(["", None, "rs22"]),
    ]
    for chunk in chunks:
        ids.append(chunk)
    assert ids.to_arrow().to_pylist() == ["", None, "é", "rs1", "", None, "rs22"]
    keep, rows = sumstats._reference_rows(ids, 5)
    np.testing.assert_array_equal(keep, [True, True, True, True, False])
    np.testing.assert_array_equal(rows, [1, -1])


def test_header_only_and_no_reference_matches(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("SNP\tN\tZ\n")
    frame, nmax, gc = read_reference_sumstats(path, pd.Index(["r1"]))
    assert frame.empty
    assert np.isnan(nmax)
    assert np.isnan(gc)
    path.write_text("SNP\tN\tZ\nr1\t1000\t2\n")
    frame, nmax, gc = read_reference_sumstats(path, pd.Index(["r2"]))
    assert frame.empty
    assert nmax == 1000
    assert gc == np.float32(4) / 0.4559364


def test_malformed_tab_data_returns_to_existing_parser(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("SNP\tN\tZ\nr1\tnot_a_number\t2\n")
    assert read_reference_sumstats(path, pd.Index(["r1"])) is None
    with pytest.raises(ValueError, match="Improperly formatted"):
        loading._read_sumstats(path)
