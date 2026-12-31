import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from gsMap.report import report_data
from gsMap.report.trait_metadata import trait_payload_current, trait_payload_js


@pytest.mark.parametrize("state", ["legacy", "missing", "empty", "outdated"])
def test_pcc_payload_upgrade_reuses_existing_csv_without_recomputing(tmp_path, monkeypatch, state):
    manager = report_data.ReportDataManager.__new__(report_data.ReportDataManager)
    manager.report_data_dir = tmp_path / "data"
    manager.js_data_dir = tmp_path / "web" / "js_data"
    manager.report_data_dir.mkdir()
    (manager.js_data_dir / "gss_stats").mkdir(parents=True)
    manager.force_re_run = False
    manager.traits = ["A B"]
    csv = manager.report_data_dir / "A B.csv"
    pd.DataFrame({"gene": ["NA"], "trait": ["A B"], "PCC": [0.42]}).to_csv(csv, index=False)
    (manager.report_data_dir / "gene_list.csv").write_text("gene\nNA\n")
    manager.report_config = SimpleNamespace(get_gene_diagnostic_info_save_path=lambda _: csv)
    js = manager.js_data_dir / "gss_stats" / "gene_trait_correlation_A B.js"
    if state == "legacy":
        js.write_text("window.GSMAP_GENE_TRAIT_CORRELATION_A_B=[];")
    elif state == "empty":
        js.touch()
    elif state == "outdated":
        js.write_text(trait_payload_js("GSMAP_GENE_TRAIT_CORRELATION", "A B", "[]"))
        os.utime(js, (1, 1))

    def unexpected(*args):
        raise AssertionError("Payload upgrade must not recompute PCC or read markers")

    monkeypatch.setattr(report_data, "_load_gss_pcc_sample", unexpected)
    before = csv.read_bytes()
    manager.prepare_gss_stats()
    assert csv.read_bytes() == before
    assert trait_payload_current(js, "GSMAP_GENE_TRAIT_CORRELATION")
    assert '"gene":"NA"' in js.read_text()


@pytest.mark.parametrize("state", ["missing", "empty", "outdated"])
def test_restore_manhattan_js_without_loading_weights(tmp_path, monkeypatch, state):
    manager = report_data.ReportDataManager(
        SimpleNamespace(
            report_data_dir=tmp_path / "data",
            web_report_dir=tmp_path / "web",
            sample_h5ad_dict={},
            top_corr_genes=10,
        )
    )
    manager.traits = ["IQ"]
    (manager.web_report_dir / "report_meta.json").write_text('{"top_corr_genes":10}')
    csv = manager.report_data_dir / "manhattan_data" / "IQ_manhattan.csv"
    csv.parent.mkdir()
    csv.write_text("CHR,BP_cum,logp,GENE,SNP\n1,20,4,NA,001\n")
    js = manager.js_data_dir / "manhattan_IQ.js"
    if state == "empty":
        js.touch()
    elif state == "outdated":
        js.write_text(trait_payload_js("GSMAP_MANHATTAN", "IQ", '{"chrom_ticks":{}}'))
        os.utime(js, (1, 1))
    before = csv.stat().st_mtime_ns
    manager.prepare_manhattan_data()
    assert csv.stat().st_mtime_ns == before
    assert manager.chrom_tick_positions == {"IQ": {1: 20.0}}
    payload = json.loads(js.read_text().splitlines()[1].split("=", 1)[1].rstrip(";"))
    assert payload["snp"] == ["001"]

    def unexpected(*args):
        raise AssertionError("A fresh payload should not be rewritten")

    monkeypatch.setattr(report_data, "_export_single_manhattan_js", unexpected)
    manager.prepare_manhattan_data()
