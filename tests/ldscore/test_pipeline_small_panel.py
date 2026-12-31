"""End-to-end LD-score runs with a tiny, SNP-major PLINK panel."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from gsMap.config.ldscore_config import LDScoreConfig
from gsMap.ldscore.pipeline import LDScorePipeline


@pytest.fixture
def panel(tmp_path):
    # Identical genotypes give exactly one unit of LD per retained SNP.
    # The first row is monomorphic and deliberately shares an ID with the second.
    (tmp_path / "panel.6.fam").write_text("".join(f"0 i{i} 0 0 1 -9\n" for i in range(4)))
    (tmp_path / "panel.6.bim").write_text(
        "6 001 0 5 T C\n6 001 0.1 10 A C\n6 002 0.2 20 G A\n6 003 1.5 30 G T\n"
    )
    # 0x38 encodes four called genotypes: 0, 1, 2, 0.
    (tmp_path / "panel.6.bed").write_bytes(bytes([0x6C, 0x1B, 1, 0, 0x38, 0x38, 0x38]))
    (tmp_path / "hm.6.snp").write_text("003\n002\n001\n")
    return dict(
        bfile_root=str(tmp_path / "panel.{chr}"),
        hm3_snp_dir=tmp_path,
        output_dir=tmp_path / "out",
        chromosomes="6",
        mac_min=1,
        mhc_start_bp=20,
        mhc_end_bp=25,
    )


@pytest.mark.parametrize("mode", ["bed", "dict", "annotation", "thin"])
def test_mhc_contributes_only_to_broad_ld(tmp_path, panel, mode):
    if mode in ("bed", "dict"):
        mapping = tmp_path / "map.txt"
        mapping.write_text(
            "chr6\t19\t21\tNA\t1\t+\n" if mode == "bed" else "SNP\tFeature\n002\tNA\n"
        )
        panel.update(mapping_type=mode, mapping_file=mapping)
    else:
        (tmp_path / "chr6.annot").write_text(
            "SNP NA\n003 0\n002 1\n001 0\n" if mode == "annotation" else "NA\n99\n0\n1\n0\n"
        )
        panel.update(annot_file=str(tmp_path / "chr{chr}.annot"))
    config = LDScoreConfig(**panel, calculate_w_ld=True)
    LDScorePipeline(config).run()
    weights = ad.read_h5ad(config.output_dir / "ld_score_weights.h5ad")
    assert weights.obs_names.tolist() == ["001", "003"]
    assert weights.obs["BP"].tolist() == [10, 30]
    assert weights.var_names[0] == "NA"
    np.testing.assert_allclose(weights.to_df()["NA"], [1, 0], atol=1e-6)
    if mode in ("bed", "dict"):
        np.testing.assert_allclose(weights.to_df()["Unmapped"], [1, 1], atol=1e-6)
    w_ld = pd.read_csv(
        config.output_dir / "w_ld/weights.6.l2.ldscore.gz", sep="\t", dtype={"SNP": str}
    )
    assert w_ld["SNP"].tolist() == weights.obs_names.tolist()
    np.testing.assert_allclose(w_ld["L2"], [1, 1], atol=1e-6)


def test_unfused_annotation_preserves_literal_na_snp(tmp_path, panel):
    bim = tmp_path / "panel.6.bim"
    bim.write_text(bim.read_text().replace("003", "NA"))
    (tmp_path / "hm.6.snp").write_text("NA\n")
    (tmp_path / "chr6.annot").write_text("SNP Score\nNA 2\n")
    config = LDScoreConfig(
        **panel, annot_file=str(tmp_path / "chr{chr}.annot"), calculate_w_ld=False
    )
    LDScorePipeline(config).run()
    weights = ad.read_h5ad(config.output_dir / "ld_score_weights.h5ad")
    assert weights.obs_names.tolist() == ["NA"]
    np.testing.assert_allclose(weights.X, [[2]], atol=1e-6)
    assert not (config.output_dir / "w_ld").exists()


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("Score\n1\n2\n", "cannot be aligned"),
        ("SNP BP\n001 10\n", "No feature"),
        ("SNP Score\n001 inf\n", "Non-finite"),
    ],
)
def test_invalid_annotations_fail_before_writing(tmp_path, panel, content, reason):
    (tmp_path / "chr6.annot").write_text(content)
    config = LDScoreConfig(**panel, annot_file=str(tmp_path / "chr{chr}.annot"))
    with pytest.raises(ValueError, match=reason):
        LDScorePipeline(config).run()
    assert not (config.output_dir / "ld_score_weights.h5ad").exists()


@pytest.mark.parametrize(
    ("hm3", "reason"), [("", "Empty HM3"), ("rs_missing\n", "No HM3 regression SNPs")]
)
def test_bad_hm3_does_not_report_success_or_replace_old_results(tmp_path, panel, hm3, reason):
    (tmp_path / "hm.6.snp").write_text(hm3)
    (tmp_path / "chr6.annot").write_text("SNP Score\n001 1\n")
    config = LDScoreConfig(**panel, annot_file=str(tmp_path / "chr{chr}.annot"))
    config.output_dir.mkdir(exist_ok=True)
    previous = config.output_dir / "ld_score_weights.h5ad"
    previous.write_bytes(b"previous")
    with pytest.raises(ValueError, match=reason):
        LDScorePipeline(config).run()
    assert previous.read_bytes() == b"previous"
    log = (config.output_dir / "logs/latest/ldscore_weight_matrix.log").read_text()
    assert "Reference filters:" in log
    assert "Stage ldscore_weight_matrix failed" in log
