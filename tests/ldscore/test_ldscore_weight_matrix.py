import anndata as ad
import numpy as np
import pandas as pd
import pytest

from gsMap.cli import app


@pytest.mark.real_data
def test_ldscore_weight_matrix_gencode(
    cli_runner,
    work_dir,
    ld_ref_panel_prefix,
    hapmap3_snps_dir,
    gencode_bed,
):
    """Test the ldscore-weight-matrix command with gencode BED mapping."""
    output_dir = work_dir / "ldscore_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = cli_runner.invoke(
        app,
        [
            "ldscore-weight-matrix",
            "--bfile-root",
            f"{ld_ref_panel_prefix}.{{chr}}",
            "--hm3-snp-dir",
            str(hapmap3_snps_dir),
            "--mapping-file",
            str(gencode_bed),
            "--mapping-type",
            "bed",
            "--output-dir",
            str(output_dir),
            "--output-filename",
            "test_weights",
            "--feature-window-size",
            "50000",
            "--strategy",
            "tss",
            "--chromosomes",
            "22",
        ],
    )
    assert result.exit_code == 0, f"ldscore-weight-matrix failed:\n{result.output}"

    # The supplied chr22 panel is a QC-passing subset of the full HM3 list.
    bim = pd.read_csv(f"{ld_ref_panel_prefix}.22.bim", sep=r"\s+", header=None, dtype={1: str})
    weights = ad.read_h5ad(output_dir / "test_weights.h5ad")
    assert weights.obs_names.tolist() == bim[1].tolist()
    np.testing.assert_array_equal(weights.obs["BP"], bim[3])
    assert weights.obs["CHR"].astype(str).eq("22").all()
    assert weights.obs_names.is_unique
    assert weights.var_names.is_unique
    assert weights.var_names[-1] == "Unmapped"
    assert weights.X.nnz > 0
    assert np.isfinite(weights.X.data).all()

    mapping = pd.read_csv(output_dir / "test_weights.csv", keep_default_na=False)
    assert not mapping.empty
    assert mapping["Feature"].isin(weights.var_names).all()
    assert mapping["SNP"].isin(weights.obs_names).all()
