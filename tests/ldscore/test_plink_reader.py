"""Contract for LD-matrix construction from PLINK and BED files."""

import numpy as np
import pandas as pd
import pytest

from gsMap.ldscore.io import PlinkBEDReader
from gsMap.ldscore.mapping import create_snp_feature_map


def test_bed_counts_second_allele_and_preserves_metadata(tmp_path):
    prefix = tmp_path / "panel"
    prefix.with_suffix(".fam").write_text("".join(f"0 00{i} 0 0 1 -9\n" for i in range(4)))
    prefix.with_suffix(".bim").write_text(
        "1 rs0 0 10 A AA\n1 rs1 1.00000001 20 C T\n1 rs2 2 30 G A\n1 rs3 3 40 T G\n"
    )
    # SNP-major 00/10/11/01 encodes 0, 1, 2, missing copies of BIM allele two.
    prefix.with_suffix(".bed").write_bytes(bytes([0x6C, 0x1B, 1, 0, 0x78, 0, 0x02]))
    panel = PlinkBEDReader(str(prefix), mac_min=1, maf_min=0.5, keep_snps=["rs2", "rs1", "rs3"])
    assert panel.bim.SNP.tolist() == ["rs1"]
    assert panel.bim.CM.tolist() == [1.00000001]
    assert panel.bim.A1.tolist() == ["T"]
    assert panel.bim.A2.tolist() == ["C"]
    assert panel.fam.iid.tolist() == ["000", "001", "002", "003"]
    assert panel.mac.tolist() == [3]
    assert panel.called_samples.tolist() == [3]
    np.testing.assert_allclose(
        panel.genotypes[:, 0], [-np.sqrt(1.5), 0, np.sqrt(1.5), 0], rtol=1e-6
    )
    with pytest.raises(ValueError, match="MAC/MAF"):
        PlinkBEDReader(str(prefix), mac_min=3)


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [("score", [0, 3]), ("tss", [1, 0]), ("center", [1, 0]), ("allow_repeat", [2, 3])],
)
def test_interval_strategy_preserves_chromosomes_boundaries_and_weights(strategy, expected):
    snps = pd.DataFrame({"CHR": ["1", "chr1", "2"], "BP": [10, 30, 10], "SNP": ["x", "y", "z"]})
    features = pd.DataFrame(
        {
            "Chromosome": ["chr1", "1"],
            "Start": [10, 0],
            "End": [12, 30],
            "Feature": ["A", "B"],
            "Score": [2, 3],
            "Strand": ["+", "-"],
        }
    )
    matrix, names, _ = create_snp_feature_map(snps, "bed", features, strategy=strategy)
    assert names[:2] == ["A", "B"]
    np.testing.assert_array_equal(matrix.toarray(), [[*expected, 0], [0, 0, 1], [0, 0, 1]])
