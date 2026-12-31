# gsMap

|               |                                                                                                      |                |                                                                                                    |
| ------------- | ---------------------------------------------------------------------------------------------------- | -------------- | -------------------------------------------------------------------------------------------------- |
| __Version__   | [![Latest release][release-badge]][release-url] [![Python 3.12–3.15][python-badge]][python-url]      | __Status__     | [![Project Status][status-badge]][status-url] [![Maintenance][maintenance-badge]][maintenance-url] |
| __Activity__  | [![GitHub commits][commits-badge]][commits-url] [![Last Commit][last-commit-badge]][last-commit-url] | __Quality__    | [![Coverage][codecov-badge]][codecov-url] [![Ruff][ruff-badge]][ruff-url]                          |
| __CI/CD__     | [![Docs][docs-badge]][docs-url] [![Linux CI][test-badge]][test-url]                                  | __Community__  | [![GitHub stars][stars-badge]][stars-url] [![GitHub forks][forks-badge]][forks-url]                |
| __Downloads__ | [![Downloads][downloads-badge]][downloads-url]                                                       | __License__    | [![License: MIT][license-badge]][license-url] [![Nature paper DOI][doi-badge]][doi-url]            |
| __Platform__  | [![Linux][linux-badge]][linux-url]                                                                   | __Contribute__ | [![Issues][issues-badge]][issues-url] [![PRs Welcome][pr-badge]][pr-url]                           |

`gsMap` (**g**enetically informed **s**patial **map**ping of cells for complex traits)
integrates spatial transcriptomics (ST) data with genome-wide association study (GWAS)
summary statistics to map cells associated with human complex traits and diseases,
in 2D tissue sections and in 3D tissues.

> **gsMap 2.0 is in beta.** Use the [installation instructions](#%EF%B8%8F-installation)
> to install the beta from [PyPI](https://pypi.org/project/gsMap/).
> Already using gsMap 1.x? See the [upgrade guide](https://jianyang-lab.github.io/gsMap/upgrading.html).

______________________________________________________________________

## ✨ What's new in gsMap 2.0

- __3D spatial mapping__ of registered multi-section data and single thick-tissue volumes,
    with optional matching of homogeneous cells across adjacent sections.
- __Dual embeddings__ of molecular and spatial features for more accurate gene specificity scores.
- __GPU acceleration__ of embeddings, gene specificity scores and spatial LDSC, including
    multi-trait and single-node multi-GPU spatial LDSC (see the
    [scalability guide](https://jianyang-lab.github.io/gsMap/scalability.html)).
- __Interactive reports__ with trait comparison views (try the
    [E11.5 mouse embryo report](https://yanglab-obs.lab.westlake.edu.cn/public/gsMap/gsMap3D-r1/reports/e11-ordinal/r1/index.html)) and export to
    [SpatialVista](https://github.com/JianYang-Lab/spatial-vista-py) for 3D data.

______________________________________________________________________

## 🚀 Features

- __Spatially-aware High-Resolution Trait Mapping__\
    Maps trait-associated cells at single-cell resolution, offering insights into their spatial distributions.

- __Spatial Region Identification__\
    Aggregates trait–cell association p-values into trait–tissue region association p-values, prioritizing tissue regions relevant to traits of interest.

- __Putative Causal Genes Identification__\
    Prioritizes putative causal genes by associating gene expression levels with cell–trait relevance.

- __Scalability__\
    Uses [JAX](https://github.com/jax-ml/jax) JIT compilation, GPU acceleration and disk-backed arrays to scale to spatial datasets with millions of cells ([expected time and memory](https://jianyang-lab.github.io/gsMap/scalability.html)).

______________________________________________________________________

## 🧠 Overview

`gsMap` operates in four steps:

1. __Gene specificity assessment in spatial context.__ To address technical noise and capture
    spatial correlations of gene expression across consecutive ST sections, `gsMap` constructs
    batch-corrected dual embeddings of molecular and spatial features. These embeddings identify
    homogeneous cells in 2D or 3D space. Gene specificity scores (GSS) are computed by aggregating
    normalized gene expression ranks across these homogeneous cells.
2. __Linking gene specificity to genetic variants.__ GSS are assigned to SNPs based on their
    proximity to gene transcription start sites (TSS) and SNP-to-gene epigenetic linking maps.
3. __Spatial S-LDSC for cell–trait association.__ Stratified LD score regression (S-LDSC) relates
    the stratified LD scores of each cell to GWAS summary statistics, estimating the trait relevance
    of individual cells.
4. __Spatial region–trait association.__ The Cauchy combination test aggregates the p-values of
    cells within a spatial region into region-level association statistics.

![gsMap method schematic](https://raw.githubusercontent.com/JianYang-Lab/gsMap/main/docs/source/_static/gsMap3D_Method_schematic.png)

______________________________________________________________________

## 🛠️ Installation

To try gsMap on a CPU, run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.13
source .venv/bin/activate

uv pip install "gsMap[cpu]==2.0.0b4" --torch-backend=cpu

gsmap --version
```

For GPU or TPU support, Conda, or installation from source, see the
[installation guide](https://jianyang-lab.github.io/gsMap/install.html).

## ▶️ Quick start

Download the shared resources and a dataset from
[Downloads](https://jianyang-lab.github.io/gsMap/downloads.html),
then run the whole pipeline with one command:

```bash
gsmap quick-mode \
    --workdir "results" \
    --project-name "mouse-e16-mosta" \
    --dataset-type "spatial2D" \
    --h5ad-path "example_data/mouse-e16-mosta/ST/E16.5_E1S1.MOSTA.h5ad" \
    --homolog-file "resources/homologs/mouse_human_homologs.txt" \
    --species MOUSE_GENE_SYM \
    --w-ld-dir "resources/1000g-hc-grch38-v50-eur/w_ld" \
    --snp-gene-weight-adata-path "resources/1000g-hc-grch38-v50-eur/snp_gene_weights.h5ad" \
    --annotation "annotation" \
    --spatial-key "spatial" \
    --data-layer "count" \
    --plot-origin lower \
    --trait-name "IQ" \
    --sumstats-file "example_data/example-traits/IQ.sumstats.gz"

gsmap report-view results/mouse-e16-mosta/gsmap_web_report
```

See the [2D embryo tutorial](https://jianyang-lab.github.io/gsMap/2d_tutorial/mouse_embryo.html)
or the [3D tutorials](https://jianyang-lab.github.io/gsMap/3d_tutorial/index.html)
for complete examples. The
[Customization Guide](https://jianyang-lab.github.io/gsMap/advanced_usage.html)
explains how to use your own data, reference weights, embeddings and analysis settings.

______________________________________________________________________

## 🔄 Upgrading from gsMap 1.x

gsMap 2.0 requires Python 3.12 or later and changes the command-line interface, Python API,
reference resources and output layout. See
[Upgrading to gsMap 2.0](https://jianyang-lab.github.io/gsMap/upgrading.html) for the mapping from 1.x commands.

gsMap 1.x remains available for existing analyses and receives bug fixes only:
`pip install "gsMap<2"`. Its source is on the
[`1.x` branch](https://github.com/JianYang-Lab/gsMap/tree/1.x) and its documentation is at
[gsMap 1.x Documentation](https://yanglab.westlake.edu.cn/gsmap/document/software).

______________________________________________________________________

## 📚 Documentation

See the [Documentation](https://jianyang-lab.github.io/gsMap/) and
[Website](https://yanglab.westlake.edu.cn/gsmap3d-portal). Release notes are in
[CHANGELOG.md](https://github.com/JianYang-Lab/gsMap/blob/main/CHANGELOG.md).

______________________________________________________________________

## 📝 How to Cite

If you use `gsMap` in your studies, please cite:

- __gsMap__: Song, L., Chen, W., Hou, J., Guo, M. & Yang, J.
    [Spatially resolved mapping of cells associated with human complex traits.](https://doi.org/10.1038/s41586-025-08757-x)
    *Nature* (2025).
- __gsMap 2.0__: under revision; the citation will be added here.

If you view 3D results in [SpatialVista](https://github.com/JianYang-Lab/spatial-vista-py), please also cite:

- __SpatialVista__: Wei, W., Li, L., Song, L., Chen, W., Wang, K., Guo, M. & Yang, J.
    [SpatialVista as a unified ecosystem for high-performance visualization and exploration of 3D spatial transcriptomics data.](https://doi.org/10.1038/s41588-026-02696-7)
    *Nature Genetics* (2026).

## ✨ Research Highlights

gsMap was highlighted in [Nature Methods](https://www.nature.com/articles/s41592-025-02711-5)
and [Nature Reviews Genetics](https://www.nature.com/articles/s41576-025-00877-4).

<!-- Badge links -->

[codecov-badge]: https://img.shields.io/codecov/c/github/JianYang-Lab/gsMap/main?logo=codecov&logoColor=white
[codecov-url]: https://codecov.io/gh/JianYang-Lab/gsMap
[commits-badge]: https://img.shields.io/github/commit-activity/m/JianYang-Lab/gsMap
[commits-url]: https://github.com/JianYang-Lab/gsMap/commits/main
[docs-badge]: https://img.shields.io/github/actions/workflow/status/JianYang-Lab/gsMap/docs.yml?branch=main&label=docs&logo=readthedocs&logoColor=white
[docs-url]: https://jianyang-lab.github.io/gsMap/
[doi-badge]: https://img.shields.io/badge/DOI-10.1038%2Fs41586--025--08757--x-blue
[doi-url]: https://doi.org/10.1038/s41586-025-08757-x
[downloads-badge]: https://static.pepy.tech/badge/gsMap
[downloads-url]: https://pepy.tech/project/gsMap
[forks-badge]: https://img.shields.io/github/forks/JianYang-Lab/gsMap
[forks-url]: https://github.com/JianYang-Lab/gsMap/network/members
[issues-badge]: https://img.shields.io/github/issues/JianYang-Lab/gsMap
[issues-url]: https://github.com/JianYang-Lab/gsMap/issues
[last-commit-badge]: https://img.shields.io/github/last-commit/JianYang-Lab/gsMap
[last-commit-url]: https://github.com/JianYang-Lab/gsMap/commits/main
[license-badge]: https://img.shields.io/github/license/JianYang-Lab/gsMap?color=64748b
[license-url]: https://github.com/JianYang-Lab/gsMap/blob/main/LICENSE
[linux-badge]: https://img.shields.io/badge/Linux-%E2%9C%93-success
[linux-url]: https://github.com/JianYang-Lab/gsMap/actions/workflows/test_linux.yml
[maintenance-badge]: https://img.shields.io/badge/Maintained%3F-yes-green.svg
[maintenance-url]: https://github.com/JianYang-Lab/gsMap/graphs/commit-activity
[pr-badge]: https://img.shields.io/badge/PRs-welcome-brightgreen.svg
[pr-url]: https://github.com/JianYang-Lab/gsMap/pulls
[python-badge]: https://img.shields.io/badge/Python-3.12%E2%80%933.15-3776AB?logo=python&logoColor=white
[python-url]: https://jianyang-lab.github.io/gsMap/install.html
[release-badge]: https://img.shields.io/github/v/release/JianYang-Lab/gsMap?include_prereleases&label=release&logo=github&color=2563eb
[release-url]: https://github.com/JianYang-Lab/gsMap/releases
[ruff-badge]: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
[ruff-url]: https://github.com/astral-sh/ruff
[stars-badge]: https://img.shields.io/github/stars/JianYang-Lab/gsMap
[stars-url]: https://github.com/JianYang-Lab/gsMap/stargazers
[status-badge]: https://www.repostatus.org/badges/latest/active.svg
[status-url]: https://www.repostatus.org/#active
[test-badge]: https://img.shields.io/github/actions/workflow/status/JianYang-Lab/gsMap/test_linux.yml?branch=main&label=tests&logo=githubactions&logoColor=white
[test-url]: https://github.com/JianYang-Lab/gsMap/actions/workflows/test_linux.yml
