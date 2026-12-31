# Performance and scalability

Use this guide to choose resources, reduce memory use and reuse completed work.
For the biological workflow and the meaning of GSS, see {doc}`key_concepts`.
For graph, matching or input changes, see {doc}`advanced_usage`.

## Example used in this guide

All examples use **mouse embryo E16.5 E1S1 in Spatial2D mode**. Download its files
using the {doc}`2d_tutorial/mouse_embryo`, then run from `gsmap_tutorials/`.
There is no cross-section matching in this example. Keep the tutorial's graph
and homogeneous-neighbor defaults unchanged when comparing performance.

```text
gsmap_tutorials/
├── resources/
│   ├── 1000g-hc-grch38-v50-eur/
│   │   ├── snp_gene_weights.h5ad
│   │   └── w_ld/
│   └── homologs/mouse_human_homologs.txt
├── example_data/
│   ├── mouse-e16-mosta/ST/E16.5_E1S1.MOSTA.h5ad
│   └── example-traits/
│       ├── IQ.sumstats.gz
│       ├── Height.sumstats.gz
│       ├── MCHC.sumstats.gz
│       └── gwas.yaml                 # Trait list shown below
└── results/mouse-e16-mosta/           # Created by the analysis
```

Complete commands below have **CLI/Python tabs**. Choose one interface.
Short CLI flag excerpts are marked as text: add or replace them in a complete
command. Python tuning snippets modify its `config` **before**
`run_quick_mode(config)`. They are not separate analyses.

## Performance recommendations

- **Start with the defaults.** Measure the whole step, including loading and saving.
- **Use a GPU when helpful.** Try one GPU for the compute-heavy stages; extra
    workers or devices do not guarantee a faster run.
- **Use an SSD if I/O is slow.** It is optional; project storage is supported.
- **Run multiple traits together.** Reuse GSS and share LD-score construction
    within one run, rather than repeating it in a separate job for each trait.
- **Leave room for memory and output.** More workers and larger batches can
    increase memory use. Download size is not working disk space.

## Choose CPU or GPU

Embedding uses PyTorch and a visible CUDA GPU when available.
`--use-gpu` / `--no-gpu` selects the device for marker scoring and spatial LDSC.
Spatial LDSC automatically chooses an optimized CPU or GPU regression backend;
you do not need to select a kernel implementation.

### GPU run

Use the defaults or set GPU use explicitly:

````{tab} CLI
```text
--use-gpu
```
````

````{tab} Python
```python
config.use_gpu = True
```
````

### CPU-only run

Before starting the CLI or Python process, hide CUDA devices:

```bash
export CUDA_VISIBLE_DEVICES=""
```

For CPU execution, use `--no-gpu`. By default, shared CPU regression uses the
cores available to the process. To reserve cores for other work, set a lower
limit. This example caps regression at **16 compute threads**:

````{tab} CLI
```text
--no-gpu
--ldsc-compute-workers 16
```
````

````{tab} Python
```python
config.use_gpu = False
config.ldsc_compute_workers = 16
```
````

```{note}
`--no-gpu` alone does not disable PyTorch embedding on a visible GPU.
Set the environment before imports for a fully CPU-only run. For a GPU job,
use a fresh shell without the CPU-only override and respect scheduler-assigned devices.
```

The default CPU model uses Numba. The worker count is capped by CPU affinity,
Slurm limits (`SLURM_CPUS_PER_TASK`, `SLURM_CPUS_ON_NODE`) and Numba's thread
limit. Check **Shared CPU moment
workers** in the log. This is a compute limit, not a global limit on reader,
writer or library threads. If a scheduler does not expose your allocation,
set the limit explicitly.

### Multiple GPUs on one node

For a node with four allocated, visible GPUs, add:

````{tab} CLI
```text
--use-gpu
--ldsc-num-gpus 4
```
````

````{tab} Python
```python
config.use_gpu = True
config.ldsc_num_gpus = 4
```
````

gsMap divides cells into nonoverlapping ranges. **Each GPU processes all traits**
for its assigned cells, sharing LD scores across those traits. Once workers
succeed, results are merged in cell order into the usual per-trait files.
No manual splitting or merging is needed.

This setting applies to spatial LDSC, not embedding or marker scoring. It uses
GPUs on **one node**, requires shared-LD mode (enabled by default), and does not
request GPUs from a scheduler. Leave enough CPU cores for all GPU workers;
the measured GPU runs below used eight physical CPU cores per GPU.

## I/O and fast storage

Ranks and marker scores are stored on disk and read as needed. Use
`--memmap-tmp-dir` to place eligible temporary arrays on a fast **SSD or NVMe**
disk. Without it, gsMap uses project storage.

1. Choose an existing, writable directory on the fast disk.
2. Check that it has room for uncompressed arrays and temporary copies.
3. Keep the project on persistent storage and let synchronization finish.

For example, if `/fast-ssd/gsmap` is a directory on your SSD:

````{tab} CLI
```text
--memmap-tmp-dir /fast-ssd/gsmap
```
````

````{tab} Python
```python
from pathlib import Path

config.memmap_tmp_dir = Path("/fast-ssd/gsmap")
```
````

**Without an SSD**, leave this option unset. gsMap works directly in the
project directory. On Lustre it can combine small, consecutive marker batches
into larger writes without increasing the queue's memory budget. Spatial LDSC
reads blocks of consecutive marker rows. Report correlations read only the
selected rows.

**With an SSD**, Quick Mode writes new ranks and marker scores locally when
space allows and saves each completed matrix back to the project. Marker
scoring can read the finished local ranks while they are copied back. The
marker checkpoint is published only after the rank copy succeeds. On disks
that support hard links, spatial LDSC and the report can reuse the local
marker file without copying it back from the network. The last reader
releases the temporary copy. If space is insufficient, gsMap falls back to
project storage and logs the decision.

Running full spatial LDSC separately can copy the matrix to the SSD again.
A cell range, sample filter or report-only run can reuse a live cache but
does not start a full copy just to read a subset. Include transfer time
when comparing runs.

For shared LD, NumPy/memmap input uses up to four reader threads with up to eight chunks
in flight; shared HDF5/file readers use one reader. These are **marker-input
chunks**, not a cache of LD scores for the whole dataset. Prefetching overlaps
input preparation with computation without loading the entire matrix into RAM.

```{tip}
This setting selects disk storage, not RAM or GPU memory. A directory named
`scratch` on the same slow filesystem is not faster.
```

A float16 matrix needs `2 × cells × genes` bytes: one million cells × 20,000
genes is about **40 GB per matrix**. Ranks, marker scores and temporary copies
can coexist. This is a disk-size estimate, not a peak-RAM estimate.

## Tune memory and throughput

1. **Identify the limiting step** in its log.
2. **Change one setting** on the same input.
3. **Compare total time and memory**, not just a batch's cells/s.

| Setting                        | Default                         | When to adjust                                                                                                                   |
| ------------------------------ | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `--mkscore-batch-size`         | `0` (automatic)                 | Set a smaller explicit batch if marker-score computation runs out of memory.                                                     |
| `--spots-per-chunk-quick-mode` | Automatic: **CPU 400, GPU 100 or 128** | Cells per compute chunk, per device. An explicit positive value overrides automatic selection.                                   |
| `--ldsc-read-workers`          | `10`                            | Shared-LD input prefetch uses at most four readers for NumPy/memmap input and one for shared file handles.                       |
| `--ldsc-gwas-workers`          | `16`                            | Concurrent GWAS preparation, capped at 16 files in flight and available CPU cores. Use fewer workers to reduce temporary memory. |
| `--ldsc-gwas-cache-dir`        | Disabled                        | Reuse aligned GWAS rows across projects that use the same summary statistics and SNP order. Use a private directory.           |
| `--ldsc-compute-workers`       | Automatic (non-shared: 10)      | Cap shared CPU regression threads or request workers for non-shared mode.                                                       |
| `--ldsc-trait-batch-size`      | `4`                             | Traits processed together within a shared-LD chunk; range 1–16. Not a limit on the total number of traits.                       |
| `--ldsc-num-gpus`              | `1`                             | GPUs used for spatial LDSC on one node.                                                                                          |
| `--ldsc-share-ld`              | Enabled                         | Read each marker-score chunk once and share LD calculations across traits.                                                      |
| `--ldsc-regression-backend`    | `auto`                          | Optimize the common model automatically; retain general JAX support for other designs.                                           |

### Estimate host memory

Use these measurements as a starting point for a scheduler request and leave
a margin. They exclude about 0.4 GiB for Python and its libraries. Rank and
marker files are read through the operating system's file cache, which it can
release when other data need the space.

| Step                 | Memory grows with                                                                          | Measured peak on 8 CPU cores                                     |
| -------------------- | ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------- |
| `find-latent`        | Expression of the largest section                                                          | 2.8 GiB for 121,767 cells × 28,204 genes                         |
| `latent-to-gene`     | Expression of the largest section; largest annotation group × selected neighbors × 8 bytes | 1.2 GiB for 40,000 cells × 12,000 genes                          |
| `spatial-ldsc`       | About 50 MB per trait, plus up to 0.3 GiB per concurrent GWAS reader                       | 3.0 GiB for 16 traits and 7.3 GiB for 127 traits, with 8 readers |
| `cauchy-combination` | Traits × cells × 8 bytes                                                                   | 0.9 GiB for 40 traits × one million cells                        |
| Report               | Traits × cells × 8 bytes                                                                   | 1.5 GiB for 40 traits × one million cells                        |

Data held for every cell come on top and dominate for an atlas. These totals,
including Python, are from a quick-mode analysis of the 84-section E11.5 embryo in
{doc}`3d_tutorial/mouse_e11` on 7 CPU cores, with 6.6 million cells, 15,201 genes,
357 selected neighbors per cell, three traits and `--n-cell-training 20000`:

| Step                 | Peak memory |
| -------------------- | ----------- |
| `find-latent`        | 2.4 GiB     |
| `latent-to-gene`     | 16.3 GiB    |
| `spatial-ldsc`       | 12.3 GiB    |
| `cauchy-combination` | 11.5 GiB    |
| Report               | 12.6 GiB    |

`latent-to-gene` keeps the selected neighbors of one annotation group in memory
at a time. The others wait in a temporary file in the project directory, which
needs free space for all cells × selected neighbors × 8 bytes: 18 GiB here.
Without an annotation, all cells form one group and stay in memory together.

### How the automatic batch size is displayed

The CLI help shows `auto: CPU=400, GPU=100 or 128`. Omit
`--spots-per-chunk-quick-mode` to use it. In Python, omit
`spots_per_chunk_quick_mode` or set it to `None`; in a quick-mode YAML
configuration, omit the field or use `null`.

The actual execution device determines the batch, including a fallback from
GPU to CPU. The spatial-LDSC log records the resolved value, for example:

```text
Spatial LDSC batch size: 400 spots/chunk (auto: CPU)
```

An explicit value such as `--spots-per-chunk-quick-mode 100` stays 100 on
either device. GPU batches normally contain 100 spots. gsMap automatically
uses 128 spots when all of these conditions hold:

- One V100 (32 GB) or RTX 4060 Ti (16 GB), with at least 8 GiB free.
- Shared LD with one to four traits, using the SNP × gene weight matrix
  with at most 1.5 million SNPs and two baseline annotations.
- The regression backend is not explicitly set to JAX.

Direct LD scores, other GPU models and multi-GPU runs keep the 100-spot
GPU default.

The optimized GPU regression uses mixed precision: the large reductions use
32-bit floats, and the small jackknife systems are solved in 64-bit precision.
Results close to a significance cutoff can differ slightly between backends.
For reproducible comparisons, keep the backend and batch size fixed.

### Explicit smaller batches

For example, test these lower-memory settings. A marker batch of 50 helps only
if it is smaller than the effective batch reported in your log.

````{tab} CLI
```text
--mkscore-batch-size 50
--spots-per-chunk-quick-mode 25
```
````

````{tab} Python
```python
config.mkscore_batch_size = 50
config.spots_per_chunk_quick_mode = 25
```
````

```{note}
Batching does not remove a cell's selected neighbors. gsMap loads its complete
selected neighborhood before scoring, even when the rank rows are far apart.
When a cell type spans several cache windows, both CPU and GPU runs keep
rank rows shared with the next window. CPU runs refill the same buffer;
GPU runs can read ahead while the current window is being scored.
These settings change how work is scheduled, not which cells enter the analysis.
```

More workers are not always faster. CPU computation, readers and writers share
memory bandwidth and I/O. Larger batches amortize overhead, but neither doubling
threads nor doubling a batch guarantees twice the throughput. Increasing
`--ldsc-compute-workers` does not create extra GPU workers; use
`--ldsc-num-gpus` for that. See {doc}`cli_reference` for all controls.

## Multiple traits with shared LD scores

Download the example GWAS bundle from {doc}`downloads`, if needed, and
save this small trait list as `example_data/example-traits/gwas.yaml`:

```yaml
IQ: IQ.sumstats.gz
Height: Height.sumstats.gz
MCHC: MCHC.sumstats.gz
```

Paths are relative to the YAML file. Pass `--sumstats-config-file` (Python:
`sumstats_config_file`) instead of `--trait-name` and `--sumstats-file`.
The complete association command is below.

gsMap reads each GSS chunk once and processes **all requested traits**.
For example, 100 traits at the default batch size of four normally require
25 regression batches. Output writing overlaps computation.

On CPU, the common model streams small LD-score tiles for large panels
with ordered SNPs. Several adjacent regression batches can reuse the same
tile, even when the trait count exceeds `--ldsc-trait-batch-size`. Groups
with very different SNP coverage may split further. Small panels or unordered
mappings use a shared LD-score matrix instead.

Only reusable computation is shared. Each trait keeps its own retained SNPs,
sample sizes, regression weights and jackknife blocks; the GWAS are not pooled
and are not restricted to a single common SNP intersection. Group traits that
use the **same reference panel and SNP × gene matrix** in one run. Use separate
runs for different reference ancestries or annotation builds.

The common model (spatial GSS LD score, base, all-gene and intercept) benefits
from gene-space initialization and fused regression statistics. Extra baseline
annotations use the general backend automatically. Trait grouping bounds
temporary regression workspaces, but host memory still grows with prepared
GWAS inputs. Start with the defaults. If you change the batch size, compare
sustained cell-traits/s and peak memory on the same inputs.

### Reuse GWAS inputs across projects

If you analyze several spatial datasets with the same GWAS, add
`--ldsc-gwas-cache-dir private/gwas-cache` to each shared-LD command
(Python: `ldsc_gwas_cache_dir="private/gwas-cache"`). Use the same
directory across runs. Leave this option unset for a one-off analysis.

- The first run saves matched rows for supported tab-separated GWAS on
  an aligned reference. Subsequent runs check the source file's path and
  metadata and the ordered reference SNP IDs. Keep the original files available.
- gsMap reapplies SNP filters, sample-size scaling, current LD weights and
  jackknife blocks on every run. Other input layouts use the regular reader.
- Unlike `--memmap-tmp-dir` for temporary working files, this cache persists
  and includes sample sizes and Z scores. Keep it private. You can remove its
  `gsmap_gwas_v1/` subdirectory when no jobs are using it.

## Spatial LDSC throughput at a glance

**Cell-traits/s** is the number of cell–trait associations completed per second
(cells × traits / time). Higher is faster. Compare runs with the same inputs,
hardware, storage and timing boundaries.

### CPU: 100 traits in one run

For **66,946 spots × 100 GWAS**, doubling the allocation from 16 to 32 CPU
cores nearly halved the spatial LDSC time (234 → 121 seconds). At 64 and
128 cores, it took 74 and 46 seconds. For many independent samples, try
32 cores per job first. For one large sample, more cores can reduce latency
at the cost of more total CPU hours.

These December 2026 measurements include reference loading, GWAS preparation,
regression and writing results. Each allocation ran once on AMD EPYC 9755
with network storage, no SSD staging or persistent GWAS cache, 400 spots per
chunk and four traits per solve. See the
{download}`100-trait measurements <_static/benchmarks/cpu_100_traits.csv>`.

### Earlier benchmarks: one and four traits

The plots below use a different workload and timing window. They were measured
in **September 2026**, before the 2.0.0b3 optimizations. Dashed lines show
**one trait (IQ)**; solid lines show **four traits together**. Both tests use the same
**1,000,037 HESTA CS20 cells**.

#### CPU

AMD EPYC, 1–32 physical cores, **default batch 400**.

![CPU spatial LDSC throughput: one versus four traits, 1–32 cores, default batch 400](_static/benchmarks/cpu_trait_scaling.png)

#### GPU

A100, V100 and RTX 2080 Ti, 1–4 GPUs, **benchmark batch 100 per GPU**.

![GPU spatial LDSC throughput: one versus four traits on 1–4 A100, V100 or RTX 2080 Ti GPUs](_static/benchmarks/gpu_trait_scaling.png)

Measured with node-local SSD, including loading and output writing but excluding
initial staging and JIT warmup. These are throughput measurements, not full
CLI startup times; actual speed depends on your data and hardware. For a
version comparison, use the same data, trait list, hardware and storage.
Compare the full stage times in `run_manifest.json` separately from the
`cell-traits/s` reported in the spatial LDSC log.

{download}`Measurements and test details <_static/benchmarks/README.md>` ·
{download}`Download CSV <_static/benchmarks/trait_scaling_measurements.csv>`

## Cluster users

Run preprocessing once, then run the trait list together. The same workflow
works on a workstation; a cluster simply supplies the allocated CPUs or GPUs.

1. **Preprocess once.** Calculate embeddings and GSS.
2. **Allocate resources.** Run on a compute node, not a login node. Set worker
    counts for the CPUs assigned to the job, not the whole node.
3. **Run shared multi-trait LDSC.** Use multiple CPU cores or GPUs within one job.
    Do not launch overlapping jobs that write the same trait result files.
4. **Check completion, then report.** Wait for all traits and any GPU workers to
    finish. Generate the combined report once.

### Example: calculate embeddings and GSS

Skip this example if the E16.5 tutorial has already completed these stages.
It uses `count`, `annotation`, `spatial` and the mouse–human homolog file,
just like the tutorial. It stops before spatial LDSC.

````{tab} CLI
```bash
mkdir -p results
gsmap quick-mode \
    --workdir results \
    --project-name mouse-e16-mosta \
    --dataset-type spatial2D \
    --h5ad-path example_data/mouse-e16-mosta/ST/E16.5_E1S1.MOSTA.h5ad \
    --homolog-file resources/homologs/mouse_human_homologs.txt \
    --species MOUSE_GENE_SYM \
    --annotation annotation \
    --spatial-key spatial \
    --data-layer count \
    --trait-name IQ \
    --sumstats-file example_data/example-traits/IQ.sumstats.gz \
    --plot-origin lower \
    --stop-step latent2gene
```
````

````{tab} Python
```python
from gsMap.config import QuickModeConfig
from gsMap.pipeline import run_quick_mode

config = QuickModeConfig(
    workdir="results",
    project_name="mouse-e16-mosta",
    dataset_type="spatial2D",
    h5ad_path=["example_data/mouse-e16-mosta/ST/E16.5_E1S1.MOSTA.h5ad"],
    homolog_file="resources/homologs/mouse_human_homologs.txt",
    species="MOUSE_GENE_SYM",
    annotation="annotation",
    spatial_key="spatial",
    data_layer="count",
    trait_name="IQ",
    sumstats_file="example_data/example-traits/IQ.sumstats.gz",
    plot_origin="lower",
    stop_step="latent2gene",
)
run_quick_mode(config)
```
````

### Example: multiple traits in one run

After preprocessing finishes, submit the following command in a compute job.
`--start-step spatial_ldsc --stop-step spatial_ldsc` runs only association
testing; it reuses the saved GSS. Shared LD and automatic regression selection
are enabled by default. This command uses one GPU; apply the CPU or multi-GPU
settings above to change the execution resources.

````{tab} CLI
```bash
gsmap quick-mode \
    --workdir results \
    --project-name mouse-e16-mosta \
    --dataset-type spatial2D \
    --annotation annotation \
    --start-step spatial_ldsc \
    --stop-step spatial_ldsc \
    --w-ld-dir resources/1000g-hc-grch38-v50-eur/w_ld \
    --snp-gene-weight-adata-path resources/1000g-hc-grch38-v50-eur/snp_gene_weights.h5ad \
    --sumstats-config-file example_data/example-traits/gwas.yaml
```
````

````{tab} Python
```python
from gsMap.config import QuickModeConfig
from gsMap.pipeline import run_quick_mode

config = QuickModeConfig(
    workdir="results",
    project_name="mouse-e16-mosta",
    dataset_type="spatial2D",
    annotation="annotation",
    start_step="spatial_ldsc",
    stop_step="spatial_ldsc",
    w_ld_dir="resources/1000g-hc-grch38-v50-eur/w_ld",
    snp_gene_weight_adata_path="resources/1000g-hc-grch38-v50-eur/snp_gene_weights.h5ad",
    sumstats_config_file="example_data/example-traits/gwas.yaml",
)
run_quick_mode(config)
```
````

Add more traits to `gwas.yaml` to reuse the same GSS. Previously completed trait
files are skipped. If you change GWAS contents, the LD reference or analysis
settings, use a new output project as described in {doc}`advanced_usage`;
the existence of an old result is not evidence that it matches new inputs.

```{important}
Keep the complete `latent_to_gene/` directory, including metadata, the
observation-index mapping and `concatenated_latent_adata.h5ad`. Use persistent
project storage; node-local SSD may disappear after a job ends.
See {doc}`output_files` for the files needed to reuse scores.
```

For an exceptionally large single trait, `--cell-indices-range` can split LDSC
into nonoverlapping ranges. This is an advanced option: merge partial results
and verify complete coverage with no duplicate cells before enrichment/reporting.
For GPUs on the same node, prefer `--ldsc-num-gpus`, which handles splitting
and merging automatically. Independent jobs on different nodes remain an
option, but separate trait jobs repeat LD-score construction and can saturate
shared storage.

## Keep large reports responsive

Report limits control browser views and diagnostic plots, **not which cells**
enter spatial LDSC.

| CLI flag                      | Default  | Scope                                                                                        |
| ----------------------------- | -------- | -------------------------------------------------------------------------------------------- |
| `--downsampling-n-spots-2d`   | `300000` | Displayed spots per section.                                                                 |
| `--downsampling-n-spots-3d`   | `200000` | Displayed spots in the combined 3D view.                                                     |
| `--downsampling-n-spots-umap` | `50000`  | Spots used for each report UMAP.                                                             |
| `--downsampling-n-spots-pcc`  | `20000`  | Sampled spots for GSS correlations.                                                          |
| `--top-corr-genes`            | `10`     | Top correlated genes per trait for expression/GSS diagnostic plots and Manhattan highlights. |

The default generates diagnostic plots for the top 10 correlated genes per
trait. Use `--top-corr-genes 50` (Python: `top_corr_genes=50`) for more gene
plots at a higher report-generation cost. This limit does not change spatial
LDSC, enrichment results, or the complete gene-correlation tables.

For a large multi-section report, gsMap can read the marker file once in
storage order and keep just the genes needed for diagnostic plots (up to
512 MiB). Partial rebuilds and smaller datasets read the requested sections
directly. Both paths keep the same spots and values.

The defaults display all analyzed E16.5 E1S1 spots. A lower 2D cap of 150,000
also covers this example and reduces browser load for larger datasets. Leave
UMAP and correlation limits unchanged unless you need more detail.

On the first build, gsMap can compute cell and niche UMAPs in the background
while preparing plots. With spare CPU cores, Quick Mode can start this work
during shared spatial LDSC, or as early as GPU marker scoring. It checks the
sampled embeddings before reusing a layout. For moderate-sized samples, gsMap
reserves up to two workers for the layouts. This uses extra RAM but does
not reduce the number of spots. The UMAP step in the log includes only the
remaining wait and export time.

When only trait names or association values change, an existing report can
reuse its UMAP coordinates and refresh the trait columns by spot ID. Keep
the report data directory. Changing the source H5AD, embedding keys,
annotations or sampling limit invalidates this cache. A forced report
rebuild bypasses the cache.

````{tab} CLI
```text
--downsampling-n-spots-2d 150000
```
````

````{tab} Python
```python
config.downsampling_n_spots_2d = 150000
```
````

(finish-enrichment-report)=
### Example: finish enrichment and the report

After **all three traits** finish, this runs Cauchy enrichment and builds
the combined report with a 150,000-spot 2D display limit, without recalculating
embeddings, GSS or spatial LDSC. The report uses the same SNP × gene weight
matrix as spatial LDSC for Manhattan plots. It finds the processed H5AD files
in the project, so do not pass the raw H5AD inputs again.

````{tab} CLI
```bash
gsmap quick-mode \
    --workdir results \
    --project-name mouse-e16-mosta \
    --dataset-type spatial2D \
    --annotation annotation \
    --spatial-key spatial \
    --plot-origin lower \
    --start-step cauchy \
    --snp-gene-weight-adata-path resources/1000g-hc-grch38-v50-eur/snp_gene_weights.h5ad \
    --sumstats-config-file example_data/example-traits/gwas.yaml \
    --downsampling-n-spots-2d 150000
```
````

````{tab} Python
```python
from gsMap.config import QuickModeConfig
from gsMap.pipeline import run_quick_mode

config = QuickModeConfig(
    workdir="results",
    project_name="mouse-e16-mosta",
    dataset_type="spatial2D",
    annotation="annotation",
    spatial_key="spatial",
    plot_origin="lower",
    start_step="cauchy",
    snp_gene_weight_adata_path="resources/1000g-hc-grch38-v50-eur/snp_gene_weights.h5ad",
    sumstats_config_file="example_data/example-traits/gwas.yaml",
    downsampling_n_spots_2d=150000,
)
run_quick_mode(config)
```
````

Use the same trait list for association testing and reporting. The
{doc}`advanced_usage` describes additional GWAS configuration options.

## Where the work happens

The biological workflow diagram is in
{ref}`Key Concepts <pipeline-overview>`. For performance diagnosis,
start with the log for the slow step:

| Step                    | What to check                                                  | Log under `logs/latest/`                 |
| ----------------------- | -------------------------------------------------------------- | ---------------------------------------- |
| Embeddings              | Expression preparation, graph size, training and device memory | `01_find_latent.log`                     |
| Ranks and marker scores | Expression/rank reading, score computation and output I/O      | `02_latent_to_gene.log`                  |
| Spatial LDSC            | GSS-to-LD transformation and regression time                   | `03_spatial_ldsc.log` and per-trait logs |
| Report                  | Plots, UMAP, sampled GSS reads and browser payload size        | `05_report.log`                          |

For example, inspect the end of the E16.5 marker-score log:

```bash
tail -n 40 results/mouse-e16-mosta/logs/latest/02_latent_to_gene.log
```

Look at sustained timings across the step. Brief pauses or low GPU utilization
do not, by themselves, identify the bottleneck. See {doc}`output_files` for
the full log layout and {doc}`advanced_usage` for safe restart settings.
