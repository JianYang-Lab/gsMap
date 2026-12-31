# Performance and scalability

The default settings work well for most datasets, so start with a tutorial
command as it is. Use this page to plan a run, or to find what to change when a
run is slow or runs out of memory.

## What to expect

These are complete tutorial runs with default settings on eight CPU cores and a
local disk, with and without one GPU:

| Tutorial                                                       | Cells        | GWAS | CPU only   | With a GPU | Memory | Disk   |
| -------------------------------------------------------------- | ------------ | ---- | ---------- | ---------- | ------ | ------ |
| {doc}`One mouse embryo section <2d_tutorial/mouse_embryo>`     | 0.12 million | 1    | 17 min     | 7 min      | 9 GB   | 23 GB  |
| {doc}`Whole mouse embryo, 84 sections <3d_tutorial/mouse_e11>` | 6.6 million  | 3    | 2 h 10 min | 1 h        | 21 GB  | 460 GB |

Use them as a rough guide: your time depends on your computer, storage and data.

- **Memory:** the table shows the peak. Ask for more, for example 32 GB for the
  largest run above.
- **Disk:** gene specificity scores need about `4 × cells × genes` bytes, or
  80 GB for one million cells with 20,000 genes. gsMap also saves a copy of your
  input data with the embeddings, which can need as much space again.

## Choose CPU or GPU

gsMap uses a GPU when it finds one and otherwise runs on the CPU. You do not
need to set anything. In the examples above, one GPU made the whole run about
twice as fast.

**To run on the CPU only** on a computer that has a GPU, hide the GPU and add
`--no-gpu` to your command:

```bash
export CUDA_VISIBLE_DEVICES=""
```

Both are needed: `--no-gpu` alone does not turn off the GPU for embeddings.

**To use several GPUs** on one computer, add `--ldsc-num-gpus` with their number,
for example `--ldsc-num-gpus 4`. This speeds up spatial LDSC only.

## Analyze many GWAS together

One run with many GWAS is much faster than one run per GWAS, because gsMap
computes the gene specificity scores and LD scores once and shares them.

List the GWAS in a file, for example `example_data/example-traits/gwas.yaml`.
Paths are relative to this file:

```yaml
IQ: IQ.sumstats.gz
Height: Height.sumstats.gz
MCHC: MCHC.sumstats.gz
```

Then replace `--trait-name` and `--sumstats-file` in your command with:

```text
--sumstats-config-file example_data/example-traits/gwas.yaml
```

**To add GWAS later**, add them to the list and run the same command again.
gsMap skips finished steps and finished GWAS, then updates the report.

```{important}
gsMap skips a step when its output files exist. If you change the input data,
the reference files or the analysis settings, use a new `--project-name`.
```

## Stop early and continue later

Add `--stop-step` to end a run after a chosen step. For example, compute only the
embeddings and gene specificity scores first:

```text
--stop-step latent2gene
```

To continue, run the same command without this option. gsMap skips the finished
steps, so keep the whole project folder between runs.

The steps are, in order: `find_latent` (embeddings), `latent2gene` (gene
specificity scores), `spatial_ldsc` (cell–trait association), `cauchy` (region
enrichment) and `report`.

## Fix a slow run or a memory error

Add one option at a time to your command. These options change speed, memory use
or the report display, not which cells are analyzed.

| Problem                                             | Try                                |
| --------------------------------------------------- | ---------------------------------- |
| GPU memory runs out during gene specificity scoring | `--mkscore-batch-size 50`          |
| GPU memory runs out during spatial LDSC             | `--spots-per-chunk-quick-mode 25`  |
| Computer memory runs out while reading many GWAS    | `--ldsc-gwas-workers 4`            |
| Spatial LDSC uses more CPU cores than you want      | `--ldsc-compute-workers 8`         |
| Reading and writing files is slow (network storage) | `--memmap-tmp-dir /path/to/ssd`    |
| The report is slow in the browser                   | `--downsampling-n-spots-2d 100000` |

To see which step is slow, open the logs in `<project>/logs/latest/`. Each step
ends with its time and peak memory.

## Use a computing cluster

- Run gsMap in a job on a compute node. Eight CPU cores are a good start.
- gsMap uses the CPU cores and GPU that Slurm assigns to the job.
- Put all GWAS in one job. Do not let two jobs write to the same project folder.
- Keep results on permanent storage. A node's local disk may be erased when the
  job ends.

## Python and other options

In Python, use the same option names with underscores, for example
`QuickModeConfig(..., ldsc_num_gpus=4)`. `--no-gpu` becomes `use_gpu=False`.

{doc}`cli_reference` lists every option. For speed measured on specific CPUs and
GPUs, see the
[benchmark files](https://github.com/JianYang-Lab/gsMap/tree/main/docs/source/_static/benchmarks).
