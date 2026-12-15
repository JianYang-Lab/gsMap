"""Reproducible CPU-only scaling check, no external GWAS or marker files.

Run the same script with each checkout's src/ on PYTHONPATH. For example:

    PYTHONPATH=src python tests/tools/benchmark_cpu_moments.py --workers 1 4 16

Reports warm kernel throughput, not GWAS preparation or file I/O. The checksum
must match across worker counts, builds and group sizes on the same host.
"""

import argparse
import hashlib
from contextlib import closing
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from gsMap.spatial_ldsc.backends.regression import select_moment_backend
from gsMap.utils.cpu import available_cpu_count

BLOCKS = 200


def panel(count, rows, spots):
    """Different ordered SNP masks, including gaps across tile/block boundaries."""
    rng = np.random.default_rng(20261215)
    genes = 2048
    weights = rng.random(rows * 8, dtype=np.float32)
    first = np.arange(rows, dtype=np.int32) * genes // rows
    indices = (first[:, None] + np.arange(8, dtype=np.int32)) % genes
    matrix = csr_matrix(
        (weights, indices.ravel(), np.arange(0, rows * 8 + 1, 8, dtype=np.int32)),
        shape=(rows, genes),
    )
    marker = rng.random((genes, spots), dtype=np.float32)
    traits = []
    for _ in range(count):
        idx = np.flatnonzero(rng.random(rows) < 0.94)
        idx = idx[: len(idx) // BLOCKS * BLOCKS].astype(np.int32)
        size = len(idx)
        n = rng.uniform(20_000, 60_000, size).astype(np.float32)
        baseline = rng.uniform(0.1, 4, (size, 3)).astype(np.float32)
        baseline[:, 2] = 1
        traits.append(
            dict(
                indices=idx,
                N=n,
                Nbar=n.mean(),
                baseline=baseline,
                baseline_sum=baseline[:, :2].sum(axis=1),
                w_ld=rng.uniform(1, 8, size).astype(np.float32),
                chisq=rng.chisquare(1.2, size).astype(np.float32),
            )
        )
    return matrix, marker, traits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[available_cpu_count()])
    parser.add_argument("--traits", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--snps", type=int, default=100_000)
    parser.add_argument("--spots", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if min(*args.workers, args.traits, args.spots, args.repeat) < 1 or args.snps < 2 * BLOCKS:
        parser.error("Need positive sizes and at least 400 SNPs")
    matrix, marker, traits = panel(args.traits, args.snps, args.spots)
    print("workers,traits,batch,spots,mode,median_s,spot_traits_per_s,sha256", flush=True)
    expected = None
    for workers in args.workers:
        config = SimpleNamespace(
            n_blocks=BLOCKS,
            ldsc_compute_workers=workers,
            ldsc_trait_batch_size=args.batch,
            spots_per_chunk_quick_mode=args.spots,
            ldsc_regression_backend="moments",
        )
        model = select_moment_backend(config, matrix, traits, None, "cpu")
        with closing(model), threadpool_limits(limits=1, user_api="blas"):
            mode = "stream" if model._tile_plan is not None else "materialized"
            output = model.compute(marker)
            if expected is None:
                expected = output.copy()
            np.testing.assert_array_equal(output, expected)
            times = []
            for _ in range(args.repeat):
                start = perf_counter()
                output = model.compute(marker)
                times.append(perf_counter() - start)
                np.testing.assert_array_equal(output, expected)
            seconds = median(times)
            rate = args.traits * args.spots / seconds
            print(
                f"{model.threads},{args.traits},{args.batch},{args.spots},{mode},"
                f"{seconds:.5f},{rate:.1f},{hashlib.sha256(output.tobytes()).hexdigest()}",
                flush=True,
            )


if __name__ == "__main__":
    main()
