"""Trait-specific gene projections for exact LDSC weight initialization.

Only the initializer is projected into gene space. Regression weights still
depend on each cell's LD scores, and each trait retains its own SNP blocks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy import sparse as sp

from gsMap.spatial_ldsc.data.traits import SharedReferenceTrait


def _has_two_annotations(trait):
    """Shared-reference traits have this layout by construction; do not gather them."""
    if isinstance(trait, SharedReferenceTrait):
        return True
    baseline = trait["baseline"]
    return baseline.ndim == 2 and baseline.shape[1] == 3 and np.all(baseline[:, -1] == 1)


def supports_moments(sparse, prepared):
    """The fused fast path has spatial + two annotations + unit intercept."""
    return bool(
        sparse is not None
        and sp.isspmatrix_csr(sparse)
        and sparse.dtype == np.float32
        and prepared
        and all(_has_two_annotations(d) for d in prepared)
    )


@njit(cache=True, nogil=True)
def _project_ordered_rows(indptr, indices, values, rows, n, genes):
    """Accumulate W[rows].T @ N in float64, without copying the selected CSR."""
    out = np.zeros(genes, np.float64)
    for i, row in enumerate(rows):
        weight = np.float64(n[i])
        for j in range(indptr[row], indptr[row + 1]):
            out[indices[j]] += weight * values[j]
    return out


def prepare_moment_design(sparse, prepared, n_blocks, *, workers=1):
    """Prepare contiguous host arrays; fail before unchecked native indexing."""
    from gsMap.spatial_ldsc.backends.cpu_sparse import _validate_csr

    if not supports_moments(sparse, prepared):
        raise ValueError("Moment backend requires float32 CSR and two baseline annotations")
    if not isinstance(n_blocks, int) or n_blocks < 2:
        raise ValueError("Moment regression needs at least two jackknife blocks")
    _validate_csr(sparse)
    if not np.isfinite(sparse.data).all():
        raise ValueError("Non-finite SNP-gene weights")
    count = len(prepared)
    lengths = np.asarray([len(d["indices"]) for d in prepared], dtype=np.int32)
    if np.any(lengths < n_blocks) or np.any(lengths % n_blocks):
        raise ValueError("Trait SNPs must preserve original jackknife block truncation")
    pad = int(lengths.max())
    positions = np.zeros((count, pad), dtype=np.int32)
    features = np.zeros((count, 6, pad), dtype=np.float32)

    def project(t):
        # Each task writes disjoint slices. Keep the SNP traversal and all
        # float reductions for one trait on the same thread, in input order.
        d = prepared[t]
        idx = np.asarray(d["indices"])
        size = int(lengths[t])
        if (
            idx.ndim != 1
            or idx.dtype.kind not in "iu"
            or idx.min() < 0
            or idx.max() >= sparse.shape[0]
        ):
            raise ValueError("Invalid trait SNP mapping")
        ordered = np.all(idx[1:] > idx[:-1])
        if not ordered and len(np.unique(idx)) != size:
            raise ValueError("Invalid trait SNP mapping")
        baseline = d["baseline"]
        if baseline.shape != (size, 3):
            raise ValueError("Invalid baseline shape")
        arrays = {
            key: np.asarray(d[key], dtype=np.float32)
            for key in ("N", "chisq", "baseline_sum", "w_ld")
        }
        for key, values in arrays.items():
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid trait array: {key}")
        n, y, total = arrays["N"], arrays["chisq"], arrays["baseline_sum"]
        nbar = float(d["Nbar"])
        if not np.isfinite(nbar) or nbar <= 0 or np.any(n <= 0):
            raise ValueError("Sample sizes and Nbar must be positive and finite")
        if not np.isfinite(baseline).all() or np.any(y < 0):
            raise ValueError("Invalid baseline or chi-squared response")
        positions[t, :size] = idx
        tile = features[t, :, :size]
        tile[0] = n
        tile[1:3] = baseline[:, :2].T
        tile[3] = y
        tile[4] = total
        np.maximum(arrays["w_ld"], 1, out=tile[5])
        n64 = n.astype(np.float64)
        if ordered:
            projection = _project_ordered_rows(
                sparse.indptr, sparse.indices, sparse.data, idx, n, sparse.shape[1]
            )
        else:
            # SciPy's gather is preferable for scattered rows. Never reorder
            # trait SNPs, which would change the jackknife block membership.
            projection = np.asarray(sparse[idx].T @ n64).ravel()
        return (
            projection / size,
            np.mean(n64 * total),
            10000 * (np.mean(y, dtype=np.float64) - 1),
            nbar,
        )

    if count >= 8 and workers > 1 and sparse.shape[0] >= 65_536:
        # Bound simultaneously live float64 temporaries and CSR gathers.
        with ThreadPoolExecutor(min(workers, count, 8), thread_name_prefix="ldsc-design") as pool:
            projected = list(pool.map(project, range(count)))
    else:
        projected = [project(t) for t in range(count)]
    projections, offsets, numerators, nbars = zip(*projected, strict=True)
    return dict(
        positions=positions,
        features=features,
        lengths=lengths,
        nbar=np.asarray(nbars, dtype=np.float32),  # pre-truncation Nbar
        q=np.asarray(projections, dtype=np.float32),
        offset=np.asarray(offsets, dtype=np.float32)[:, None],
        numerator=np.asarray(numerators, dtype=np.float32)[:, None],
    )


def gene_hsq(design, marker):
    return np.ascontiguousarray(
        np.clip(design["numerator"] / (design["q"] @ marker + design["offset"]), 0, 1),
        dtype=np.float32,
    )
