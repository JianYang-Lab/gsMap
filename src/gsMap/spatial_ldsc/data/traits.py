"""Trait-specific data preparation for spatial LDSC."""

from __future__ import annotations

import logging
from collections.abc import MutableMapping

import jax.numpy as jnp
import numpy as np

logger = logging.getLogger("gsMap.spatial_ldsc.trait_data")
PARAMETER_KEYS = ("baseline_sum", "chisq", "N", "baseline", "w_ld", "Nbar")


def _scale_baseline(baseline, n, nbar):
    """Scale the annotations by N/Nbar and append the unit intercept."""
    baseline = np.asarray(baseline, dtype=np.float32) * n[:, None] / nbar
    return np.concatenate([baseline, np.ones((len(n), 1), dtype=np.float32)], axis=1)


class SharedReferenceTrait(MutableMapping):
    """Trait arrays whose annotations are gathered from the reference when read.

    All traits repeat rows of the same annotations. Storing those copies would
    take most of the memory of a run with many traits, and the regression
    backend builds its own layout from them anyway.
    """

    def __init__(self, reference, rows, **arrays):
        self._arrays = arrays
        self._gathered = {
            "baseline": lambda: _scale_baseline(
                reference.baseline[rows], arrays["N"], arrays["Nbar"]
            ),
            "baseline_sum": lambda: reference.baseline_sum[rows],
            "w_ld": lambda: reference.weights[rows],
        }

    def __getitem__(self, key):
        return self._gathered[key]() if key in self._gathered else self._arrays[key]

    def __setitem__(self, key, value):
        self._gathered.pop(key, None)
        self._arrays[key] = value

    def __delitem__(self, key):
        del (self._gathered if key in self._gathered else self._arrays)[key]

    def __iter__(self):
        return iter([*self._arrays, *self._gathered])

    def __len__(self):
        return len(self._arrays) + len(self._gathered)


def prepare_shared_trait_arrays(
    data: dict, *, name: str, filename: str, n_ref: int, reference=None
) -> MutableMapping:
    """Normalize an already block-truncated trait without recomputing Nbar.

    Baseline annotations are scaled by N/Nbar and the unit intercept is last.
    Positions remain in the trait's original order until SNP-union indexing.
    With a ``reference`` (`SharedGWASReference`), the annotations are read from
    its ``reference_rows`` on demand.
    """
    positions = np.asarray(data["snp_positions"])
    if np.any(positions < 0) or np.any(positions >= n_ref):
        raise ValueError("Trait SNPs are missing from the LD reference")
    n = np.asarray(data["N"], dtype=np.float32)
    nbar = np.float32(data["Nbar"])
    if reference is not None:
        return SharedReferenceTrait(
            reference,
            data["reference_rows"],
            name=name,
            filename=filename,
            positions=positions,
            chisq=np.asarray(data["chisq"], dtype=np.float32),
            N=n,
            Nbar=nbar,
        )
    return dict(
        name=name,
        filename=filename,
        positions=positions,
        baseline_sum=np.asarray(data["baseline_ld_sum"], dtype=np.float32),
        chisq=np.asarray(data["chisq"], dtype=np.float32),
        N=n,
        Nbar=nbar,
        baseline=_scale_baseline(data["baseline_ld"], n, nbar),
        w_ld=np.asarray(data["w_ld"], dtype=np.float32),
    )


def prepare_snp_data_for_blocks(data: dict, n_blocks: int) -> dict:
    """Prepare SNP-related data arrays for equal-sized jackknife blocks."""
    if n_blocks < 2:
        raise ValueError("n_blocks must be at least 2 for jackknife standard errors")
    if "chisq" in data:
        n_snps = len(data["chisq"])
    elif "N" in data:
        n_snps = len(data["N"])
    else:
        raise ValueError("Cannot determine number of SNPs from data")
    if n_snps < n_blocks:
        raise ValueError(
            f"Spatial LDSC requires at least one SNP per jackknife block: "
            f"n_snps={n_snps}, n_blocks={n_blocks}"
        )

    block_size = n_snps // n_blocks
    n_snps_used = block_size * n_blocks
    n_dropped = n_snps - n_snps_used

    if n_dropped > 0:
        logger.info(
            f"Truncating SNP data: dropping {n_dropped} SNPs "
            f"({n_dropped / n_snps * 100:.3f}%) for {n_blocks} blocks of size {block_size}"
        )

    truncated = {}
    snp_keys = ["baseline_ld_sum", "w_ld", "chisq", "N", "snp_positions", "reference_rows"]

    for key, value in data.items():
        if key in snp_keys and isinstance(value, np.ndarray | jnp.ndarray):
            truncated[key] = value[:n_snps_used]
        elif key == "baseline_ld":
            truncated[key] = (
                value[:n_snps_used] if isinstance(value, np.ndarray) else value.iloc[:n_snps_used]
            )
        else:
            truncated[key] = value

    truncated["block_size"] = block_size
    truncated["n_blocks"] = n_blocks
    truncated["n_snps_used"] = n_snps_used
    truncated["n_snps_original"] = n_snps

    return truncated
