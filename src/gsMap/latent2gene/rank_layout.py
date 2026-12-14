"""Locality of rank rows on shared storage, independent of observation order."""

import hashlib

import numpy as np
import pandas as pd

from .row_ordering_jax import _morton_order

RANK_ROW_KEY = "_gsmap_rank_row"


def spatial_write_order(obs, coords, annotation, batch_rows):
    """Group already computed rows within each write, never across writes."""
    n = len(obs)
    spatial = np.empty(n, dtype=np.int64)
    spatial[_morton_order(np.asarray(coords)[:, :2], preserve_axis_scale=False)] = np.arange(n)
    keys = [spatial]
    if "High_quality" in obs:
        keys.append(pd.factorize(obs["High_quality"])[0])
    if annotation is not None:
        keys.append(pd.factorize(obs[annotation])[0])
    # Last key is primary. The original rank reduction and output batch
    # boundaries (including a short final batch) are unchanged.
    keys.append(np.arange(n) // batch_rows)
    return np.lexsort(keys)


def rank_layout(rows):
    return {
        "kind": "obs_to_rank_v1",
        "column": RANK_ROW_KEY,
        "sha256": hashlib.sha256(np.ascontiguousarray(rows, dtype="<i8")).hexdigest(),
    }


def load_rank_rows(obs, metadata):
    """Accept identity checkpoints or a verified observation-to-disk permutation."""
    if "rank_row_layout" not in metadata and RANK_ROW_KEY not in obs:
        return None
    if RANK_ROW_KEY not in obs:
        raise ValueError("Missing rank row mapping in concatenated observations")
    rows = obs[RANK_ROW_KEY].to_numpy()
    if (
        rows.dtype.kind not in "iu"
        or np.any(rows < 0)
        or np.any(rows >= len(rows))
        or metadata.get("rank_row_layout") != rank_layout(rows)
    ):
        raise ValueError("Invalid rank row mapping or mismatched rank checkpoint")
    seen = np.zeros(len(rows), dtype=bool)
    seen[rows] = True
    if not seen.all():
        raise ValueError("Rank row mapping contains duplicate rows")
    return rows.astype(np.int32, copy=False)
