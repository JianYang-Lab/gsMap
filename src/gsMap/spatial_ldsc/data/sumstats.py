"""Fast tab-separated GWAS parsing without millions of Python SNP strings.

Global QC statistics are computed *before* restricting to reference SNPs.
Unusual whitespace formats continue through the existing pandas reader.
"""

from __future__ import annotations

import bz2
import gzip
import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
from numba import njit

logger = logging.getLogger("gsMap.spatial_ldsc.io")

# Avoid compilation overhead on small studies and bound the hash table to 256 MiB.
_MIN_FAST_LOOKUP_ROWS = 500_000
_MAX_FAST_LOOKUP_ROWS = 32_000_000

# Match pandas read_csv's standard NA tokens plus gsMap's explicit "." token.
_NULL_VALUES = [
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
    ".",
]


@njit(nogil=True, cache=True)
def _lookup_utf8(data, offsets, n_rows, capacity):
    """Index original row numbers, comparing full IDs even on collisions."""
    # Fit a 7-bit fingerprint beside the 1-based row without enlarging the
    # table. Most collisions can then skip two random reads of offsets/data.
    # Zero is empty. A matching fingerprint is never enough to match a SNP.
    row_mask = (1 << 25) - 1
    tag_mask = (1 << 32) - 1 - row_mask
    if n_rows > row_mask:
        return None
    slots = np.zeros(capacity, np.uint32)
    keep = np.zeros(n_rows, np.bool_)
    matches = np.empty(len(offsets) - 1 - n_rows, np.int32)
    for i in range(len(offsets) - 1):
        start = offsets[i]
        end = offsets[i + 1]
        # Decimal suffixes are typical, but the IDs need not be rs numbers.
        key = 0
        for j in range(start, end):
            key = key * 10 + data[j]
        hashed = key * 2654435761
        slot = hashed & (capacity - 1)
        tag = (hashed >> 7) & tag_mask
        for _ in range(128):
            entry = slots[slot]
            if not entry:
                if i < n_rows:
                    keep[i] = True
                    slots[slot] = tag | (i + 1)
                break
            if entry & tag_mask != tag:
                slot = (slot + 1) & (capacity - 1)
                continue
            entry &= row_mask
            other = offsets[entry - 1]
            if offsets[entry] - other == end - start:
                for j in range(end - start):
                    if data[start + j] != data[other + j]:
                        break
                else:
                    break
            slot = (slot + 1) & (capacity - 1)
        else:
            # Highly clustered IDs: discard partial results and defer to Arrow.
            return None
        if i >= n_rows:
            matches[i - n_rows] = entry - 1
    return keep, matches


def _reference_rows(snps, reference):
    """Map reference entries to first GWAS rows; retain unmapped SNPs for QC."""
    n = len(snps)
    if isinstance(reference, pa.ChunkedArray):
        reference = reference.combine_chunks()
    if (
        _MIN_FAST_LOOKUP_ROWS <= n <= _MAX_FAST_LOOKUP_ROWS
        and pa.types.is_string(snps.type)
        and pa.types.is_string(reference.type)
        and not snps.null_count
        and not reference.null_count
        and snps.nbytes + reference.nbytes < 1 << 30
    ):
        # Use contiguous UTF-8 offsets only for non-null string arrays.
        # Null equality, very large inputs and small jobs retain Arrow semantics.
        ids = pa.concat_arrays([*snps.chunks, reference])
        _, offsets, data = ids.buffers()
        found = _lookup_utf8(
            np.frombuffer(data, np.uint8),
            np.frombuffer(offsets, np.int32, count=len(ids) + 1),
            n,
            1 << (n * 5 // 3).bit_length(),
        )
        if found is not None:
            return found
        del ids, offsets, data
    queries = pa.chunked_array([*snps.chunks, reference])
    lookup = pc.index_in(queries, value_set=snps)
    first = lookup.slice(0, n).to_numpy()
    keep = first == np.arange(n, dtype=np.int32)
    return keep, pc.fill_null(lookup.slice(n), -1).to_numpy()


class ReferenceRows(NamedTuple):
    """Unfiltered, deduplicated matches and pre-intersection QC statistics."""

    positions: np.ndarray
    n: np.ndarray
    z: np.ndarray
    n_max: np.float32
    lambda_gc: float


def read_reference_arrays(path, reference):
    """Return numeric matches in reference order and the original column order.

    Arrow owns the full SNP column as compact UTF-8 buffers. Only reference
    matched row offsets are needed by the shared backend. Each file uses one
    parser thread; parallelism is controlled by the bounded file-preparation pool.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else bz2.open if path.suffix == ".bz2" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        header = stream.readline().rstrip("\r\n").split("\t")
    if not {"SNP", "N", "Z"}.issubset(header) or len(header) != len(set(header)):
        return None
    try:
        table = csv.read_csv(
            str(path),
            read_options=csv.ReadOptions(use_threads=False),
            parse_options=csv.ParseOptions(delimiter="\t"),
            convert_options=csv.ConvertOptions(
                include_columns=["SNP", "N", "Z"],
                column_types={"SNP": pa.string(), "N": pa.float64(), "Z": pa.float64()},
                null_values=_NULL_VALUES,
                strings_can_be_null=True,
            ),
        )
    except pa.ArrowInvalid as error:
        logger.debug("Tabular GWAS fast path unavailable for %s: %s", path, error)
        return None
    original_rows = len(table)
    # Build the large GWAS ID hash table once. The first part of the lookup
    # identifies first occurrences for whole-file QC; the tail maps reference
    # IDs directly to those same original rows, without filtering the table.
    keep, positions = _reference_rows(table["SNP"], reference)
    n = table["N"].to_numpy().astype(np.float32)
    z = table["Z"].to_numpy().astype(np.float32)
    unique_rows = int(keep.sum())
    qc_n, qc_z = (n, z) if unique_rows == original_rows else (n[keep], z[keep])
    n_max = pd.Series(qc_n, copy=False).max()
    lambda_gc = np.median(qc_z**2) / 0.4559364 if unique_rows else np.float32(np.nan)
    present = positions >= 0
    # Carry the reference offsets through QC as the temporary DataFrame
    # index. There is no need to hash the retained SNP strings a second time.
    rows = np.flatnonzero(present)
    selected = positions[rows]
    logger.info(
        "Read %d GWAS rows (%d unique); materialized %d reference SNPs via Arrow",
        original_rows,
        unique_rows,
        len(rows),
    )
    return ReferenceRows(rows, n[selected], z[selected], n_max, lambda_gc), header


def read_reference_sumstats(path, reference_snps):
    """Return a labeled frame for individual traits and non-aligned references."""
    if reference_snps.inferred_type != "string":
        return None
    reference = reference_snps if reference_snps.is_unique else reference_snps.drop_duplicates()
    parsed = read_reference_arrays(path, pa.array(reference, type=pa.string()))
    if parsed is None:
        return None
    data, header = parsed
    columns = {"SNP": reference.take(data.positions), "N": data.n, "Z": data.z}
    frame = pd.DataFrame(
        {name: columns[name] for name in header if name in columns}, index=data.positions
    )
    return frame, data.n_max, data.lambda_gc
