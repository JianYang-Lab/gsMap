"""Optional persistent cache of GWAS rows, never of fitted or ST-specific data."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from gsMap.spatial_ldsc.data.sumstats import ReferenceRows, read_reference_arrays

logger = logging.getLogger("gsMap.spatial_ldsc.io")


def _identity(path: Path):
    st = path.stat()
    return (str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _load(path, key, size):
    # NPZ checks CRCs and does not require pickle. Never trust a partially
    # written file, or silently use rows from another reference.
    with np.load(path, allow_pickle=False) as f:
        if f["key"].item() != key:
            raise ValueError("GWAS cache identity mismatch")
        mask, n, z, qc = f["mask"], f["n"], f["z"], f["qc"]
    if (
        mask.shape != ((size + 7) // 8,)
        or mask.dtype != np.uint8
        or n.dtype != np.float32
        or z.dtype != np.float32
        or z.ndim != 1
        or n.shape not in ((1,), z.shape)
        or qc.shape != (2,)
        or qc.dtype != np.float64
    ):
        raise ValueError("Invalid cached GWAS rows")
    rows = np.flatnonzero(np.unpackbits(mask, count=size))
    if rows.shape != z.shape:
        raise ValueError("GWAS cache row count mismatch")
    return ReferenceRows(rows, np.broadcast_to(n, z.shape), z, np.float32(qc[0]), qc[1])


def _publish(path, key, data, size):
    # Input rows are unique and in reference order: one bit per SNP suffices.
    present = np.zeros(size, dtype=bool)
    present[data.positions] = True
    n = data.n
    if len(n) and np.all(n == n[0]):
        n = n[:1]
    # Each writer has its own 0600 file; simultaneous fills are harmless.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(
                stream,
                key=key,
                mask=np.packbits(present),
                n=n,
                z=data.z,
                qc=np.array([data.n_max, data.lambda_gc], dtype=np.float64),
            )
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class GWASCache:
    """Only cache pre-filter numeric matches. Reapply thresholds, LD weights,
    baseline scaling, sample means and jackknife truncation on every run.
    """

    def __init__(self, directory, snps):
        self.root = Path(directory) / "gsmap_gwas_v1"
        self.snps = snps
        # Hash positions as well as the bytes so ["ab", "c"] != ["a", "bc"].
        digest = hashlib.sha256(b"gsmap_gwas_v1")
        digest.update(repr((len(snps), snps.offset)).encode())
        for buffer in snps.buffers():
            digest.update(repr(None if buffer is None else len(buffer)).encode() + b":")
            if buffer is not None:
                digest.update(memoryview(buffer))
        self.reference = digest

    def read(self, source):
        path = Path(source)
        identity = _identity(path)
        digest = self.reference.copy()
        digest.update(repr(identity).encode())
        key = digest.hexdigest()
        target = self.root / f"{key}.npz"
        try:
            data = _load(target, key, len(self.snps))
        except FileNotFoundError:
            pass
        except (OSError, BadZipFile, EOFError, ValueError, KeyError, TypeError) as error:
            logger.warning("Ignoring GWAS cache %s: %s", target, error)
        else:
            if _identity(path) != identity:
                raise RuntimeError(f"GWAS input changed during cache read: {path}")
            logger.debug("Reused aligned GWAS rows for %s", path)
            return data

        parsed = read_reference_arrays(path, self.snps)
        if parsed is None:
            return None
        data, _ = parsed
        if _identity(path) != identity:
            raise RuntimeError(f"GWAS input changed during parsing: {path}")
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            _publish(target, key, data, len(self.snps))
        except OSError as error:
            logger.warning("Could not cache GWAS rows at %s: %s", target, error)
        return data
