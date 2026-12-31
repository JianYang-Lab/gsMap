"""Keep the neighbor matrices of finished cell types on disk instead of in memory."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from gsMap.utils.matrix_io import pread_into

if TYPE_CHECKING:
    import os

    import h5py

_BLOCK_BYTES = 64 * 1024**2


@dataclass(frozen=True)
class _Part:
    rows: np.ndarray
    offset: int
    dtype: np.dtype


class NeighborStore:
    """Collect neighbor matrices by cell type and write them in observation order.

    With hundreds of neighbors per cell, the matrices of an atlas are larger than
    everything else marker scoring holds. The file has no name on disk, so it is
    removed even when the process is killed.
    """

    def __init__(self, directory: str | os.PathLike, n_obs: int) -> None:
        self.n_obs = n_obs
        self._file = tempfile.TemporaryFile(dir=directory)
        self._parts: dict[str, list[_Part]] = {}
        self._layout: dict[str, tuple[int, int]] = {}

    def append(self, key: str, rows: np.ndarray, values: np.ndarray, *, missing: int) -> None:
        """Store ``values`` for the ascending observation ``rows`` of one cell type."""
        layout = (values.shape[1], missing)
        if len(rows) != len(values) or np.any(rows[1:] <= rows[:-1]):
            raise ValueError("Neighbor rows must be ascending, one per matrix row")
        if self._layout.setdefault(key, layout) != layout:
            raise ValueError(f"Cell types disagree on the shape of {key}")
        part = _Part(rows, self._file.tell(), values.dtype)
        self._file.write(memoryview(np.ascontiguousarray(values)).cast("B"))
        self._parts.setdefault(key, []).append(part)

    def write(self, group: h5py.Group) -> None:
        """Write one AnnData array per key; rows of no cell type get the missing value."""
        self._file.flush()
        fd = self._file.fileno()
        for key, parts in self._parts.items():
            width, missing = self._layout[key]
            # Small and large cell indices may have been stored with different widths.
            dtype = np.result_type(*(part.dtype for part in parts))
            dataset = group.create_dataset(key, (self.n_obs, width), dtype)
            dataset.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
            step = max(1, _BLOCK_BYTES // max(1, width * dtype.itemsize))
            for start in range(0, self.n_obs, step):
                stop = min(start + step, self.n_obs)
                block = np.full((stop - start, width), missing, dtype)
                for part in parts:
                    # Ascending rows: this block is one contiguous read per cell type.
                    first, last = np.searchsorted(part.rows, (start, stop))
                    if first == last:
                        continue
                    values = np.empty((last - first, width), part.dtype)
                    pread_into(fd, values, part.offset + int(first) * values[0].nbytes)
                    block[part.rows[first:last] - start] = values
                dataset[start:stop] = block

    def close(self) -> None:
        self._file.close()
