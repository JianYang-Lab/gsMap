"""Bounded rank-window planning and remapping for large cell types.

Neighbor matrices are only read as consecutive row blocks. They may be NumPy
arrays or :class:`OrderedRows`, which gathers each block on demand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from collections.abc import Iterator

_BLOCK_ENTRIES = 1 << 22


class OrderedRows:
    """Read ``matrix[rows]`` block by block instead of storing a reordered copy.

    ``self_rows`` replaces the -1 of an absent neighbor by the focal observation,
    and ``row_map`` then translates every entry, for example to a rank-file row.
    """

    def __init__(
        self,
        matrix: np.ndarray,
        rows: np.ndarray,
        *,
        self_rows: np.ndarray | None = None,
        row_map: np.ndarray | None = None,
    ) -> None:
        self.matrix = matrix
        self.rows = rows
        self.self_rows = self_rows
        self.row_map = row_map
        self.shape = (len(rows), matrix.shape[1])
        self.dtype = matrix.dtype

    def __getitem__(self, block: slice) -> np.ndarray:
        values = self.matrix[self.rows[block]]
        if self.self_rows is not None:
            focal = self.self_rows[block][:, None]
            np.copyto(values, focal, where=values < 0, casting="same_kind")
        return values if self.row_map is None else self.row_map[values]


def _checked_blocks(neighbors, start: int, stop: int, n_rows: int) -> Iterator[np.ndarray]:
    """Yield bounded row blocks whose entries are all valid row numbers."""
    step = max(1, _BLOCK_ENTRIES // neighbors.shape[1])
    for first in range(start, stop, step):
        block = neighbors[first : min(first + step, stop)]
        if block.min() < 0 or block.max() >= n_rows:
            raise IndexError("Neighbor indices are outside the rank matrix")
        yield block


def _distinct_rows(neighbors, start: int, stop: int, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a presence mask over all rows and the sorted distinct row numbers."""
    present = np.zeros(n_rows, dtype=bool)
    for block in _checked_blocks(neighbors, start, stop, n_rows):
        present[block] = True
    return present, np.flatnonzero(present)


@dataclass(frozen=True)
class RankWindow:
    """A maximal contiguous range of focal rows that fits the rank cache."""

    start: int
    end: int
    unique_rows: int


@dataclass(frozen=True)
class RankWindowMapping:
    """Rows to load for one rank window, and the cache slot of every row in it."""

    unique_rows: int
    rows_to_read: np.ndarray
    update_slots: np.ndarray
    slot_of_row: np.ndarray

    @property
    def retained_rows(self) -> int:
        return self.unique_rows - self.rows_to_read.size


@njit(cache=True, nogil=True)
def _fill_window(neighbors, seen, stamp, unique_count, max_cache_rows):
    """Add focal rows to the open window until the next one would exceed the cap."""
    newly_seen = np.empty(neighbors.shape[1], dtype=np.int64)
    for position in range(neighbors.shape[0]):
        added_count = 0
        for value in neighbors[position]:
            if seen[value] != stamp:
                seen[value] = stamp
                newly_seen[added_count] = value
                added_count += 1
        if unique_count + added_count > max_cache_rows:
            # The rejected focal row must be reconsidered in the next window.
            for column in range(added_count):
                seen[newly_seen[column]] = 0
            return position, unique_count
        unique_count += added_count
    return neighbors.shape[0], unique_count


def plan_rank_windows(neighbors, max_cache_rows: int, global_rows: int) -> list[RankWindow]:
    """Partition an ordered neighbor trace into capacity-maximal windows.

    A cell type whose distinct neighbors all fit in the cache gets one window.
    """
    if len(neighbors.shape) != 2 or 0 in neighbors.shape:
        raise ValueError(f"Neighbor indices must be a non-empty matrix, got {neighbors.shape}")
    if max_cache_rows < 1 or global_rows < 1:
        raise ValueError("Cache and global row counts must be positive")
    if not np.issubdtype(neighbors.dtype, np.integer):
        raise TypeError("Neighbor indices must be integers")

    windows = []
    seen = np.zeros(global_rows, dtype=np.int32)
    start = position = unique_rows = 0
    for block in _checked_blocks(neighbors, 0, neighbors.shape[0], global_rows):
        while len(block):
            accepted, unique_rows = _fill_window(
                block, seen, len(windows) + 1, unique_rows, max_cache_rows
            )
            position += accepted
            block = block[accepted:]
            if len(block):
                if position == start:
                    raise ValueError("One focal row exceeds the rank-window capacity")
                windows.append(RankWindow(start, position, int(unique_rows)))
                start, unique_rows = position, 0
    windows.append(RankWindow(start, position, int(unique_rows)))
    return windows


def independent_rank_window_mapping(
    neighbors, global_rows: int, start: int = 0, stop: int | None = None
) -> RankWindowMapping:
    """Map one independent window to a compact prefix of the device cache."""
    stop = neighbors.shape[0] if stop is None else stop
    _, rows = _distinct_rows(neighbors, start, stop, global_rows)
    slots = np.arange(rows.size, dtype=np.int32)
    slot_of_row = np.zeros(global_rows, dtype=np.int32)
    slot_of_row[rows] = slots
    return RankWindowMapping(rows.size, rows, slots, slot_of_row)


class AdjacentRankWindowIndex:
    """Maintain stable device slots for rows shared by adjacent windows."""

    def __init__(self, capacity_rows: int, global_rows: int) -> None:
        if capacity_rows < 1 or global_rows < 1:
            raise ValueError("Cache and global row counts must be positive")
        self.capacity_rows = int(capacity_rows)
        self.slot_of_rank = np.full(global_rows, -1, dtype=np.int32)
        self.free_slots = np.arange(capacity_rows, dtype=np.int32)
        self.free_count = int(capacity_rows)
        self.previous_rows = np.empty(0, dtype=np.int64)

    def map_window(self, neighbors, start: int = 0, stop: int | None = None) -> RankWindowMapping:
        """Retain intersection rows and assign free slots to newly needed rows."""
        stop = neighbors.shape[0] if stop is None else stop
        present, unique_rows = _distinct_rows(neighbors, start, stop, self.slot_of_rank.size)
        if unique_rows.size > self.capacity_rows:
            raise ValueError(
                f"Window needs {unique_rows.size} rows, cache holds {self.capacity_rows}"
            )

        leaving_rows = self.previous_rows[~present[self.previous_rows]]
        end = self.free_count + leaving_rows.size
        self.free_slots[self.free_count : end] = self.slot_of_rank[leaving_rows]
        self.free_count = end
        self.slot_of_rank[leaving_rows] = -1

        rows_to_read = unique_rows[self.slot_of_rank[unique_rows] < 0]
        if rows_to_read.size > self.free_count:
            raise RuntimeError("Insufficient free device-cache slots")

        self.free_count -= int(rows_to_read.size)
        update_slots = self.free_slots[
            self.free_count : self.free_count + rows_to_read.size
        ].copy()
        self.slot_of_rank[rows_to_read] = update_slots
        self.previous_rows = unique_rows

        # The next window may be mapped while this one is still being scored.
        return RankWindowMapping(
            unique_rows.size, rows_to_read, update_slots, self.slot_of_rank.copy()
        )
