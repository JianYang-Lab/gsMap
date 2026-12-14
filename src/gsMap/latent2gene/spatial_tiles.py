"""Exact, bounded KNN queries for wide spatial sections.

A group shares an initial set of k points, not a neighborhood: the distance
to the furthest of these k points gives a valid upper bound on each query's
own kth distance. Only tree blocks whose bounding boxes are farther away can
be skipped. Ambiguous rows are delegated to the original SciPy tree, using
the original k, so its choice and order of tied neighbors are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

_GROUP_SIZE = 32
_TILE_SIZE = 32


def has_frequent_ties(tree: cKDTree, k: int) -> bool:
    """Avoid doing both searches on regular grids or duplicated points."""
    probe = tree.data[np.linspace(0, tree.n - 1, num=8, dtype=int)]
    distances = tree.query(probe, k=k)[0]
    ambiguous = np.diff(distances, axis=1) <= 1e-13 * distances[:, 1:]
    return np.count_nonzero(ambiguous.any(axis=1)) >= len(probe) // 2


@dataclass(frozen=True)
class SpatialTiles:
    points: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    inverse: np.ndarray

    @classmethod
    def from_tree(cls, tree: cKDTree) -> SpatialTiles:
        # Use the tree's own permutation to obtain spatially compact tiles.
        points = tree.data[tree.indices]
        starts = np.arange(0, tree.n, _TILE_SIZE)
        inverse = np.empty(tree.n, dtype=np.int32)
        inverse[tree.indices] = np.arange(tree.n, dtype=np.int32)
        return cls(
            points.T.copy(),
            np.minimum.reduceat(points, starts, axis=0).T.copy(),
            np.maximum.reduceat(points, starts, axis=0).T.copy(),
            inverse,
        )


@dataclass(frozen=True)
class QueryGroups:
    order: np.ndarray
    points: np.ndarray
    centers: np.ndarray

    @classmethod
    def from_points(cls, points: np.ndarray) -> QueryGroups:
        order = cKDTree(points, leafsize=_GROUP_SIZE // 2).indices
        ordered = np.ascontiguousarray(points[order], dtype=np.float64)
        starts = np.arange(0, len(points), _GROUP_SIZE)
        centers = np.add.reduceat(ordered, starts, axis=0) / _GROUP_SIZE
        if len(ordered) % _GROUP_SIZE:
            centers[-1] = ordered[starts[-1] :].mean(axis=0)
        return cls(order, ordered, centers)


def query_tiles(tree: cKDTree, tiles: SpatialTiles, group: QueryGroups, k: int) -> np.ndarray:
    """Return tree-local indices in input order, exact even at the cutoff."""
    # Any k distinct seeds suffice. Never allow cKDTree's sentinel to be
    # used as an array offset, even for overflow in very large coordinates.
    if tree.m != 3 or group.points.shape[1] != 3 or not 2 <= k <= tree.n:
        raise ValueError("Spatial tiles require XYZ coordinates and 2 <= k <= pool size")
    seed = tree.query(group.centers, k=k)[1]
    if np.any(seed == tree.n):
        return tree.query(group.points[np.argsort(group.order)], k=k)[1]
    out = _search(
        group.points,
        group.order,
        tiles.inverse[seed],
        tiles.points,
        tiles.lower,
        tiles.upper,
        tree.indices,
    )
    missing = out[:, 0] < 0
    if missing.any():
        retry = np.flatnonzero(missing[group.order])
        for start in range(0, len(retry), 256):
            rows = retry[start : start + 256]
            out[group.order[rows]] = tree.query(group.points[rows], k=k)[1]
    return out


@njit(nogil=True, cache=True)
def _bucket_topk(distances, count, minimum, maximum, buckets, links, ordered):
    """Sort only buckets through k+1, without a heap operation per point."""
    span = maximum - minimum
    if not np.isfinite(span) or span < 1e-200:
        return False
    buckets.fill(-1)
    scale = (len(buckets) - 1) / span
    for i in range(count):
        slot = int((distances[i] - minimum) * scale)
        links[i] = buckets[slot]
        buckets[slot] = i

    n = 0
    for head in buckets:
        first = n
        i = head
        while i >= 0:
            # Avoid quadratic work if a tile is dense with equal distances.
            if n - first >= 32:
                return False
            j = n
            while j > first and distances[ordered[j - 1]] > distances[i]:
                ordered[j] = ordered[j - 1]
                j -= 1
            ordered[j] = i
            n += 1
            i = links[i]
        if n > len(buckets):
            break

    # Keep the historical heap ordering even for near-ties or roundoff.
    for i in range(1, min(len(buckets) + 1, n)):
        a = distances[ordered[i - 1]]
        b = distances[ordered[i]]
        if b - a <= 1e-13 * b:
            return False
    return True


@njit(nogil=True, cache=True)
def _search(query, order, seeds, points, lower, upper, ids):
    k, size = seeds.shape[1], len(ids)
    result = np.empty((len(query), k), np.int32)
    bounds = np.empty(lower.shape[1], np.float64)
    distances = np.empty(size, np.float64)
    candidates = np.empty(size, np.int32)
    buckets = np.empty(k, np.int32)
    links = np.empty(size, np.int32)
    ordered = np.empty(size, np.int32)
    for i in range(len(query)):
        row = order[i]
        u, v, w = query[i, 0], query[i, 1], query[i, 2]
        limit = 0.0
        for j in range(k):
            p = seeds[i // _GROUP_SIZE, j]
            dx = u - points[0, p]
            dy = v - points[1, p]
            dz = w - points[2, p]
            limit = max(limit, dx * dx + dy * dy + dz * dz)
        limit *= 1.0 + 1e-13
        if not np.isfinite(limit):
            result[row, 0] = -1
            continue

        # Compute all lower bounds together so LLVM can vectorize this loop.
        for j in range(len(bounds)):
            dx = max(0.0, lower[0, j] - u, u - upper[0, j])
            dy = max(0.0, lower[1, j] - v, v - upper[1, j])
            dz = max(0.0, lower[2, j] - w, w - upper[2, j])
            bounds[j] = dx * dx + dy * dy + dz * dz
        count = 0
        minimum = limit
        for j in range(len(bounds)):
            if bounds[j] > limit:
                continue
            start = j * _TILE_SIZE
            for p in range(start, min(size, start + _TILE_SIZE)):
                dx = u - points[0, p]
                dy = v - points[1, p]
                dz = w - points[2, p]
                d = dx * dx + dy * dy + dz * dz
                distances[count] = d
                candidates[count] = p
                minimum = min(minimum, d)
                count += d <= limit

        if count < k or not _bucket_topk(
            distances, count, minimum, limit, buckets, links, ordered
        ):
            result[row, 0] = -1
            continue
        for j in range(k):
            result[row, j] = ids[candidates[ordered[j]]]
    return result
