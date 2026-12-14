"""Accelerated searches must reproduce SciPy's actual indices, including ties."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from gsMap.latent2gene import connectivity
from gsMap.latent2gene.spatial_tiles import (
    QueryGroups,
    SpatialTiles,
    has_frequent_ties,
    query_tiles,
)


@pytest.mark.parametrize("k", [64, 200, 301, 512])
@pytest.mark.parametrize("layout", ["planar", "random", "duplicate", "grid", "distant", "compact"])
def test_tile_queries_match_tree(k, layout):
    rng = np.random.default_rng(14)
    points = rng.normal(size=(593, 3))
    if layout == "grid":
        points = rng.integers(-5, 6, size=points.shape).astype(float)
    if layout == "duplicate":
        points[80:220] = points[0]
    if layout == "planar":
        points[:, 2] = 15
    if layout == "compact":
        points *= 1e-120
    q = np.concatenate([points[:47], points[-50:][::-1], points[:5] + 0.1])
    if layout == "distant":
        q[:, 2] += 1e9
    tree = cKDTree(points)
    actual = query_tiles(tree, SpatialTiles.from_tree(tree), QueryGroups.from_points(q), k)
    np.testing.assert_array_equal(actual, tree.query(q, k=k)[1])


def test_tie_heavy_grid_skips_the_accelerator():
    grid = np.indices((17, 17, 1)).reshape(3, -1).T
    tree = cKDTree(grid)
    assert has_frequent_ties(tree, 64)
    tiled = query_tiles(
        tree, SpatialTiles.from_tree(tree), QueryGroups.from_points(grid), len(grid)
    )
    np.testing.assert_array_equal(tiled, tree.query(grid, k=len(grid))[1])


@pytest.mark.parametrize("mode", ["ordinal", "physical_window"])
def test_tiled_queries_preserve_slice_order_masks_and_padding(monkeypatch, mode):
    rng = np.random.default_rng(13)
    ids = np.repeat(np.arange(5), [770, 810, 25, 780, 800])
    coords = rng.normal(size=(len(ids), 3))
    coords[:, 2] = np.array([0, 3, 5, 10, 12])[ids]
    quality = (rng.random(len(ids)) > 0.1) & (ids != 4)
    mask = rng.random(len(ids)) > 0.025
    calls = []
    tiled = connectivity.query_tiles

    def observe(*args):
        result = tiled(*args)
        calls.append(len(result))
        return result

    def run(threads, minimum):
        monkeypatch.setattr(connectivity, "available_cpu_count", lambda: threads)
        monkeypatch.setattr(connectivity, "_TILE_MIN_CANDIDATES", minimum)
        blocks = connectivity._spatial_neighbor_blocks(
            coords, ids, mask, quality, 90, 64, 1, mode, 5.1, 1, max_bytes=4 * 218 * 2050
        )
        return np.vstack([block for _, block, _ in blocks])

    monkeypatch.setattr(connectivity, "query_tiles", observe)
    expected = run(1, 2**30)
    assert not calls
    actual = run(4, 0)
    assert calls
    np.testing.assert_array_equal(actual, expected)
    assert np.any(actual == -1)

    # Even when the output block exceeds the tile workspace, keep using
    # bounded tile batches instead of reverting the entire slice to SciPy.
    calls.clear()
    monkeypatch.setattr(connectivity, "_TILE_QUERY_BYTES", 16 * 90 * 160)
    bounded = run(1, 0)
    assert calls
    assert max(calls) == 160
    np.testing.assert_array_equal(bounded, expected)
