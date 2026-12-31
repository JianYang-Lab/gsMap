"""
Connectivity matrix building for homogeneous spot identification
Implements the spatial → anchor → homogeneous neighbor finding algorithm
"""

import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial

import anndata as ad
import jax
import jax.numpy as jnp
import numpy as np
import scanpy as sc
from jax import jit, lax
from rich.progress import track
from scipy.spatial import cKDTree

from gsMap.config import (
    CrossSliceSelectionMode,
    DatasetType,
    HomogeneousSelectionMode,
    LatentToGeneConfig,
)
from gsMap.latent2gene.spatial_tiles import (
    QueryGroups,
    SpatialTiles,
    has_frequent_ties,
    query_tiles,
)
from gsMap.utils.cpu import available_cpu_count
from gsMap.utils.logging_config import is_interactive_output

logger = logging.getLogger(__name__)

_CANDIDATE_BYTES = 256 * 1024**2
_TILE_MIN_CANDIDATES = 64_000_000
_TILE_QUERY_BYTES = 64 << 20


def _prefetch_spatial_blocks(blocks):
    """Build the next CPU search block while the GPU selects the current one."""
    with ThreadPoolExecutor(1, thread_name_prefix="gsmap-candidates") as pool:
        pending = pool.submit(next, blocks, None)
        while (block := pending.result()) is not None:
            pending = pool.submit(next, blocks, None)
            yield block
            del block


def _query_spatial_tree(
    tree,
    global_rows,
    coords,
    output,
    rows,
    offset,
    k,
    cpu_limit,
    *,
    query_groups=1,
    tiles=None,
    queries=None,
):
    """Fill a fixed-width neighbor slot, bounding temporary distance/index arrays."""
    if k == 0:
        return
    # Keep the requested k even for a small tree: shrinking the heap can
    # change the order of equidistant neighbors. SciPy pads with tree.n.
    lookup = np.empty(tree.n + 1, dtype=np.int32)
    lookup[:-1] = global_rows
    lookup[-1] = -1
    if tiles is not None and queries is not None and 64 <= k <= min(tree.n, 512):
        local = query_tiles(tree, tiles, queries, k)
        output[rows, offset : offset + k] = lookup[local]
        return
    batch = max(1, (64 << 20) // (k * 16 * query_groups))
    for start in range(0, len(rows), batch):
        selected = rows[start : start + batch]
        # Starting many threads for a few dozen queries is more expensive
        # than the search itself on sections with rare annotations.
        workers = min(cpu_limit, 16, 1 + len(selected) // 256)
        local = tree.query(coords[selected], k=k, workers=workers)[1]
        output[selected, offset : offset + k] = lookup[local.reshape(-1, k)]


def find_spatial_neighbors_with_slices(
    coords: np.ndarray,
    slice_ids: np.ndarray | None = None,
    query_cell_mask: np.ndarray | None = None,
    high_quality_cell_mask: np.ndarray = None,
    k_central: int = 101,
    k_adjacent: int = 50,
    n_adjacent_slices: int = 2,
    cross_slice_selection_mode: CrossSliceSelectionMode | str = (CrossSliceSelectionMode.ORDINAL),
    cross_slice_max_distance: float | None = None,
    cross_slice_z_scale: float = 1.0,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """
    Find spatial neighbors with slice-aware search for 3D data.

    For 2D data (slice_ids is None), performs standard KNN.
    For 3D data, implements slice-aware neighbor search:
    - Finds k_central neighbors on the same slice
    - Finds k_adjacent neighbors on each of n_adjacent_slices above and below

    KDTrees are built using only high quality cells, and neighbors are searched
    within high quality cells only.

    Args:
        coords: Spatial coordinates in XY (2D) or XYZ (3D) column order.
        slice_ids: Slice/z-coordinate indices (n_cells,) - sequential integers
        query_cell_mask: Boolean mask for cells to find neighbors for
        high_quality_cell_mask: Boolean mask for high quality cells (defines the neighbor search pool)
        k_central: Number of neighbors to find on the central slice
        k_adjacent: Number of neighbors to find on each adjacent slice
        n_adjacent_slices: Number of slices to search above and below for ordinal
            selection, or half the maximum number of physical-window sections.
        cross_slice_selection_mode: Select sections by ordinal IDs (legacy) or
            measured physical z distance.
        cross_slice_max_distance: Maximum physical z distance when using
            physical-window selection; Z is always the third column.
        cross_slice_z_scale: Physical units per registered z-coordinate unit.

    Returns:
        Tuple of:
        - spatial_neighbors: Array of neighbor indices (n_query_cells, k_central + 2*n_adjacent_slices*k_adjacent)
        - neighbor_pool_per_slice: Dict mapping slice_id to local indices of neighbor pool cells on that slice
    """
    _, candidates, pools = next(
        _spatial_neighbor_blocks(
            coords,
            slice_ids,
            query_cell_mask,
            high_quality_cell_mask,
            k_central,
            k_adjacent,
            n_adjacent_slices,
            cross_slice_selection_mode,
            cross_slice_max_distance,
            cross_slice_z_scale,
            max_bytes=None,
        )
    )
    return candidates, pools


def _spatial_neighbor_blocks(
    coords,
    slice_ids,
    query_cell_mask,
    high_quality_cell_mask,
    k_central,
    k_adjacent,
    n_adjacent_slices,
    cross_slice_selection_mode,
    cross_slice_max_distance,
    cross_slice_z_scale,
    *,
    max_bytes: int | None,
    reserve_dispatch: bool = False,
) -> Iterator[tuple[int, np.ndarray, dict[int, np.ndarray]]]:
    """Bound only the query buffer. Trees always contain the entire eligible pool."""
    n_cells = len(coords)
    if query_cell_mask is None:
        query_cell_mask = np.ones(n_cells, dtype=bool)

    if high_quality_cell_mask is None:
        high_quality_cell_mask = np.ones(n_cells, dtype=bool)

    logger.debug(
        f"Finding neighbors: {high_quality_cell_mask.sum()}/{n_cells} cells are high quality"
    )

    query_cell_indices = np.where(query_cell_mask)[0]
    n_query_cells = len(query_cell_indices)

    # Neighbor pool: high quality cells that will be used to build KDTrees
    # (intersection of query_cell_mask and high_quality_cell_mask)
    neighbor_pool_mask = query_cell_mask & high_quality_cell_mask
    neighbor_pool_indices = np.where(neighbor_pool_mask)[0]

    total_neighbors_per_cell = k_central + (
        2 * n_adjacent_slices * k_adjacent if slice_ids is not None else 0
    )
    rows_per_block = max(1, n_query_cells)
    if max_bytes is not None:
        rows_per_block = max(1, max_bytes // (4 * max(1, total_neighbors_per_cell)))
    starts = range(0, max(1, n_query_cells), rows_per_block)
    if n_query_cells == 0 or len(neighbor_pool_indices) == 0:
        for start in starts:
            size = min(n_query_cells - start, rows_per_block)
            yield start, np.full((size, total_neighbors_per_cell), -1, dtype=np.int32), {}
        return

    cpu_limit = available_cpu_count()
    # A saturated CPU team can stall the GPU launcher while prefetching.
    # Leave small allocations alone: here the tree search dominates.
    if reserve_dispatch and cpu_limit >= 8:
        cpu_limit -= 1
    # If no slice_ids provided, perform standard 2D KNN
    if slice_ids is None:
        logger.info(f"No slice IDs provided, performing standard 2D KNN with k={k_central}")
        # Build tree with neighbor pool cells only
        kdtree = cKDTree(coords[neighbor_pool_mask])
        for start in starts:
            rows = query_cell_indices[start : start + rows_per_block]
            candidates = np.empty((len(rows), k_central), dtype=np.int32)
            _query_spatial_tree(
                kdtree,
                neighbor_pool_indices,
                coords[rows],
                candidates,
                np.arange(len(rows)),
                0,
                k_central,
                cpu_limit,
            )
            yield start, candidates, {}
            del candidates
        return

    # Slice-aware neighbor search with fixed-size arrays
    logger.info(
        f"Performing slice-aware neighbor search: k_central={k_central}, "
        f"k_adjacent={k_adjacent}, n_adjacent_slices={n_adjacent_slices}"
    )

    query_cell_slice_ids = slice_ids[query_cell_mask]
    query_cell_coords = coords[query_cell_mask]

    # Get unique slices and create mapping for all query cells
    unique_slice_ids = np.unique(query_cell_slice_ids)
    slice_to_query_cell_indices = {
        s: np.where(query_cell_slice_ids == s)[0] for s in unique_slice_ids
    }

    # Create mapping for neighbor pool cells per slice (for building KDTrees)
    neighbor_pool_per_slice = {}

    # Get slice IDs and coordinates for neighbor pool cells
    neighbor_pool_slice_ids = slice_ids[neighbor_pool_mask]
    neighbor_pool_coords = coords[neighbor_pool_mask]

    for slice_id in unique_slice_ids:
        # Find neighbor pool cells on this slice (in the neighbor_pool array)
        slice_neighbor_pool_mask = neighbor_pool_slice_ids == slice_id
        slice_neighbor_pool_local_indices = np.where(slice_neighbor_pool_mask)[0]
        neighbor_pool_per_slice[slice_id] = slice_neighbor_pool_local_indices
        logger.debug(
            f"Slice {slice_id}: {len(slice_neighbor_pool_local_indices)} high quality cells"
        )

    # Pre-compute KDTree for each slice using neighbor pool cells only
    # Note: KDTree can handle cases where k > number of points in tree
    # It will return valid neighbors first, then fill remaining slots with invalid indices
    slice_kdtrees = {}
    for slice_id in unique_slice_ids:
        # Use neighbor pool cells to build tree
        slice_neighbor_pool_local = neighbor_pool_per_slice.get(slice_id, np.array([]))
        if len(slice_neighbor_pool_local) > 0:  # Build tree as long as there's at least 1 hq cell
            # Get coordinates of neighbor pool cells on this slice
            slice_neighbor_pool_coords = neighbor_pool_coords[slice_neighbor_pool_local]
            kdtree = cKDTree(slice_neighbor_pool_coords)
            # Store tree with global indices of neighbor pool cells
            slice_kdtrees[slice_id] = (kdtree, neighbor_pool_indices[slice_neighbor_pool_local])

            if len(slice_neighbor_pool_local) < max(k_central, k_adjacent):
                logger.warning(
                    f"Slice {slice_id} has only {len(slice_neighbor_pool_local)} high quality cells, "
                    f"which is less than required k={max(k_central, k_adjacent)}. "
                    # f"Some neighbors will be invalid (-1)."
                )

    selection_mode = (
        CrossSliceSelectionMode(cross_slice_selection_mode)
        if n_adjacent_slices > 0
        else CrossSliceSelectionMode.ORDINAL
    )

    # Build a mapping of slice_id -> list of adjacent slice_ids to search.
    # The fixed number of slots keeps downstream array shapes unchanged. Physical
    # selection pads missing slots instead of substituting a more distant plane.
    slice_adjacent_mapping = {}
    min_slice_id = min(unique_slice_ids)
    max_slice_id = max(unique_slice_ids)

    slice_z_positions = None
    if selection_mode == CrossSliceSelectionMode.PHYSICAL_WINDOW:
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(
                "physical_window cross-section selection requires a spatial key "
                "with exactly three coordinate columns [X, Y, Z]"
            )
        if (
            cross_slice_max_distance is None
            or not np.isfinite(cross_slice_max_distance)
            or cross_slice_max_distance <= 0
        ):
            raise ValueError(
                "cross_slice_max_distance must be positive for physical_window selection"
            )
        if not np.isfinite(cross_slice_z_scale) or cross_slice_z_scale <= 0:
            raise ValueError("cross_slice_z_scale must be positive for physical_window selection")

        slice_z_positions = {
            slice_id: float(np.median(coords[slice_ids == slice_id, 2]) * cross_slice_z_scale)
            for slice_id in unique_slice_ids
        }
        if not np.isfinite(list(slice_z_positions.values())).all():
            raise ValueError("Non-finite physical z position detected")

    for slice_id in unique_slice_ids:
        target_count = 2 * n_adjacent_slices
        if selection_mode == CrossSliceSelectionMode.PHYSICAL_WINDOW:
            if slice_z_positions is None:
                raise RuntimeError("Physical z positions were not initialized")
            focal_z = slice_z_positions[slice_id]
            adjacent_slices = []
            for candidate_slice in unique_slice_ids:
                if candidate_slice == slice_id or candidate_slice not in slice_kdtrees:
                    continue
                delta = slice_z_positions[candidate_slice] - focal_z
                distance = abs(delta)
                if distance <= cross_slice_max_distance + 1e-9:
                    adjacent_slices.append((candidate_slice, distance, -1 if delta < 0 else 1))
            adjacent_slices.sort(key=lambda item: (item[1], item[2], item[0]))
            adjacent_slices = adjacent_slices[:target_count]
        else:
            adjacent_slices = []

            # Collect slices in both directions up to n_adjacent_slices.
            for offset in range(1, n_adjacent_slices + 1):
                neg_slice = slice_id - offset
                pos_slice = slice_id + offset
                if neg_slice in slice_kdtrees:
                    adjacent_slices.append((neg_slice, offset, -1))
                if pos_slice in slice_kdtrees:
                    adjacent_slices.append((pos_slice, offset, 1))

            # Preserve legacy boundary compensation for ordinal mode only.
            if len(adjacent_slices) < target_count:
                extra_offset = n_adjacent_slices + 1
                while len(adjacent_slices) < target_count and extra_offset <= max(
                    max_slice_id - min_slice_id, 10
                ):
                    neg_slice = slice_id - extra_offset
                    pos_slice = slice_id + extra_offset

                    if neg_slice >= min_slice_id and neg_slice in slice_kdtrees:
                        if not any(s[0] == neg_slice for s in adjacent_slices):
                            adjacent_slices.append((neg_slice, extra_offset, -1))
                            if len(adjacent_slices) >= target_count:
                                break

                    if pos_slice <= max_slice_id and pos_slice in slice_kdtrees:
                        if not any(s[0] == pos_slice for s in adjacent_slices):
                            adjacent_slices.append((pos_slice, extra_offset, 1))
                            if len(adjacent_slices) >= target_count:
                                break

                    extra_offset += 1

            adjacent_slices.sort(key=lambda item: (item[1], item[2], item[0]))

        slice_adjacent_mapping[slice_id] = adjacent_slices

        if len(adjacent_slices) < target_count:
            logger.warning(
                f"Slice {slice_id} only has {len(adjacent_slices)} adjacent slices available "
                f"(target: {target_count}). Some neighbor slots will remain empty."
            )

    # Log the adjacent slice mapping for verification
    for slice_id in sorted(slice_adjacent_mapping.keys()):
        adj_slice_ids = [s[0] for s in slice_adjacent_mapping[slice_id]]
        logger.debug(f"Slice {slice_id} will search in adjacent slices: {adj_slice_ids}")

    # Reuse the same compact tiles for many queries and many neighboring
    # sections. Small searches cannot amortize a new Numba specialization.
    tiles = {}
    if (
        coords.shape[1] == 3
        and n_adjacent_slices
        and 64 <= k_adjacent <= 512
        and n_query_cells * total_neighbors_per_cell >= _TILE_MIN_CANDIDATES
    ):
        for sid, (tree, _) in slice_kdtrees.items():
            if k_adjacent <= tree.n <= 65_536 and not has_frequent_ties(tree, k_adjacent):
                tiles[sid] = SpatialTiles.from_tree(tree)

    def query_rows(candidates, start, stop, groups):
        """Fill a disjoint row view; trees and section choices remain global."""
        tree_threads = 1 if groups > 1 else cpu_limit
        block_coords = query_cell_coords[start:stop]
        tile_limit = 0
        if tiles:
            width = max(k_adjacent, k_central if 64 <= k_central <= 512 else 0)
            tile_limit = _TILE_QUERY_BYTES // (16 * groups * width)
        for slice_id, (tree, pool) in slice_kdtrees.items():
            rows = slice_to_query_cell_indices[slice_id]
            left, right = np.searchsorted(rows, [start, stop])
            if left == right:
                continue
            # CPU output blocks can be larger than the query workspace.
            # Batch only the queries so the neighbor slots and output block
            # boundaries seen by the downstream selector stay unchanged.
            group_size = tile_limit if tile_limit >= 128 else right - left
            for lo in range(left, right, group_size):
                local_rows = rows[lo : min(lo + group_size, right)] - start
                queries = None
                if tile_limit >= 128 and len(local_rows) >= 128:
                    queries = QueryGroups.from_points(block_coords[local_rows])
                _query_spatial_tree(
                    tree,
                    pool,
                    block_coords,
                    candidates,
                    local_rows,
                    0,
                    k_central,
                    tree_threads,
                    query_groups=groups,
                    tiles=tiles.get(slice_id),
                    queries=queries,
                )
                for slot, (adjacent_id, _, _) in enumerate(slice_adjacent_mapping[slice_id]):
                    adjacent_tree, adjacent_pool = slice_kdtrees[adjacent_id]
                    _query_spatial_tree(
                        adjacent_tree,
                        adjacent_pool,
                        block_coords,
                        candidates,
                        local_rows,
                        k_central + slot * k_adjacent,
                        k_adjacent,
                        tree_threads,
                        query_groups=groups,
                        tiles=tiles.get(adjacent_id),
                        queries=queries,
                    )

    # Preserve each tree's requested k and tie ordering. For a wide 3D panel
    # reuse a bounded set of threads across section pairs instead of creating
    # a new SciPy worker team for every small query. Never nest the two pools.
    for start in starts:
        stop = min(start + rows_per_block, n_query_cells)
        candidates = np.full((stop - start, total_neighbors_per_cell), -1, dtype=np.int32)
        workers = min(8, cpu_limit, max(1, (stop - start) // 512))
        if workers == 1 or not n_adjacent_slices or candidates.size < 250_000:
            query_rows(candidates, start, stop, 1)
        else:
            bounds = np.linspace(start, stop, workers + 1, dtype=int)
            with ThreadPoolExecutor(workers, thread_name_prefix="gsmap-tree") as executor:
                jobs = [
                    executor.submit(
                        query_rows, candidates[lo - start : hi - start], lo, hi, workers
                    )
                    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
                ]
                for job in jobs:
                    job.result()
        yield start, candidates, neighbor_pool_per_slice
        del candidates


@partial(jit, static_argnums=(5, 6, 8))
def _find_homogeneous_spot_dual_embedding_batch_jit(
    emb_niche_batch_norm: jnp.ndarray,  # (batch_size, d1)
    emb_indv_batch_norm: jnp.ndarray,  # (batch_size, d2)
    spatial_neighbors: jnp.ndarray,  # (batch_size, k1)
    all_emb_niche_norm: jnp.ndarray,  # (n_all, d1)
    all_emb_indv_norm: jnp.ndarray,  # (n_all, d2)
    homogeneous_neighbors: int,
    cell_embedding_similarity_threshold: float = 0.0,
    spatial_domain_similarity_threshold: float = 0.5,
    hard_niche_filter: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Find homogeneous neighbors with soft-priority or historical hard filtering.

    Only valid candidates with positive thresholded cell similarity are ranked.
    Slots without an eligible candidate have index -1 and zero similarities.

    Returns:
        homogeneous_neighbors_array: Indices of selected neighbors (batch, homogeneous_neighbors)
        selected_cell_sims: Cell similarity scores for selected neighbors (batch, homogeneous_neighbors)
        selected_niche_sims: Niche/Spatial similarity scores for selected neighbors (batch, homogeneous_neighbors)
    """
    batch_size = emb_indv_batch_norm.shape[0]

    # Step 1: Extract spatial neighbors' embeddings
    # Handle padding: map -1 to 0 temporarily for extraction
    safe_neighbors = jnp.where(spatial_neighbors >= 0, spatial_neighbors, 0)
    spatial_emb_indv_norm = all_emb_indv_norm[safe_neighbors]
    spatial_emb_niche_norm = all_emb_niche_norm[safe_neighbors]

    # Step 2: Compute Similarities
    # 2a. Cell Similarity
    raw_cell_sims = jnp.einsum("bd,bkd->bk", emb_indv_batch_norm, spatial_emb_indv_norm)
    # Apply cell threshold: values below threshold become 0.0
    cell_sims = jnp.where(raw_cell_sims >= cell_embedding_similarity_threshold, raw_cell_sims, 0.0)

    # High-quality and annotation restrictions are already applied to the spatial
    # candidate pool. Enforce positive weight before niche prioritization: a
    # zero-weight niche match must not displace a usable soft-priority fallback.
    eligible_neighbor_mask = (spatial_neighbors >= 0) & (cell_sims > 0)

    # 2b. Niche (Spatial) Similarity
    niche_sims = jnp.einsum("bd,bkd->bk", emb_niche_batch_norm, spatial_emb_niche_norm)

    # Step 3: Compute the ranking score. The default soft-priority rule ranks
    # niche-passing candidates first and then fills remaining slots. The
    # historical rule ranks non-passing candidates at zero and, critically,
    # gives any selected fallback slot zero marker-score weight.
    BONUS = 2.0
    pass_spatial_mask = niche_sims >= spatial_domain_similarity_threshold
    if hard_niche_filter:
        ranking_score = jnp.where(pass_spatial_mask, cell_sims, 0.0)
    else:
        ranking_score = cell_sims + jnp.where(pass_spatial_mask, BONUS, 0.0)

    # Step 4: Rank only eligible neighbors; padding and zero-weight candidates
    # must sort after every eligible candidate, regardless of niche similarity.
    ranking_score = jnp.where(eligible_neighbor_mask, ranking_score, -jnp.inf)

    # Step 5: Sort and Select
    # XLA CPU has a much faster float32 top-k. Widen *after* rounding
    # the scores, so ties, weights and the embedding storage stay unchanged.
    if ranking_score.dtype == jnp.float16 and jax.default_backend() == "cpu":
        ranking_score = ranking_score.astype(jnp.float32)
    # top_k resolves ties by lower candidate index, matching stable argsort.
    _, top_homo_idx = lax.top_k(ranking_score, min(homogeneous_neighbors, ranking_score.shape[1]))
    batch_idx = jnp.arange(batch_size)[:, None]

    # Gather the results
    homogeneous_neighbors_array = spatial_neighbors[batch_idx, top_homo_idx]
    selected_cell_sims = cell_sims[batch_idx, top_homo_idx]
    selected_niche_sims = niche_sims[batch_idx, top_homo_idx]

    if hard_niche_filter:
        selected_cell_sims = jnp.where(
            selected_niche_sims >= spatial_domain_similarity_threshold,
            selected_cell_sims,
            0.0,
        )

    # Step 6: Keep the fixed-size output, but represent exhausted/ineligible
    # slots explicitly as missing. Downstream rank reads handle -1 with weight 0.
    final_valid_mask = eligible_neighbor_mask[batch_idx, top_homo_idx]
    homogeneous_neighbors_array = jnp.where(final_valid_mask, homogeneous_neighbors_array, -1)
    selected_cell_sims = jnp.where(final_valid_mask, selected_cell_sims, 0.0)
    selected_niche_sims = jnp.where(final_valid_mask, selected_niche_sims, 0.0)

    return homogeneous_neighbors_array, selected_cell_sims, selected_niche_sims


def _neighbor_matrices(n_rows: int, width: int, cell_dtype, niche_dtype):
    """Allocate neighbor indices, cell similarities and niche similarities."""
    return tuple(np.empty((n_rows, width), dtype) for dtype in (np.int32, cell_dtype, niche_dtype))


def _find_homogeneous_3d_memory_efficient(
    emb_niche_masked_jax: np.ndarray,
    emb_indv_masked_jax: np.ndarray,
    spatial_neighbors: np.ndarray,
    all_emb_niche_norm_jax: jnp.ndarray,
    all_emb_indv_norm_jax: jnp.ndarray,
    num_homogeneous_per_slice: int,
    k_central: int,
    k_adjacent: int,
    n_adjacent_slices: int,
    cell_embedding_similarity_threshold: float,
    spatial_domain_similarity_threshold: float,
    hard_niche_filter: bool,
    find_homogeneous_batch_size: int,
    output: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stream candidate batches for per-section or global selection.
    The global case uses a single slot spanning all candidates.

    Args:
        emb_niche_masked_jax: Host niche embeddings for masked cells, or a constant column
        emb_indv_masked_jax: Host individual embeddings for masked cells
        spatial_neighbors: Spatial neighbors array with structure [central | adj1 | adj2 | ...] (numpy array)
        all_emb_niche_norm_jax: All normalized niche embeddings (JAX array, float16, always exists, may be dummy ones)
        all_emb_indv_norm_jax: All normalized individual embeddings (JAX array, float16)
        num_homogeneous_per_slice: Number of neighbors to select per slice
        k_central: Number of neighbors in central slice
        k_adjacent: Number of neighbors per adjacent slice
        n_adjacent_slices: Number of adjacent slices above and below
        cell_embedding_similarity_threshold: Minimum similarity threshold for cell embedding
        spatial_domain_similarity_threshold: Minimum similarity threshold for spatial domain embedding
        hard_niche_filter: Give candidates below the niche threshold zero weight.
        find_homogeneous_batch_size: Batch size for processing
        output: Matrices to fill; allocated when omitted

    Returns:
        homogeneous_neighbors: Selected neighbors
        homogeneous_cell_sims: Cell similarity scores for selected neighbors
        homogeneous_niche_sims: Niche/Spatial similarity scores for selected neighbors
    """
    n_rows = spatial_neighbors.shape[0]
    batch_size = find_homogeneous_batch_size
    total_slices = 1 + 2 * n_adjacent_slices
    if output is None:
        output = _neighbor_matrices(
            n_rows,
            total_slices * num_homogeneous_per_slice,
            all_emb_indv_norm_jax.dtype,
            all_emb_niche_norm_jax.dtype,
        )

    # Keep the large candidate matrix on the host. Each row is independent;
    # repeating a tail row avoids compiling a new kernel for each cell type.
    # Only the real prefix is ever written to the output.
    def batch(values, start, stop):
        data = values[start:stop]
        if stop - start == batch_size:
            return data
        return np.pad(data, ((0, batch_size - (stop - start)), (0, 0)), mode="edge")

    # The central pool has a different width. On GPU, combine equal-width
    # adjacent pools in one launch, still selecting top-k separately for each
    # (cell, section) pair. Limit estimated gathered embedding bytes to 64 MiB.
    slots_per_call = 1
    workers = 1
    if total_slices > 2 and k_adjacent:
        bytes_per_candidate = (
            all_emb_indv_norm_jax.shape[1] * all_emb_indv_norm_jax.dtype.itemsize
            + all_emb_niche_norm_jax.shape[1] * all_emb_niche_norm_jax.dtype.itemsize
        )
        if jax.default_backend() == "gpu":
            slots_per_call = max(
                1, (64 << 20) // max(1, batch_size * k_adjacent * bytes_per_candidate)
            )
        elif jax.default_backend() == "cpu" and spatial_neighbors.size >= 250_000:
            # Each CPU top-k job writes a disjoint range of output columns.
            # Cap concurrent gathers, including the usually wider central pool.
            batch_bytes = batch_size * max(k_central, k_adjacent) * bytes_per_candidate
            workers = min(
                8, total_slices, available_cpu_count(), max(1, (64 << 20) // max(1, batch_bytes))
            )

    def select_slot(slot):
        count = 1 if slot == 0 else min(slots_per_call, total_slices - slot)
        lo = 0 if slot == 0 else k_central + (slot - 1) * k_adjacent
        hi = k_central + (slot + count - 1) * k_adjacent
        candidates = spatial_neighbors[:, lo:hi]
        columns = slice(
            slot * num_homogeneous_per_slice, (slot + count) * num_homogeneous_per_slice
        )
        for start in track(
            range(0, n_rows, batch_size),
            description=f"Finding homogeneous neighbors ({slot + 1}/{total_slices})",
            transient=True,
            disable=workers > 1 or not is_interactive_output(),
        ):
            stop = min(start + batch_size, n_rows)
            niche = batch(emb_niche_masked_jax, start, stop)
            cell = batch(emb_indv_masked_jax, start, stop)
            neighbors = batch(candidates, start, stop)
            if count > 1:
                niche = np.repeat(niche, count, axis=0)
                cell = np.repeat(cell, count, axis=0)
                neighbors = neighbors.reshape(batch_size * count, k_adjacent)
            results = _find_homogeneous_spot_dual_embedding_batch_jit(
                niche,
                cell,
                neighbors,
                all_emb_niche_norm_jax,
                all_emb_indv_norm_jax,
                num_homogeneous_per_slice,
                cell_embedding_similarity_threshold,
                spatial_domain_similarity_threshold,
                hard_niche_filter,
            )
            for dest, values in zip(output, results, strict=True):
                dest[start:stop, columns] = np.asarray(values).reshape(batch_size, -1)[
                    : stop - start
                ]

    slots = (0, *range(1, total_slices, slots_per_call))
    if workers == 1:
        for slot in slots:
            select_slot(slot)
    else:
        with ThreadPoolExecutor(workers, thread_name_prefix="gsmap-neighbors") as pool:
            for _ in track(
                pool.map(select_slot, slots),
                total=len(slots),
                description="Selecting homogeneous neighbors",
                transient=True,
                disable=not is_interactive_output(),
            ):
                pass
    return output


def build_scrna_connectivity(
    emb_cell: np.ndarray,
    cell_mask: np.ndarray | None = None,
    n_neighbors: int = 21,
    metric: str = "euclidean",
) -> tuple[np.ndarray, np.ndarray, None]:
    """
    Build connectivity for scRNA-seq data using KNN on cell embeddings.

    Args:
        emb_cell: Cell embeddings (n_cells, d)
        cell_mask: Boolean mask for cells to process
        n_neighbors: Number of nearest neighbors
        metric: Distance metric for KNN

    Returns:
        neighbor_indices: (n_masked, n_neighbors) array of neighbor indices
        neighbor_weights: (n_masked, n_neighbors) array of weights from KNN graph
        niche_sims: None (scRNA-seq has no niche embedding)
    """
    n_cells = len(emb_cell)
    if cell_mask is None:
        cell_mask = np.ones(n_cells, dtype=bool)

    cell_indices = np.where(cell_mask)[0]
    n_masked = len(cell_indices)

    logger.info(f"Building scRNA-seq connectivity using KNN with k={n_neighbors}")

    # Create temporary AnnData for using scanpy's neighbors function
    adata_temp = ad.AnnData(X=emb_cell[cell_mask])
    adata_temp.obsm["X_emb"] = emb_cell[cell_mask]

    # Compute neighbors using scanpy
    sc.pp.neighbors(
        adata_temp, n_neighbors=n_neighbors, use_rep="X_emb", metric=metric, method="umap"
    )

    # Extract connectivity matrix
    connectivities = adata_temp.obsp["connectivities"].tocsr()

    # Convert to dense format for consistency with spatial methods
    # Check the actual max cell index value to determine dtype
    max_cell_idx = cell_indices.max() if len(cell_indices) > 0 else 0
    idx_dtype = np.int16 if max_cell_idx < 32768 else np.int32
    neighbor_indices = np.zeros((n_masked, n_neighbors), dtype=idx_dtype)
    neighbor_weights = np.zeros((n_masked, n_neighbors), dtype=np.float16)

    for i in range(n_masked):
        row = connectivities.getrow(i)
        neighbors = row.indices
        weights = row.data

        # Sort by weight (descending)
        sorted_idx = np.argsort(-weights)[:n_neighbors]

        if len(sorted_idx) < n_neighbors:
            # Pad with self-index if needed
            n_found = len(sorted_idx)
            neighbor_indices[i, :n_found] = cell_indices[neighbors[sorted_idx]]
            neighbor_indices[i, n_found:] = cell_indices[i]
            neighbor_weights[i, :n_found] = weights[sorted_idx]
            neighbor_weights[i, n_found:] = 0.0
        else:
            neighbor_indices[i] = cell_indices[neighbors[sorted_idx]]
            neighbor_weights[i] = weights[sorted_idx]

    # Normalize weights to sum to 1
    weight_sums = neighbor_weights.sum(axis=1, keepdims=True)
    weight_sums = np.where(weight_sums > 0, weight_sums, 1.0)
    neighbor_weights = neighbor_weights / weight_sums

    logger.info(f"scRNA-seq connectivity built: {n_masked} cells × {n_neighbors} neighbors")

    return neighbor_indices, neighbor_weights, None


class ConnectivityMatrixBuilder:
    """Build connectivity matrix using JAX-accelerated computation with GPU memory optimization"""

    def __init__(self, config: LatentToGeneConfig):
        """
        Initialize with configuration

        Args:
            config: LatentToGeneConfig object
        """
        self.config = config
        self.find_homogeneous_batch_size = config.find_homogeneous_batch_size
        self.dataset_type = config.dataset_type

    def build_connectivity_matrix(
        self,
        coords: np.ndarray | None = None,
        emb_niche: np.ndarray = None,
        emb_indv: np.ndarray | None = None,
        cell_mask: np.ndarray | None = None,
        high_quality_mask: np.ndarray = None,
        slice_ids: np.ndarray | None = None,
        k_central: int | None = None,
        k_adjacent: int | None = None,
        n_adjacent_slices: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """
        Build connectivity matrix for a group of cells based on dataset type.

        For scRNA-seq: Uses KNN on cell embeddings (emb_indv)
        For spatial2D: Uses spatial anchors and homogeneous neighbors
        For spatial3D: Uses slice-aware spatial anchors and homogeneous neighbors

        Args:
            coords: Spatial coordinates (n_cells, 2) - required for spatial datasets
            emb_niche: Niche embeddings (n_cells, d1) - always provided (may be dummy ones for scRNA-seq)
            emb_indv: Cell identity embeddings (n_cells, d2) - required for all datasets
            cell_mask: Boolean mask for cells to process
            high_quality_mask: Boolean mask for high quality cells (used for neighbor search in spatial data)
            slice_ids: Optional slice/z-coordinate indices (n_cells,) for spatial3D
            k_central: Number of neighbors on central slice (defaults to config settings)
            k_adjacent: Number of neighbors on adjacent slices for spatial3D
            n_adjacent_slices: Number of slices to search above/below for spatial3D

        Returns:
            Tuple of (neighbor_indices, cell_sims, niche_sims) arrays.
            niche_sims is None for scRNA-seq datasets.
        """
        # Check dataset type and call appropriate method
        if self.dataset_type == DatasetType.SCRNA_SEQ:
            logger.info("Building connectivity for scRNA-seq dataset")
            if emb_indv is None:
                raise ValueError("emb_indv (cell embeddings) required for scRNA-seq dataset")

            return build_scrna_connectivity(
                emb_cell=emb_indv,
                cell_mask=cell_mask,
                n_neighbors=self.config.homogeneous_neighbors,
                metric="euclidean",
            )

        elif self.dataset_type in ["spatial2D", "spatial3D"]:
            logger.info(f"Building connectivity for {self.dataset_type} dataset")

            # Validate required inputs for spatial datasets
            if coords is None or emb_indv is None:
                raise ValueError("coords and emb_indv required for spatial datasets")

            from gsMap.config.spatial import spatial_coordinates

            coords = spatial_coordinates(coords, self.dataset_type, n_obs=len(emb_indv))

            # Use config defaults if not provided
            if k_central is None:
                k_central = self.config.spatial_neighbors
            if k_adjacent is None:
                k_adjacent = self.config.adjacent_slice_spatial_neighbors
            if n_adjacent_slices is None:
                if self.dataset_type == DatasetType.SPATIAL_2D:
                    n_adjacent_slices = 0
                else:  # spatial3D
                    n_adjacent_slices = self.config.n_adjacent_slices

            # For spatial2D, ensure no cross-slice search (but can still have slice_ids)
            if self.dataset_type == DatasetType.SPATIAL_2D:
                n_adjacent_slices = 0  # No cross-slice search, but keep slice_ids if provided

            return self._build_spatial_connectivity(
                coords=coords,
                emb_niche=emb_niche,
                emb_indv=emb_indv,
                cell_mask=cell_mask,
                high_quality_mask=high_quality_mask,
                slice_ids=slice_ids,
                k_central=k_central,
                k_adjacent=k_adjacent,
                n_adjacent_slices=n_adjacent_slices,
                cross_slice_selection_mode=self.config.cross_slice_selection_mode,
                cross_slice_max_distance=self.config.cross_slice_max_distance,
                cross_slice_z_scale=self.config.cross_slice_z_scale,
            )

        else:
            raise ValueError(f"Unknown dataset type: {self.dataset_type}")

    def _build_spatial_connectivity(
        self,
        coords: np.ndarray,
        emb_indv: np.ndarray,
        emb_niche: np.ndarray = None,
        cell_mask: np.ndarray | None = None,
        high_quality_mask: np.ndarray = None,
        slice_ids: np.ndarray | None = None,
        k_central: int = 101,
        k_adjacent: int = 50,
        n_adjacent_slices: int = 2,
        cross_slice_selection_mode: CrossSliceSelectionMode | str = (
            CrossSliceSelectionMode.ORDINAL
        ),
        cross_slice_max_distance: float | None = None,
        cross_slice_z_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Internal method for building spatial connectivity matrix.

        Args:
            coords: Spatial coordinates in XY (2D) or XYZ (3D) column order.
            emb_niche: Niche embeddings (n_cells, d1) - always provided (may be dummy ones)
            emb_indv: Cell identity embeddings (n_cells, d2)
            cell_mask: Boolean mask for cells to process
            high_quality_mask: Boolean mask for high quality cells (used for neighbor search)
            slice_ids: Optional slice/z-coordinate indices (n_cells,) for 3D data
            k_central: Number of neighbors on central slice
            k_adjacent: Number of neighbors on adjacent slices for 3D data
            n_adjacent_slices: Number of slices to search above/below for 3D data
            cross_slice_selection_mode: Ordinal or physical-window section selection.
            cross_slice_max_distance: Physical Z-distance cutoff using the third column.
            cross_slice_z_scale: Physical units per registered z unit.

        Returns:
            Tuple of (neighbor_indices, cell_sims, niche_sims) arrays
        """

        n_cells = len(coords)
        if cell_mask is None:
            cell_mask = np.ones(n_cells, dtype=bool)

        cell_indices = np.where(cell_mask)[0]
        logger.info(
            f"Selecting homogeneous neighbors in blocks (batch size: {self.find_homogeneous_batch_size})..."
        )
        # The full embeddings are the same for every cell type: upload them once.
        cache_key = (id(emb_niche), emb_niche.shape, id(emb_indv), emb_indv.shape)
        cached = getattr(self, "_embedding_cache", None)
        if cached is not None and cached[0] == cache_key:
            all_emb_niche_norm_jax, all_emb_indv_norm_jax = cached[1], cached[2]
        else:
            # On CPU, JAX uses an aligned host matrix directly.
            all_emb_niche_norm_jax = jnp.asarray(emb_niche, dtype=jnp.float16)
            all_emb_indv_norm_jax = jnp.asarray(emb_indv, dtype=jnp.float16)
            # Keep the source arrays referenced so their ids cannot be reused.
            self._embedding_cache = (
                cache_key,
                all_emb_niche_norm_jax,
                all_emb_indv_norm_jax,
                emb_niche,
                emb_indv,
            )

        # Fixed-width per-section pools and global selection share one batched
        # kernel. For global selection the complete candidate set is one pool.
        per_slice = self.config.fix_cross_slice_homogenous_neighbors
        # Share the candidate budget between the active and look-ahead
        # blocks. CPU selection already uses the available search threads.
        width = k_central + 2 * n_adjacent_slices * k_adjacent
        prefetch = (
            slice_ids is not None
            and n_adjacent_slices > 0
            and len(cell_indices) * width * 4 > _CANDIDATE_BYTES
            and available_cpu_count() >= 4
            and jax.default_backend() == "gpu"
        )
        blocks = _spatial_neighbor_blocks(
            coords,
            slice_ids,
            cell_mask,
            high_quality_mask,
            k_central,
            k_adjacent,
            n_adjacent_slices,
            cross_slice_selection_mode,
            cross_slice_max_distance,
            cross_slice_z_scale,
            max_bytes=_CANDIDATE_BYTES // 2 if prefetch else _CANDIDATE_BYTES,
            reserve_dispatch=prefetch,
        )
        if prefetch:
            blocks = _prefetch_spatial_blocks(blocks)
        output = _neighbor_matrices(
            len(cell_indices),
            self.config.total_homogeneous_neighbor_per_cell
            if not per_slice
            else (1 + 2 * n_adjacent_slices) * self.config.homogeneous_neighbors,
            all_emb_indv_norm_jax.dtype,
            all_emb_niche_norm_jax.dtype,
        )
        with closing(blocks):
            for start, spatial_neighbors, _ in blocks:
                stop = start + len(spatial_neighbors)
                rows = cell_indices[start:stop]
                _find_homogeneous_3d_memory_efficient(
                    emb_niche_masked_jax=np.asarray(emb_niche[rows], dtype=np.float16),
                    emb_indv_masked_jax=np.asarray(emb_indv[rows], dtype=np.float16),
                    spatial_neighbors=spatial_neighbors,
                    all_emb_niche_norm_jax=all_emb_niche_norm_jax,
                    all_emb_indv_norm_jax=all_emb_indv_norm_jax,
                    num_homogeneous_per_slice=(
                        self.config.homogeneous_neighbors
                        if per_slice
                        else self.config.total_homogeneous_neighbor_per_cell
                    ),
                    k_central=k_central if per_slice else spatial_neighbors.shape[1],
                    k_adjacent=k_adjacent if per_slice else 0,
                    n_adjacent_slices=n_adjacent_slices if per_slice else 0,
                    cell_embedding_similarity_threshold=self.config.cell_embedding_similarity_threshold,
                    spatial_domain_similarity_threshold=self.config.spatial_domain_similarity_threshold,
                    hard_niche_filter=(
                        self.config.homogeneous_selection_mode
                        == HomogeneousSelectionMode.HARD_NICHE_FILTER
                    ),
                    find_homogeneous_batch_size=self.find_homogeneous_batch_size,
                    output=tuple(matrix[start:stop] for matrix in output),
                )
                del spatial_neighbors
        return output
