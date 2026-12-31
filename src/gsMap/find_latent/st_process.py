import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from anndata import AnnData
from rich.progress import BarColumn, Progress, TaskProgressColumn, TimeRemainingColumn
from sklearn.preprocessing import LabelEncoder

from gsMap.config import FindLatentRepresentationsConfig
from gsMap.utils.csr_rows import select_columns, stack_rows

from .gnn.gcn import (
    GCN,
    SpatialGraph,
    build_graph_for_mode,
    order_sections_by_median_coordinate,
    sectionwise_2d_slice_labels,
)
from .gnn.propagation import iter_propagated_blocks, spatial_processing_order
from .hvg import CountBlock, pearson_residual_variances
from .section_data import SOURCE_NAME, SOURCE_ROW, section_source

logger = logging.getLogger(__name__)

_SOURCE_OBS_INDEX_KEY = SOURCE_ROW
SOURCE_OBS_NAME = SOURCE_NAME
_FULL_SOURCE_GRAPH_SAMPLED_FOCAL = "full_source_graph_sampled_focal"
_TRAINING_ROWS_GRAPH_CONTEXT = "training_rows"
_INFERENCE_BATCH_ROWS = 512


def _dense_float32(matrix: Any) -> np.ndarray:
    """Materialize one already-bounded expression block as float32."""

    if sp.issparse(matrix):
        return matrix.astype(np.float32, copy=False).toarray()
    return np.asarray(matrix, dtype=np.float32)


@dataclass(frozen=True)
class SectionInferenceChunk:
    """A focal block and the graph context required for exact propagation."""

    focal_global_indices: np.ndarray
    context_global_indices: np.ndarray
    focal_local_indices: np.ndarray


class OrderedSectionGraphData:
    """Graph inputs of an ordered one-H5AD-per-slice collection.

    Coordinates are held for every spot. Expression is loaded per section and
    kept only while a neighboring focal chunk needs it.
    """

    def __init__(self, sample_h5ad_dict: Mapping[str, str | Path], hvg: list[str], params):
        if not sample_h5ad_dict:
            raise ValueError("At least one H5AD slice file is required")
        self.params = params
        self.hvg = hvg
        self.sample_names = tuple(map(str, sample_h5ad_dict))
        self.sample_paths = tuple(map(Path, sample_h5ad_dict.values()))
        coordinates = []
        for name, path in zip(self.sample_names, self.sample_paths, strict=True):
            source = section_source(path, params)
            coords = source.coordinates()
            if coords.ndim != 2 or coords.shape[1] != 3:
                raise ValueError(
                    "section_aware_3d requires one XYZ H5AD per slice; "
                    f"sample {name!r} has coordinate shape {coords.shape}"
                )
            coordinates.append(np.asarray(coords, dtype=np.float64))
        sizes = [len(coords) for coords in coordinates]
        self.coords = np.concatenate(coordinates)
        self.section_labels = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        self.stable_ids = np.arange(len(self.coords), dtype=np.int64)
        self.offsets = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
        self._expression: dict[int, sp.csr_matrix] = {}

    def _context_expression(self, sections, needed) -> sp.csr_matrix:
        """Stack HVG expression of ``sections``; only ``needed`` ones hold values."""
        for section in set(self._expression) - set(needed):
            del self._expression[section]
        for section in needed:
            if section not in self._expression:
                source = section_source(self.sample_paths[section], self.params)
                self._expression[section] = source.load(genes=self.hvg).X.astype(np.float32)
        sizes = np.diff(self.offsets)
        return sp.vstack(
            [
                self._expression[section]
                if section in self._expression
                else sp.csr_matrix((sizes[section], len(self.hvg)), dtype=np.float32)
                for section in sections
            ],
            format="csr",
        )

    def propagate(self, wanted: np.ndarray | None = None):
        """Yield ``(global rows, propagated blocks)`` for each focal chunk.

        Chunks hold complete sections plus enough neighboring sections for exact
        propagation. ``wanted`` optionally masks the global rows to produce.
        """
        depth = self.params.K
        chunks = iter_section_inference_chunks(
            self.coords,
            self.section_labels,
            graph_mode="section_aware_3d",
            target_focal_spots=self.params.inference_chunk_size,
            propagation_depth=depth,
            section_order=np.arange(len(self.sample_names), dtype=np.int32),
        )
        for chunk_number, chunk in enumerate(chunks, start=1):
            focal = chunk.focal_local_indices
            if wanted is not None:
                focal = focal[wanted[chunk.focal_global_indices]]
            if not focal.size:
                continue
            context = chunk.context_global_indices
            sections = np.unique(self.section_labels[context]).tolist()
            coords, graph = _spatial_graph(
                self.coords[context],
                self.stable_ids[context],
                self.params,
                section_labels=self.section_labels[context],
                section_order=np.asarray(sections),
            )
            logger.info(
                "Graph chunk %d: %d focal spots, %d context spots, %d directed edges",
                chunk_number,
                focal.size,
                context.size,
                graph.edges.shape[0],
            )
            # Sections beyond K hops only define degrees; their expression is unused.
            focal_sections = self.section_labels[chunk.focal_global_indices[[0, -1]]]
            needed = [
                section
                for section in sections
                if focal_sections[0] - depth <= section <= focal_sections[1] + depth
            ]
            yield (
                context[focal],
                _iter_row_blocks(
                    self._context_expression(sections, needed), coords, graph, depth, focal
                ),
            )


def iter_section_inference_chunks(
    coords: np.ndarray,
    section_labels: np.ndarray,
    graph_mode: str,
    target_focal_spots: int,
    propagation_depth: int,
    section_order: np.ndarray | None = None,
) -> Iterator[SectionInferenceChunk]:
    """Yield complete-section focal chunks with enough context for exact K-hop GCN.

    ``sectionwise_2d`` chunks contain only their focal sections because no edge
    crosses a section boundary. ``section_aware_3d`` chunks include K+2 physical
    sections on either side. K sections cover every possible K-hop path, one
    extra section preserves the full normalized degree of its endpoint, and the
    second extra section preserves the fallback-edge decision of that endpoint's
    outer neighbor.
    """

    coords = np.asarray(coords)
    section_labels = np.asarray(section_labels).astype(str)
    if coords.shape[0] != section_labels.shape[0]:
        raise ValueError("coords and section_labels must contain the same number of spots")
    if target_focal_spots < 1:
        raise ValueError("target_focal_spots must be positive")
    if propagation_depth < 1:
        raise ValueError("propagation_depth must be positive")

    mode = graph_mode.lower()
    if mode == "section_aware_3d":
        if section_order is None:
            ordered_sections = order_sections_by_median_coordinate(coords, section_labels)
        else:
            ordered_sections = np.asarray(section_order).astype(str)
            observed_sections = np.unique(section_labels)
            if ordered_sections.size != observed_sections.size or set(ordered_sections) != set(
                observed_sections
            ):
                raise ValueError("section_order must contain every section label exactly once")
        halo_sections = propagation_depth + 2
    elif mode == "sectionwise_2d":
        ordered_sections = np.unique(section_labels)
        halo_sections = 0
    else:
        raise ValueError(f"Section-aligned inference is not defined for graph_mode={graph_mode!r}")

    section_indices = {
        section: np.flatnonzero(section_labels == section) for section in ordered_sections
    }
    focal_start = 0
    while focal_start < ordered_sections.size:
        focal_stop = focal_start
        focal_size = 0
        while focal_stop < ordered_sections.size:
            next_size = section_indices[ordered_sections[focal_stop]].size
            if focal_size and focal_size + next_size > target_focal_spots:
                break
            focal_size += next_size
            focal_stop += 1
            if focal_size >= target_focal_spots:
                break

        context_start = max(0, focal_start - halo_sections)
        context_stop = min(ordered_sections.size, focal_stop + halo_sections)
        focal_sections = ordered_sections[focal_start:focal_stop]
        context_sections = ordered_sections[context_start:context_stop]
        focal_global = np.sort(
            np.concatenate([section_indices[section] for section in focal_sections])
        )
        context_global = np.sort(
            np.concatenate([section_indices[section] for section in context_sections])
        )
        focal_local = np.searchsorted(context_global, focal_global)
        if not np.array_equal(context_global[focal_local], focal_global):
            raise RuntimeError("Focal spots are not contained in their inference context")
        yield SectionInferenceChunk(focal_global, context_global, focal_local)
        focal_start = focal_stop


def _section_labels_for_graph(adata, params) -> np.ndarray | None:
    """Extract section labels for graph modes that preserve section identity."""

    graph_mode = params.graph_mode.lower()
    if graph_mode == "sectionwise_2d":
        from gsMap.config.spatial import spatial_coordinates

        return sectionwise_2d_slice_labels(
            spatial_coordinates(
                adata.obsm[params.spatial_key], getattr(params, "dataset_type", "spatial2D")
            )
        )
    if graph_mode == "section_aware_3d":
        raise RuntimeError(
            "section_aware_3d slice identity comes from the ordered H5AD file list; "
            "use the ordered multi-file graph path"
        )
    return None


def _spatial_graph(
    coords: np.ndarray,
    stable_ids: np.ndarray,
    params,
    section_labels: np.ndarray | None = None,
    section_order: np.ndarray | None = None,
) -> tuple[np.ndarray, SpatialGraph]:
    """Return the coordinates used for neighbors and the configured graph."""

    from gsMap.config.spatial import spatial_coordinates

    coords = spatial_coordinates(
        coords, getattr(params, "dataset_type", "spatial2D"), n_obs=len(stable_ids)
    )
    if params.graph_mode.lower() == "section_aware_3d" and params.graph_z_scale != 1.0:
        coords = np.array(coords, dtype=np.float64, copy=True)
        coords[:, 2] *= params.graph_z_scale
    if params.graph_mode.lower() == "section_aware_3d" and section_order is None:
        section_order = order_sections_by_median_coordinate(coords, section_labels)

    graph = build_graph_for_mode(
        coords=coords,
        stable_ids=stable_ids,
        mode=params.graph_mode,
        n_neighbors=params.n_neighbors,
        radius=params.graph_radius,
        sigma=params.graph_sigma,
        section_labels=section_labels,
        section_order=section_order,
    )
    return np.asarray(coords), graph


def propagate_spatial_features(
    expression: torch.Tensor,
    coords: np.ndarray,
    stable_ids: np.ndarray,
    params,
    gcov: GCN,
    section_labels: np.ndarray | None = None,
    section_order: np.ndarray | None = None,
    output_indices: np.ndarray | torch.Tensor | None = None,
) -> tuple[torch.Tensor, SpatialGraph]:
    """Construct the configured graph and propagate one expression block."""

    _, graph = _spatial_graph(coords, stable_ids, params, section_labels, section_order)
    if params.graph_mode.lower() == "no_graph":
        propagated = expression.repeat(1, params.K)
    else:
        edge_weight = None
        if graph.weights is not None:
            edge_weight = torch.from_numpy(graph.weights).to(dtype=expression.dtype)
        propagated = gcov(expression, torch.from_numpy(graph.edges.T).long(), edge_weight)
    if output_indices is not None:
        propagated = propagated[torch.as_tensor(output_indices, dtype=torch.long)]
    return propagated, graph


def _iter_row_blocks(expression, coords, graph, depth, rows):
    """Yield ``(positions in rows, expression, propagated features)`` blocks.

    Rows are processed in spatial order to keep few dense rows. The final partial
    model batch keeps its rows because encoder rounding depends on the batch size.
    """
    n_full = len(rows) - len(rows) % _INFERENCE_BATCH_ROWS
    order = np.arange(len(rows))
    if n_full:
        order[:n_full] = spatial_processing_order(coords[rows[:n_full]])
    for selection, focal, propagated in iter_propagated_blocks(
        expression, graph, depth, rows[order], block_rows=8 * _INFERENCE_BATCH_ROWS
    ):
        yield order[selection], focal, propagated


def _propagate_section(section: AnnData, params, rows: np.ndarray):
    """Propagate the HVG expression of one H5AD on its own graph."""
    coords, graph = _spatial_graph(
        np.asarray(section.obsm[params.spatial_key]),
        section.obs_names.to_numpy(),
        params,
        section_labels=_section_labels_for_graph(section, params),
    )
    blocks = _iter_row_blocks(
        section.X.astype(np.float32),
        coords,
        None if params.graph_mode.lower() == "no_graph" else graph,
        params.K,
        rows,
    )
    return blocks, graph.edges.shape[0]


def human_gene_table(var: pd.DataFrame, gene_homolog_dict: dict, species: str | None = None):
    """Return source genes to keep and their annotation indexed by human symbols.

    Genes follow the mapping order; the first gene is kept for repeated symbols.
    """
    genes = [gene for gene in gene_homolog_dict if gene in var.index]
    if len(genes) < 300:
        logger.warning(f"Only {len(genes)} genes found in mapping dictionary.")
    symbols = pd.Index([gene_homolog_dict[gene] for gene in genes])
    first = ~symbols.duplicated()
    if not first.all():
        logger.info(f"Removed {(~first).sum()} duplicate human gene symbols.")
    genes = np.asarray(genes, dtype=object)[first]
    table = var.loc[genes].copy()
    if species:
        table[f"{species}_GENE_SYM"] = genes
    table.index = symbols[first].rename("HUMAN_GENE_SYM")
    return genes, table


def convert_to_human_genes(adata, gene_homolog_dict: dict, species: str = None):
    """
    Convert gene names in adata to human gene symbols using a pre-computed mapping dictionary.

    Args:
        adata: AnnData object to convert
        gene_homolog_dict: Dictionary mapping current gene names to human gene symbols
        species: Optional species name to use for the original gene column in var

    Returns:
        adata: Processed AnnData object with human symbols as var_names
    """
    genes, table = human_gene_table(adata.var, gene_homolog_dict, species)
    adata = adata[:, genes].copy()
    adata.var = table
    return adata


def _section_hvg(blocks: list[CountBlock], var_names, *, is_count_data, n_top_genes, sample_name):
    """Fit on nonempty rows/columns only; retain the original gene universe for merging.

    Zero-library rows cause 0/0 in Pearson residuals. Filtering this private fit
    does not remove cells from training/inference or change graph density.
    A gene unexpressed in one section can still be informative in another.
    ``blocks`` is empty afterwards for continuous data.
    """
    var_names = pd.Index(var_names)
    n_cells = sum(block.indptr.size - 1 for block in blocks)
    blocks[:] = [block.drop_empty_rows() for block in blocks]
    n_fit_cells = sum(block.indptr.size - 1 for block in blocks)
    columns = np.zeros(len(var_names), dtype=bool)
    for block in blocks:
        columns[block.indices] = True
    if n_fit_cells < 2 or not columns.any():
        raise ValueError(
            f"HVG input {sample_name}: fewer than two nonzero cells or no expressed genes"
        )
    # Canonicalize before ranking too: the within-section cutoff may contain ties.
    expressed = np.flatnonzero(columns)
    order = expressed[np.argsort(var_names[expressed].to_numpy(dtype=object), kind="stable")]
    n_top_genes = min(n_top_genes, len(order))
    score = "residual_variances" if is_count_data else "dispersions_norm"
    try:
        if is_count_data:
            fitted = pearson_residual_variances(blocks, order)[order]
            selected = np.argsort(np.argsort(-fitted)) < n_top_genes
        else:
            parts = []
            while blocks:
                parts.append(select_columns(blocks.pop(0).to_csr(), order))
            fit = AnnData(stack_rows(parts))
            sc.pp.highly_variable_genes(
                fit, n_top_genes=n_top_genes, subset=False, flavor="seurat"
            )
            fitted = fit.var[score].to_numpy()
            selected = fit.var["highly_variable"].to_numpy()
    except Exception as error:
        raise ValueError(f"HVG calculation failed for section {sample_name}: {error}") from error
    if not np.isfinite(fitted).all():
        raise ValueError(
            f"HVG section {sample_name}: non-finite {score}; refusing partial results"
        )
    scores = np.zeros(len(var_names))
    scores[order] = fitted
    highly_variable = np.zeros(len(var_names), dtype=bool)
    highly_variable[order] = selected
    result = pd.DataFrame(
        {score: scores, "highly_variable": highly_variable, "expressed": columns},
        index=var_names.copy(),
    )
    audit = {
        "n_cells": n_cells,
        "n_fit_cells": n_fit_cells,
        "n_zero_cells_excluded_from_fit": n_cells - n_fit_cells,
        "n_genes": len(var_names),
        "n_fit_genes": len(order),
    }
    logger.info("HVG fit %s: %s", sample_name, audit)
    return result, audit


def find_common_hvg(
    sample_h5ad_dict, params: FindLatentRepresentationsConfig, *, saved_hvg=None, audit=None
):
    """
    Identifies common highly variable genes (HVGs) across multiple ST datasets and calculates
    the number of cells to sample from each dataset.

    Args:
        sample_h5ad_dict (dict): Dictionary mapping sample names to file paths of ST datasets.
        params (object): Parameter object containing attributes.
    """

    variances_list = []
    cell_number = []
    input_data_types = {}
    section_audits = {}

    logger.info("Finding highly variable genes (HVGs)...")

    with Progress(
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task("Finding HVGs", total=len(sample_h5ad_dict))

        for sample_name, st_file in sample_h5ad_dict.items():
            source = section_source(st_file, params)
            blocks = []
            for block in source.iter_expression():
                if saved_hvg is None:
                    blocks.append(CountBlock.from_csr(block))

            is_count_data, actual_data_layer = source.is_count_data, source.layer
            input_data_types[sample_name] = is_count_data
            cell_number.append(len(source.keep_indices))

            if saved_hvg is None:
                result, section_audit = _section_hvg(
                    blocks,
                    source.var.index,
                    is_count_data=is_count_data,
                    n_top_genes=params.feat_cell,
                    sample_name=sample_name,
                )
                section_audits[sample_name] = {
                    **section_audit,
                    "actual_data_layer": actual_data_layer,
                }
                variances_list.append(result)
            else:
                # A checkpoint defines the input columns; never reselect them at inference.
                variances_list.append(pd.DataFrame(index=source.var.index.copy()))

            progress.update(task, advance=1)

    # Check if we have any valid variance results
    if len(variances_list) == 0:
        raise ValueError(
            "No valid HVG results obtained from any sample. Please check your data and parameters."
        )

    detected_types = set(input_data_types.values())
    if len(detected_types) != 1:
        count_samples = [name for name, value in input_data_types.items() if value]
        continuous_samples = [name for name, value in input_data_types.items() if not value]
        raise ValueError(
            "All input sections must use the same expression data type; "
            f"count sections={count_samples}, continuous sections={continuous_samples}"
        )
    is_count_data = detected_types.pop()

    # Find the common genes across all samples
    common_genes = np.array(
        sorted(set.intersection(*map(set, [st.index.to_list() for st in variances_list])))
    )

    # Error when gene number is too small
    if len(common_genes) < 300:
        raise ValueError(f"Only {len(common_genes)} common genes between all samples.")

    if saved_hvg is None:
        score = "residual_variances" if is_count_data else "dispersions_norm"
        df = pd.concat(variances_list, axis=0)
        df["highly_variable"] = df["highly_variable"].astype(int)
        df = df.groupby(level=0).agg(
            {score: "median", "highly_variable": "sum", "expressed": "sum"}
        )
        df = df.loc[common_genes]
        df = df.loc[df["expressed"] > 0].copy()
        if len(df) < params.feat_cell:
            raise ValueError(
                f"Only {len(df)} expressed common genes for {params.feat_cell} requested HVGs"
            )
        df["highly_variable_nbatches"] = df["highly_variable"]
        df["_gene_id"] = df.index.astype(str)
        df.sort_values(
            ["highly_variable_nbatches", score, "_gene_id"],
            ascending=[False, False, True],
            inplace=True,
        )
        hvg = df.index[: params.feat_cell].tolist()
    else:
        hvg = list(saved_hvg)
        if len(hvg) != params.feat_cell or len(set(hvg)) != len(hvg):
            raise ValueError("Checkpoint HVGs must be unique and match feat_cell")
        missing = sorted(set(hvg) - set(common_genes))
        if missing:
            raise ValueError(f"Checkpoint HVGs missing from input sections: {missing[:10]}")
    if audit is not None:
        audit.update(
            {
                "method": "pearson_residuals" if is_count_data else "seurat",
                "theta": 100 if is_count_data else None,
                "clip": "sqrt(n_fit_cells)" if is_count_data else None,
                "sections": section_audits,
                "reused_checkpoint_hvg": saved_hvg is not None,
            }
        )

    # Find the number of sampling cells for each batch
    total_cell = np.sum(cell_number)
    total_cell_training = np.minimum(total_cell, params.n_cell_training)
    # Allocate at least one focal cell per section without exceeding the total budget.
    if getattr(params, "do_sampling", True) and total_cell_training < len(cell_number):
        raise ValueError("n_cell_training must allow at least one QC-passing cell per section")
    if not getattr(params, "do_sampling", True):
        n_cell_used = list(cell_number)
    else:
        capacity = np.asarray(cell_number) - 1
        remaining = int(total_cell_training) - len(cell_number)
        shares = (
            remaining * capacity / capacity.sum()
            if capacity.sum()
            else np.zeros_like(capacity, dtype=float)
        )
        extra = np.floor(shares).astype(int)
        for index in np.argsort(-(shares - extra), kind="stable")[: remaining - int(extra.sum())]:
            extra[index] += 1
        n_cell_used = (extra + 1).tolist()

    # Only use the common genes that can be transformed to human genes
    if params.species is not None:
        homologs = pd.read_csv(params.homolog_file, sep="\t")
        if homologs.shape[1] < 2:
            raise ValueError(
                "Homologs file must have at least two columns: one for the species and one for the human gene symbol."
            )
        homologs.columns = [params.species, "HUMAN_GENE_SYM"]
        homologs.set_index(params.species, inplace=True)
        common_genes = np.intersect1d(common_genes, homologs.index)
        gene_homolog_dict = dict(
            zip(common_genes, homologs.loc[common_genes].HUMAN_GENE_SYM.values, strict=False)
        )
    else:
        gene_homolog_dict = dict(zip(common_genes, common_genes, strict=False))

    if len(gene_homolog_dict) < 300:
        raise ValueError(
            f"Only {len(gene_homolog_dict)} genes could be mapped to human symbols. Please check the homolog file."
        )

    return hvg, n_cell_used, gene_homolog_dict, is_count_data


def create_subsampled_adata(
    sample_h5ad_dict, n_cell_used, params: FindLatentRepresentationsConfig
):
    """
    Create subsampled adata for each sample with sample-specific stratified sampling,
    add batch and label information, and return concatenated adata.

    Args:
        sample_h5ad_dict (dict): Dictionary mapping sample names to file paths of ST datasets.
        n_cell_used (list): Number of cells to sample from each dataset.
        params (object): Parameter object containing attributes.

    Returns:
        adata: Concatenated adata object with batch and label information in obs.
    """
    subsampled_adatas = []

    logger.info("Creating subsampled adata with stratified sampling...")

    for st_id, (sample_name, st_file) in enumerate(sample_h5ad_dict.items()):
        logger.info(f"Processing {sample_name}...")

        # Choose focal rows from metadata before reading their expression matrix.
        source = section_source(st_file, params)
        adata = AnnData(obs=source.observations(), var=source.var.copy())

        # Filter cells based on annotation if provided
        if params.annotation is not None:
            adata = adata[~adata.obs[params.annotation].isnull()]

        # Perform stratified sampling within this sample
        if params.do_sampling and adata.n_obs > n_cell_used[st_id]:
            if params.annotation is None:
                # Simple random sampling
                num_cell = n_cell_used[st_id]
                logger.info(f"Downsampling {sample_name} to {num_cell} cells...")
                random_indices = np.random.choice(adata.n_obs, num_cell, replace=False)
                adata = adata[random_indices].copy()
            else:
                # Stratified sampling based on sample-specific annotation distribution
                sample_annotation_counts = adata.obs[params.annotation].value_counts()
                sample_total_cells = len(adata)
                target_total_cells = n_cell_used[st_id]

                # Calculate sample-specific annotation proportions
                sample_annotation_proportions = sample_annotation_counts / sample_total_cells

                # Calculate target cells for each annotation in this sample
                target_cells_per_annotation = (
                    sample_annotation_proportions * target_total_cells
                ).astype(int)

                logger.info(f"Downsampling {sample_name} to {target_total_cells} cells...")
                logger.debug("---Sample-specific annotation distribution-----")
                for ann, count in target_cells_per_annotation.items():
                    logger.debug(f"{ann}: {count} cells")

                # Perform stratified sampling
                sampled_cells = (
                    adata.obs.groupby(params.annotation, group_keys=False, observed=True)
                    .apply(
                        lambda x, _t=target_cells_per_annotation: x.sample(
                            max(min(_t.get(x.name, 0), len(x)), 1),
                            replace=False,
                        ),
                        include_groups=False,
                    )
                    .index
                )

                # Filter adata to sampled cells
                adata = adata[sampled_cells].copy()

        if adata.n_obs == 0:
            raise ValueError(
                f"No training cells remain in section {sample_name} after annotation/sampling"
            )

        adata = source.load(
            original_rows=adata.obs[_SOURCE_OBS_INDEX_KEY].to_numpy(),
            all_obsm=True,
        )

        # The training layer is X; attach it once after concatenation.
        if source.layer != "X":
            del adata.layers[source.layer]

        # Add batch information to obs
        adata.obs["batch_id"] = sample_name
        adata.obs["sample_name"] = sample_name

        # Add label information to obs (ensure it's properly set)
        if params.annotation is not None:
            # The annotation column already exists, just ensure it's called 'label'
            if "label" not in adata.obs.columns:
                adata.obs["label"] = adata.obs[params.annotation]
        else:
            # Create dummy labels
            adata.obs["label"] = "unknown"

        subsampled_adatas.append(adata)
        logger.info(f"Processed {sample_name}: {adata.n_obs} cells, {adata.n_vars} genes")

    # Concatenate all samples
    logger.info("Concatenating all processed data...")
    concatenated_adata = sc.concat(
        subsampled_adatas, axis=0, join="inner", index_unique="_", fill_value=0
    )
    if source.layer != "X":
        concatenated_adata.layers[source.layer] = concatenated_adata.X

    logger.info(
        f"Final concatenated adata: {concatenated_adata.n_obs} cells, {concatenated_adata.n_vars} genes"
    )

    return concatenated_adata


def _looks_like_count_matrix(X, max_check=100, tol=1e-8):
    """
    Heuristically check whether X contains integer values.
    """
    if X is None:
        return False

    if sp.issparse(X):
        data = X.data
        if data.size == 0:
            return False
        if data.size > max_check:
            data = data[:max_check]
    else:
        flat = np.asarray(X).ravel()
        if flat.size == 0:
            return False
        if flat.size > max_check:
            flat = flat[:max_check]
        data = flat

    nz = data[data != 0]
    if nz.size == 0:
        return True  # all zero, good enough
    return np.allclose(nz, np.round(nz), atol=tol)


def setup_data_layer(adata, data_layer, verbose=True):
    """
    Setup and validate data layer for adata object.

    Args:
        adata: AnnData object
        data_layer: Requested data layer name
        verbose: Whether to log information messages (default: True)

    Returns:
        tuple: (is_count_data, actual_data_layer)
            - is_count_data: Boolean indicating if data is count data
            - actual_data_layer: The actual layer name to use ("X" if using adata.X)
    """
    # Check if the requested data layer exists in layers
    if data_layer in adata.layers:
        # Use the specified layer
        adata.X = adata.layers[data_layer]
        actual_data_layer = data_layer
        if verbose:
            logger.info(f"Using data layer: {data_layer}")
    elif data_layer == "X":
        actual_data_layer = "X"
    else:
        raise ValueError(f"Data layer '{data_layer}' not found in adata.layers.")

    # Determine if this is count data
    is_count_data = (
        actual_data_layer in ["count", "counts", "raw_counts", "impute_count"]
        or (adata.X is not None and np.issubdtype(adata.X.dtype, np.integer))
        or _looks_like_count_matrix(adata.X)
    )

    if verbose:
        if is_count_data:
            logger.info("Detected count data")
        else:
            logger.info("Data appears to be normalized/log-transformed")

    return is_count_data, actual_data_layer


def normalize_for_analysis(adata, is_count_data, preserve_raw=True):
    """
    Normalize data for DEG analysis or module scoring if needed.

    Args:
        adata: AnnData object
        is_count_data: Boolean indicating if data is count data
        preserve_raw: Whether to preserve raw data in adata.raw

    Returns:
        adata: AnnData object with normalized data
    """
    if is_count_data:
        logger.info("Normalizing and log-transforming count data...")

        # Store raw counts if requested and not already stored
        if preserve_raw and adata.raw is None:
            adata.raw = adata

        # Normalize to 10,000 reads per cell
        sc.pp.normalize_total(adata, target_sum=1e4)

        # Log-transform (log1p)
        sc.pp.log1p(adata)

        logger.info("Data normalized and log-transformed")
    else:
        logger.info("Using data as-is (already normalized/log-transformed)")

    return adata


def filter_significant_degs(
    deg_results, annotation, adata=None, pval_threshold=0.05, lfc_threshold=0.25, max_genes=100
):
    """
    Filter DEGs based on statistical significance and fold change criteria.

    Args:
        deg_results: DEG results from scanpy rank_genes_groups
        annotation: Annotation label to get DEGs for
        adata: Optional adata to check gene existence
        pval_threshold: P-value threshold (default: 0.05)
        lfc_threshold: Log fold change threshold (default: 0.25)
        max_genes: Maximum number of genes to return (default: 100)

    Returns:
        list: Filtered list of significant DEG gene names
    """
    gene_names = deg_results["names"][annotation]
    pvals_adj = deg_results["pvals_adj"][annotation]
    logfoldchanges = deg_results["logfoldchanges"][annotation]

    # Filter genes based on significance and fold change
    annotation_genes = []
    for gene, pval, lfc in zip(gene_names, pvals_adj, logfoldchanges, strict=False):
        if gene is not None and pval < pval_threshold and abs(lfc) > lfc_threshold:
            annotation_genes.append(gene)

    # Limit to max genes if we have more
    if len(annotation_genes) > max_genes:
        annotation_genes = annotation_genes[:max_genes]

    # Ensure genes exist in adata if provided
    if adata is not None:
        annotation_genes = [gene for gene in annotation_genes if gene in adata.var_names]

    return annotation_genes


def calculate_module_scores_from_degs(adata, deg_results, annotation_key):
    """
    Calculate module scores using existing DEG results.

    Args:
        adata: AnnData object to calculate scores for
        deg_results: DEG results from scanpy rank_genes_groups
        annotation_key: Column name in obs containing annotation labels

    Returns:
        adata: Updated adata with module score columns
    """

    logger.info("Calculating module scores using existing DEG results...")

    # Detect count data and normalize if needed
    is_count_data = _looks_like_count_matrix(adata.X)
    adata = normalize_for_analysis(adata, is_count_data, preserve_raw=False)

    # Ensure annotation is categorical if it exists
    if annotation_key in adata.obs.columns:
        adata.obs[annotation_key] = adata.obs[annotation_key].astype("category")
        available_annotations = adata.obs[annotation_key].cat.categories
    else:
        # If annotation doesn't exist, use all annotations from DEG results
        available_annotations = list(deg_results["names"].dtype.names)

    # Calculate module score for each annotation
    for annotation in available_annotations:
        if annotation in deg_results["names"].dtype.names:
            # Get significant DEGs for this annotation
            annotation_genes = filter_significant_degs(deg_results, annotation, adata)

            if len(annotation_genes) > 0:
                logger.info(
                    f"Calculating module score for {annotation} using {len(annotation_genes)} genes"
                )

                # Calculate module score
                sc.tl.score_genes(
                    adata,
                    gene_list=annotation_genes,
                    score_name=f"{annotation}_module_score",
                    use_raw=False,
                )
            else:
                logger.warning(f"No valid DEGs found for {annotation}")
                adata.obs[f"{annotation}_module_score"] = 0.0
        else:
            logger.warning(f"Annotation {annotation} not found in DEG results")
            adata.obs[f"{annotation}_module_score"] = 0.0

    return adata


def calculate_module_score(training_adata, annotation_key):
    """
    Perform DEG analysis for each annotation and calculate module scores.

    Args:
        training_adata: Concatenated training adata with annotation information
        annotation_key: Column name in obs containing annotation labels

    Returns:
        training_adata: Updated adata with module scores for each annotation
    """

    logger.info("Performing DEG analysis for each annotation...")

    # Make a copy to avoid modifying the original
    adata = training_adata.copy()

    # Ensure annotation is categorical
    adata.obs[annotation_key] = adata.obs[annotation_key].astype("category")

    annotation_counts = adata.obs[annotation_key].value_counts()
    eligible_annotations = annotation_counts[annotation_counts > 1].index.tolist()
    if not eligible_annotations:
        raise ValueError(
            f"Cannot calculate module scores for '{annotation_key}': "
            "no annotation has at least two observations."
        )

    # Detect count data and normalize if needed
    is_count_data = _looks_like_count_matrix(adata.X)
    adata = normalize_for_analysis(adata, is_count_data, preserve_raw=True)

    # Perform DEG analysis with DataFrame fragmentation warnings suppressed
    # These warnings are harmless and come from Scanpy's internal implementation
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=pd.errors.PerformanceWarning,
            message="DataFrame is highly fragmented",
        )
        sc.tl.rank_genes_groups(
            adata,
            groupby=annotation_key,
            groups=eligible_annotations,
            method="wilcoxon",
            use_raw=False,
            n_genes=100,
        )

    logger.info("Calculating module scores for each annotation...")

    # Get DEG results
    deg_results = adata.uns["rank_genes_groups"]

    # Calculate module score for each annotation
    for annotation in adata.obs[annotation_key].cat.categories:
        if annotation not in eligible_annotations:
            adata.obs[f"{annotation}_module_score"] = 0.0
            continue

        # Get significant DEGs for this annotation
        annotation_genes = filter_significant_degs(deg_results, annotation, adata)

        if len(annotation_genes) > 0:
            logger.info(
                f"Calculating module score for {annotation} using {len(annotation_genes)} genes"
            )

            # Calculate module score
            sc.tl.score_genes(
                adata,
                gene_list=annotation_genes,
                score_name=f"{annotation}_module_score",
                use_raw=False,
            )
        else:
            logger.warning(f"No valid DEGs found for {annotation}")
            adata.obs[f"{annotation}_module_score"] = 0.0

    logger.info("Module score calculation completed")
    return adata


def apply_module_score_qc(adata, annotation_key, module_score_threshold_dict):
    """
    Apply quality control based on module scores.

    Args:
        adata: AnnData object to apply QC to
        annotation_key: Column name in obs containing annotation labels
        module_score_threshold_dict: Dictionary mapping annotation to threshold values

    Returns:
        adata: Updated adata with QC information
    """
    logger.info("Applying module score-based quality control...")

    # Initialize High_quality column as boolean (True = high quality)
    adata.obs["High_quality"] = True

    # Check if we have the annotation key
    if annotation_key not in adata.obs.columns:
        logger.warning(
            f"Annotation key '{annotation_key}' not found in adata.obs. Skipping module score QC."
        )
        return adata

    # Apply QC for each annotation
    for annotation, threshold in module_score_threshold_dict.items():
        module_score_col = f"{annotation}_module_score"

        if module_score_col in adata.obs.columns:
            # Find cells of this annotation with low module scores
            annotation_mask = adata.obs[annotation_key] == annotation
            low_score_mask = adata.obs[module_score_col] < threshold

            # Set High_quality to False for cells that match both conditions (low quality)
            low_quality_mask = annotation_mask & low_score_mask
            adata.obs.loc[low_quality_mask, "High_quality"] = False

            n_low_quality = low_quality_mask.sum()
            n_annotation_cells = annotation_mask.sum()

            logger.info(
                f"{annotation}: {n_low_quality}/{n_annotation_cells} cells marked as low quality "
                f"(threshold: {threshold:.3f})"
            )
        else:
            logger.warning(f"Module score column '{module_score_col}' not found in adata.obs")

    total_low_quality = (~adata.obs["High_quality"]).sum()
    logger.info(f"Total low quality cells: {total_low_quality}/{adata.n_obs}")

    return adata


# prepare the trainning data
class TrainingData:
    """
    Managing and processing training data for graph-based models.

    Attributes:
        params (dict): A dictionary of parameters used for data processing and training.
    """

    def __init__(self, params):
        self.params = params
        self.gcov = GCN(self.params.K)
        self.expression_merge = None
        self.expression_gcn_merge = None
        self.label_merge = None
        self.batch_merge = None
        self.batch_size = None
        self.batch_label_encoder = LabelEncoder()
        self.label_name = None
        self.graph_context_mode = _TRAINING_ROWS_GRAPH_CONTEXT

    @staticmethod
    def _source_rows(batch_adata: AnnData, source_adata: AnnData) -> np.ndarray:
        """Resolve sampled focal rows against their unsampled source object."""

        if _SOURCE_OBS_INDEX_KEY in batch_adata.obs:
            original_rows = batch_adata.obs[_SOURCE_OBS_INDEX_KEY].to_numpy(dtype=np.int64)
            if _SOURCE_OBS_INDEX_KEY in source_adata.obs:
                source_rows = pd.Index(source_adata.obs[_SOURCE_OBS_INDEX_KEY]).get_indexer(
                    original_rows
                )
                if (source_rows < 0).any():
                    raise RuntimeError(
                        "Sampled cells are absent from the QC-passing source population"
                    )
            else:
                source_rows = original_rows
        elif SOURCE_OBS_NAME in batch_adata.obs:
            source_index = pd.Index(source_adata.obs_names.astype(str))
            if not source_index.is_unique:
                raise RuntimeError("Source observation names must be unique")
            source_rows = source_index.get_indexer(batch_adata.obs[SOURCE_OBS_NAME].astype(str))
            if np.any(source_rows < 0):
                raise RuntimeError(
                    "Sampled focal observations are absent from their source AnnData"
                )
        else:
            raise RuntimeError(
                "Training data is missing source-row provenance required for "
                "full-density graph propagation"
            )

        if np.unique(source_rows).size != source_rows.size:
            raise RuntimeError("Sampled training rows contain duplicate source indices")
        if source_rows.size and (source_rows.min() < 0 or source_rows.max() >= source_adata.n_obs):
            raise RuntimeError("Sampled training rows fall outside the source AnnData")
        return source_rows

    def _propagate_ordered_section_files(
        self,
        *,
        concatenated_adata: AnnData,
        hvg: list[str],
        source_h5ad_dict: Mapping[str, str | Path],
        output: torch.Tensor,
    ) -> None:
        """Propagate training features across ordered H5AD slice boundaries."""

        graph_data = OrderedSectionGraphData(source_h5ad_dict, hvg, self.params)
        training_row_for_source = np.full(len(graph_data.coords), -1, dtype=np.int64)
        sample_names = concatenated_adata.obs["sample_name"].astype(str).to_numpy()
        if _SOURCE_OBS_INDEX_KEY not in concatenated_adata.obs:
            raise RuntimeError(
                "Training data is missing source-row provenance required for "
                "ordered section-aware propagation"
            )
        original_rows = concatenated_adata.obs[_SOURCE_OBS_INDEX_KEY].to_numpy(dtype=np.int64)
        for section_ordinal, sample_name in enumerate(graph_data.sample_names):
            training_rows = np.flatnonzero(sample_names == sample_name)
            source_rows = graph_data.offsets[section_ordinal] + section_source(
                graph_data.sample_paths[section_ordinal], self.params
            ).filtered_positions(original_rows[training_rows])
            if np.unique(source_rows).size != source_rows.size:
                raise RuntimeError("Sampled training rows contain duplicate source indices")
            training_row_for_source[source_rows] = training_rows

        completed = 0
        for source_rows, blocks in graph_data.propagate(training_row_for_source >= 0):
            training_rows = training_row_for_source[source_rows]
            for positions, _, propagated in blocks:
                output[training_rows[positions]] = propagated
                completed += len(positions)
        if completed != concatenated_adata.n_obs:
            raise RuntimeError(
                "Ordered section-aware graph propagation missed "
                f"{concatenated_adata.n_obs - completed} sampled focal rows"
            )

    def _propagate_sampled_rows(
        self,
        *,
        batch_adata: AnnData,
        hvg: list[str],
        source_path: str | Path,
        output: torch.Tensor,
        output_rows: np.ndarray,
    ) -> int:
        """Propagate sampled focal rows on their full-density source graph."""

        section = section_source(source_path, self.params).load(genes=hvg)
        source_rows = self._source_rows(batch_adata, section)
        blocks, edge_count = _propagate_section(section, self.params, source_rows)
        del section
        for positions, _, propagated in blocks:
            output[output_rows[positions]] = propagated
        return edge_count

    def prepare(
        self,
        concatenated_adata,
        hvg,
        source_h5ad_dict: Mapping[str, str | Path] | None = None,
    ):
        logger.info("Processing concatenated subsampled data...")

        # Get labels from obs
        if self.params.annotation is not None:
            label = concatenated_adata.obs["label"].values
        else:
            label = np.zeros(concatenated_adata.n_obs)

        # Get batch information from obs
        batch_labels = concatenated_adata.obs["batch_id"].astype(str).to_numpy()

        # Get expression array for HVG genes
        expression_array = torch.from_numpy(_dense_float32(concatenated_adata[:, hvg].X))
        logger.info(f"Expression array shape: {expression_array.shape}")

        # Process each batch separately for GCN (since spatial graphs are sample-specific).
        # Scatter each result back to its original global row indices so an
        # arbitrary interleaving of batch rows cannot change feature alignment.
        expression_array_gcn = torch.empty(
            (expression_array.size(0), expression_array.size(1) * self.params.K),
            dtype=expression_array.dtype,
        )

        if source_h5ad_dict is None:
            source_h5ad_dict = getattr(self.params, "sample_h5ad_dict", None)
        sample_items = list(source_h5ad_dict.items()) if source_h5ad_dict is not None else []
        graph_mode = self.params.graph_mode.lower()
        if graph_mode == "section_aware_3d":
            if not sample_items:
                raise RuntimeError("section_aware_3d requires an ordered H5AD file list")
            self._propagate_ordered_section_files(
                concatenated_adata=concatenated_adata,
                hvg=hvg,
                source_h5ad_dict=dict(sample_items),
                output=expression_array_gcn,
            )
            self.graph_context_mode = _FULL_SOURCE_GRAPH_SAMPLED_FOCAL
        use_full_graph_context = bool(
            getattr(self.params, "do_sampling", False)
            and sample_items
            and graph_mode != "no_graph"
        )
        if use_full_graph_context:
            self.graph_context_mode = _FULL_SOURCE_GRAPH_SAMPLED_FOCAL
        n_batches = len(pd.unique(batch_labels))
        if use_full_graph_context and len(sample_items) != n_batches:
            raise RuntimeError(
                "Full-density graph training requires one source H5AD per training batch"
            )

        for batch_ordinal, batch_id in enumerate(concatenated_adata.obs["batch_id"].unique()):
            if graph_mode == "section_aware_3d":
                continue
            batch_mask = concatenated_adata.obs["batch_id"] == batch_id
            batch_adata = concatenated_adata[batch_mask]
            batch_indices = np.flatnonzero(batch_mask.to_numpy())

            logger.info(f"Processing batch {batch_id} with {batch_adata.n_obs} cells...")

            if use_full_graph_context:
                sample_name, source_path = sample_items[batch_ordinal]
                observed_sample_names = (
                    batch_adata.obs["sample_name"].astype(str).unique()
                    if "sample_name" in batch_adata.obs
                    else np.asarray([], dtype=str)
                )
                if observed_sample_names.size and observed_sample_names.tolist() != [sample_name]:
                    raise RuntimeError(
                        f"Training batch {batch_id!r} does not match source sample {sample_name!r}"
                    )
                edge_count = self._propagate_sampled_rows(
                    batch_adata=batch_adata,
                    hvg=hvg,
                    source_path=source_path,
                    output=expression_array_gcn,
                    output_rows=batch_indices,
                )
                graph_description = f"full-density graph with {edge_count} directed edges"
            else:
                expression_array_gcn[batch_indices], graph = propagate_spatial_features(
                    expression=expression_array[batch_indices],
                    coords=np.asarray(batch_adata.obsm[self.params.spatial_key]),
                    stable_ids=batch_adata.obs_names.to_numpy(),
                    params=self.params,
                    gcov=self.gcov,
                    section_labels=_section_labels_for_graph(batch_adata, self.params),
                )
                graph_description = f"{graph.edges.shape[0]} directed edges"

            logger.info(
                "Graph features for %s used %s for %d sampled focal cells.",
                batch_id,
                graph_description,
                batch_adata.n_obs,
            )

        # Fit one explicit mapping and reuse it for inference.  In particular,
        # never assume that an ordinal sample index is the same as a categorical
        # code (for example, lexicographic ordering places S10 before S2).
        batch_codes = self.batch_label_encoder.fit_transform(batch_labels)

        # Convert labels to categorical codes
        cat_labels = pd.Categorical(label)
        label_codes = cat_labels.codes

        # Store results
        self.expression_merge = expression_array
        self.expression_gcn_merge = expression_array_gcn
        self.batch_merge = torch.from_numpy(np.array(batch_codes, copy=True)).long()
        self.label_merge = torch.from_numpy(np.array(label_codes, copy=True)).long()

        if self.params.annotation is not None:
            self.label_name = cat_labels.categories.take(np.unique(cat_labels.codes)).to_list()
        else:
            self.label_name = None

        # Set batch size
        self.batch_size = len(self.batch_label_encoder.classes_)


# Inference for each ST dataset
class InferenceData:
    """
    Infer cell embeddings for each spatial transcriptomics (ST) dataset.
    Attributes:
        hvg: List of highly variable genes.
        batch_size: Integer defining the batch size for inference.
        model: Model to be used for inference.
        params: Dictionary containing additional parameters for inference.
        batch_label_encoder: Label encoder fitted on the training batches.
    """

    def __init__(
        self,
        hvg,
        batch_size,
        model,
        label_name,
        params,
        batch_label_encoder: LabelEncoder,
    ):
        self.params = params
        self.hvg = hvg
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)
        self.label_name = label_name
        self.batch_label_encoder = batch_label_encoder
        if len(self.batch_label_encoder.classes_) != self.batch_size:
            raise ValueError("Batch encoder classes do not match the model batch size")
        self.processed_list_path = self.params.latent_dir / "processed.list"

    def _encode_batch_label(self, batch_label: str) -> int:
        """Encode an inference batch with the mapping fitted during training."""

        try:
            return int(self.batch_label_encoder.transform([str(batch_label)])[0])
        except ValueError as error:
            raise RuntimeError(
                f"Inference batch {batch_label!r} was not present during training"
            ) from error

    def _encode_rows(self, batch_codes: np.ndarray, blocks) -> tuple[np.ndarray, np.ndarray]:
        """Encode propagated row blocks into cell and niche embeddings.

        Posterior noise is drawn in row order first, so results do not depend on
        the order in which the blocks deliver the rows.
        """

        n_rows = len(batch_codes)
        emb_cell = np.empty((n_rows, self.params.embedding_size), dtype=np.float32)
        emb_niche = np.empty_like(emb_cell)
        self.model.eval()
        with torch.inference_mode():
            noise = self.model.sample_noise(n_rows, _INFERENCE_BATCH_ROWS)
            for positions, expression, propagated in blocks:
                for start in range(0, len(positions), _INFERENCE_BATCH_ROWS):
                    batch = slice(start, start + _INFERENCE_BATCH_ROWS)
                    rows = positions[batch]
                    cell, niche = self.model.encode(
                        [expression[batch].to(self.device), propagated[batch].to(self.device)],
                        torch.from_numpy(batch_codes[rows]).to(self.device),
                        noise=None if noise is None else [values[rows] for values in noise],
                    )
                    emb_cell[rows] = cell.cpu().numpy()
                    emb_niche[rows] = niche.cpu().numpy()
        return emb_cell, emb_niche

    def iter_embeddings(
        self, sample_h5ad_dict: Mapping[str, str | Path]
    ) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        """Yield ``(sample name, cell embedding, niche embedding)`` in input order."""

        codes = [self._encode_batch_label(name) for name in sample_h5ad_dict]
        if self.params.graph_mode.lower() == "section_aware_3d":
            yield from self._ordered_section_embeddings(sample_h5ad_dict, np.asarray(codes))
            return
        for (sample_name, source_path), code in zip(sample_h5ad_dict.items(), codes, strict=True):
            logger.info(f"Infering cell embeddings for {sample_name}...")
            section = section_source(source_path, self.params).load(genes=self.hvg)
            n_obs = section.n_obs
            blocks, edge_count = _propagate_section(section, self.params, np.arange(n_obs))
            del section
            logger.info(f"Graph for {sample_name} has {edge_count} directed edges, {n_obs} cells.")
            yield sample_name, *self._encode_rows(np.full(n_obs, code), blocks)

    def _ordered_section_embeddings(self, sample_h5ad_dict, section_codes):
        """Infer one ordered 3D graph across files."""

        graph_data = OrderedSectionGraphData(sample_h5ad_dict, self.hvg, self.params)
        batch_codes = section_codes[graph_data.section_labels]
        emb_cell = np.empty((len(batch_codes), self.params.embedding_size), dtype=np.float32)
        emb_niche = np.empty_like(emb_cell)
        for rows, blocks in graph_data.propagate():
            emb_cell[rows], emb_niche[rows] = self._encode_rows(batch_codes[rows], blocks)
        for sample_name, start, stop in zip(
            graph_data.sample_names, graph_data.offsets[:-1], graph_data.offsets[1:], strict=True
        ):
            yield sample_name, emb_cell[start:stop], emb_niche[start:stop]
