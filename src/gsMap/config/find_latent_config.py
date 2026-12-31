"""
Configuration for finding latent representations.
"""

import logging
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
import yaml

from gsMap.config.base import ConfigWithAutoPaths
from gsMap.config.spatial import DatasetType, validate_spatial_config
from gsMap.config.utils import (
    process_h5ad_inputs,
    validate_h5ad_structure,
    verify_homolog_file_format,
)

logger = logging.getLogger("gsMap.config")


@dataclass
class FindLatentModelConfig:
    __display_in_quick_mode_cli__ = False

    feat_cell: Annotated[
        int, typer.Option(help="Number of top variable features to retain", min=100, max=10000)
    ] = 2000

    # Feature extraction parameters
    n_neighbors: Annotated[
        int,
        typer.Option(help="Number of external neighbors for corrected LGCN graphs", min=1, max=50),
        {"__display_in_quick_mode_cli__": True},
    ] = 10

    graph_mode: Annotated[
        str,
        typer.Option(
            help=(
                "Spatial graph mode: symmetric_knn (default), radius, weighted_radius, "
                "sectionwise_2d, section_aware_3d, or no_graph"
            ),
            case_sensitive=False,
        ),
        {"__display_in_quick_mode_cli__": True},
    ] = "symmetric_knn"

    graph_radius: Annotated[
        float | None,
        typer.Option(help="Physical radius for radius graph modes", min=0.0),
        {"__display_in_quick_mode_cli__": True},
    ] = None

    graph_sigma: Annotated[
        float | None,
        typer.Option(help="Gaussian sigma for weighted-radius edges", min=0.0),
        {"__display_in_quick_mode_cli__": True},
    ] = None

    graph_z_scale: Annotated[
        float,
        typer.Option(
            help=(
                "Multiplier converting the stored z coordinate to the physical "
                "XY units for section_aware_3d graphs"
            ),
            min=0.0,
        ),
        {"__display_in_quick_mode_cli__": True},
    ] = 1.0

    K: Annotated[int, typer.Option(help="Graph convolution depth for LGCN", min=1, max=10)] = 3

    inference_chunk_size: Annotated[
        int,
        typer.Option(
            help=(
                "Target number of focal spots per section-aligned inference chunk. "
                "Physical sections remain intact, all spots are retained, and "
                "section-aware chunks include graph halos."
            ),
            min=1,
        ),
        {"__display_in_quick_mode_cli__": True},
    ] = 250_000

    # Model parameters
    hidden_size: Annotated[
        int, typer.Option(help="Units in the first hidden layer", min=32, max=512)
    ] = 128

    embedding_size: Annotated[
        int, typer.Option(help="Size of the latent embedding layer", min=8, max=128)
    ] = 32

    # Transformer parameters
    use_tf: Annotated[bool, typer.Option("--use-tf", help="Enable transformer module")] = False

    module_dim: Annotated[
        int, typer.Option(help="Dimensionality of transformer modules", min=10, max=100)
    ] = 30

    hidden_gmf: Annotated[
        int, typer.Option(help="Hidden units for global mean feature extractor", min=32, max=512)
    ] = 128

    n_modules: Annotated[
        int, typer.Option(help="Number of transformer modules", min=4, max=64)
    ] = 16

    nhead: Annotated[
        int, typer.Option(help="Number of attention heads in transformer", min=1, max=16)
    ] = 4

    n_enc_layer: Annotated[
        int, typer.Option(help="Number of transformer encoder layers", min=1, max=8)
    ] = 2

    # Training parameters
    distribution: Annotated[
        str, typer.Option(help="Distribution type for loss calculation", case_sensitive=False)
    ] = "nb"

    batch_size: Annotated[int, typer.Option(help="Batch size for training", min=32, max=4096)] = (
        1024
    )

    itermax: Annotated[
        int, typer.Option(help="Maximum number of training iterations", min=10, max=1000)
    ] = 100

    patience: Annotated[int, typer.Option(help="Early stopping patience", min=1, max=50)] = 10

    random_seed: Annotated[
        int, typer.Option(help="Random seed for training and sampling", min=0)
    ] = 2024

    two_stage: Annotated[
        bool,
        typer.Option(
            "--two-stage/--single-stage",
            help="Tune the cell embeddings based on the provided annotation",
        ),
        {"__display_in_quick_mode_cli__": True},
    ] = False

    do_sampling: Annotated[
        bool,
        typer.Option(
            "--do-sampling/--no-sampling",
            help=(
                "Down-sample cells used by the training loss; spatial features are still "
                "propagated on each complete section graph"
            ),
        ),
    ] = True

    n_cell_training: Annotated[
        int,
        typer.Option(help="Number of cells used for training", min=1000, max=1000000),
        {"__display_in_quick_mode_cli__": True},
    ] = 100000


@dataclass
class FindLatentCoreConfig:
    dataset_type: Annotated[
        DatasetType,
        typer.Option(
            help="spatial2D (XY) or spatial3D (XYZ sections or a thick-tissue volume)",
            case_sensitive=False,
        ),
    ] = DatasetType.SPATIAL_2D

    h5ad_path: Annotated[
        list[Path] | None,
        typer.Option(
            help="Space-separated list of h5ad file paths. Sample names are derived from file names without suffix.",
            exists=True,
            file_okay=True,
        ),
    ] = None

    h5ad_yaml: Annotated[
        Path | None,
        typer.Option(
            help="YAML file with sample names and h5ad paths",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ] = None

    h5ad_list_file: Annotated[
        Path | None,
        typer.Option(
            help="Each row is a h5ad file path, sample name is the file name without suffix",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ] = None

    sample_h5ad_dict: OrderedDict | None = None

    data_layer: Annotated[
        str,
        typer.Option(
            help="Gene expression raw counts data layer in h5ad layers, e.g., 'count', 'counts'. Other wise use 'X' for adata.X"
        ),
    ] = "X"

    cell_qc_min_genes: Annotated[
        int,
        typer.Option(
            help="Minimum positive-expression genes before HVG, training, graph and inference",
            min=0,
        ),
    ] = 20

    cell_qc_min_counts: Annotated[
        float | None,
        typer.Option(help="Optional minimum total raw counts for front-end cell QC", min=0),
    ] = None

    cell_qc_chunk_size: Annotated[
        int, typer.Option(help="Rows per bounded expression QC/read block", min=1)
    ] = 8192

    spatial_key: Annotated[
        str, typer.Option(help="Spatial key in adata.obsm storing spatial coordinates")
    ] = "spatial"

    annotation: Annotated[
        str | None, typer.Option(help="Annotation of cell type in adata.obs to use")
    ] = None

    homolog_file: Annotated[
        Path | None,
        typer.Option(
            help="Path to homologous gene conversion file",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ] = None

    species: Annotated[
        str | None,
        typer.Option(
            help="Species-symbol column in the homolog file (for example MOUSE_GENE_SYM)"
        ),
    ] = None

    latent_representation_niche: Annotated[
        str, typer.Option(help="Key for spatial niche embedding in obsm")
    ] = "emb_niche"

    latent_representation_cell: Annotated[
        str, typer.Option(help="Key for cell identity embedding in obsm")
    ] = "emb_cell"

    high_quality_cell_qc: Annotated[
        bool,
        typer.Option(
            "--high-quality-cell-qc/--no-high-quality-cell-qc",
            help="Opt in to annotation module-score QC (not sequencing-quality QC). Computes DEGs and module scores; disabled by default.",
        ),
    ] = False


@dataclass
class FindLatentRepresentationsConfig(
    FindLatentModelConfig, FindLatentCoreConfig, ConfigWithAutoPaths
):
    """Find Latent Configuration"""

    def __post_init__(self):
        super().__post_init__()

        self.graph_mode = self.graph_mode.lower()
        allowed_graph_modes = {
            "symmetric_knn",
            "radius",
            "weighted_radius",
            "sectionwise_2d",
            "section_aware_3d",
            "no_graph",
        }
        if self.graph_mode not in allowed_graph_modes:
            raise ValueError(
                f"Unknown graph_mode {self.graph_mode!r}; expected one of "
                f"{sorted(allowed_graph_modes)}"
            )
        if self.graph_mode in {"radius", "weighted_radius"} and (
            self.graph_radius is None
            or not math.isfinite(self.graph_radius)
            or self.graph_radius <= 0
        ):
            raise ValueError(f"A positive graph_radius is required for {self.graph_mode}")
        if self.graph_mode == "weighted_radius" and (
            self.graph_sigma is None
            or not math.isfinite(self.graph_sigma)
            or self.graph_sigma <= 0
        ):
            raise ValueError("A positive graph_sigma is required for weighted_radius")
        if self.graph_mode == "section_aware_3d" and (
            not math.isfinite(self.graph_z_scale) or self.graph_z_scale <= 0
        ):
            raise ValueError("graph_z_scale must be positive for section_aware_3d mode")

        # Define input options
        input_options = {
            "h5ad_yaml": ("h5ad_yaml", "yaml"),
            "h5ad_path": ("h5ad_path", "list"),
            "h5ad_list_file": ("h5ad_list_file", "file"),
        }

        # Process h5ad inputs
        self.sample_h5ad_dict = process_h5ad_inputs(self, input_options)

        if not self.sample_h5ad_dict:
            raise ValueError(
                "At least one of h5ad_yaml, h5ad_path, h5ad_list_file, or spe_file_list must be provided"
            )
        validate_spatial_config(self)
        if self.dataset_type == DatasetType.SCRNA_SEQ:
            self.spatial_key = None
        # Define required and optional fields for validation
        required_fields = {
            "data_layer": ("layers", self.data_layer, "Data layer"),
            "spatial_key": ("obsm", self.spatial_key, "Spatial key"),
        }

        # Add annotation as required if provided
        if self.annotation:
            required_fields["annotation"] = ("obs", self.annotation, "Annotation")

        # Validate h5ad structure
        validate_h5ad_structure(self.sample_h5ad_dict, required_fields)

        # Log final sample count
        logger.info(f"Loaded and validated {len(self.sample_h5ad_dict)} samples")

        # Check if at least one sample is provided
        if len(self.sample_h5ad_dict) == 0:
            raise ValueError("No valid samples found in the provided input")

        # Verify homolog file format if provided
        verify_homolog_file_format(self)

        self.show_config(FindLatentRepresentationsConfig)


def check_find_latent_done(config: FindLatentRepresentationsConfig) -> bool:
    """
    Check if find_latent step is done by verifying validity of metadata and output files.
    """
    metadata_path = config.find_latent_metadata_path
    if not metadata_path.exists():
        return False

    try:
        with open(metadata_path) as f:
            metadata = yaml.safe_load(f)

        if "outputs" not in metadata or "latent_files" not in metadata["outputs"]:
            return False

        latent_files = metadata["outputs"]["latent_files"]
        if not latent_files:
            return False

        # Verify all listed files exist
        all_exist = True
        for sample, path_str in latent_files.items():
            if not Path(path_str).exists():
                all_exist = False
                break
        return all_exist
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Error checking find_latent metadata: {e}")
        return False
