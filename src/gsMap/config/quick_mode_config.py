"""
Configuration for Quick Mode pipeline.
"""

import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Annotated

import typer
import yaml

from gsMap.config.base import ConfigWithAutoPaths
from gsMap.config.gwas import trait_file_token, trait_labels
from gsMap.config.spatial import (
    is_thick_tissue,
    report_geometry,
    reuse_spatial_validation,
    spatial_layout,
    validate_spatial_config,
)
from gsMap.config.utils import process_h5ad_inputs
from gsMap.report.cache import current_file, outputs_current, read_manifest

from .cauchy_config import CauchyCombinationConfig

# Use relative imports to avoid circular dependency
from .find_latent_config import FindLatentRepresentationsConfig
from .latent2gene_config import DatasetType, LatentToGeneConfig, validate_expression_contract
from .report_config import (
    ReportConfig,
    should_export_spatialvista,
    spatialvista_output_is_current,
)
from .spatial_ldsc_config import SpatialLDSCConfig

logger = logging.getLogger("gsMap.config")


@dataclass
class QuickModeConfig(
    ReportConfig,
    SpatialLDSCConfig,
    LatentToGeneConfig,
    FindLatentRepresentationsConfig,
    ConfigWithAutoPaths,
):
    """Quick Mode Pipeline Configuration"""

    __core_only__ = True

    # ------------------------------------------------------------------------
    # Pipeline Control
    # ------------------------------------------------------------------------
    start_step: Annotated[
        str,
        typer.Option(
            help="Step to start execution from (find_latent, latent2gene, spatial_ldsc, cauchy, report)",
            case_sensitive=False,
        ),
    ] = "find_latent"

    stop_step: Annotated[
        str | None,
        typer.Option(help="Step to stop execution at (inclusive)", case_sensitive=False),
    ] = None

    latent_representation_cell: Annotated[
        str | None,
        typer.Option(
            help="Key for cell identity embedding in obsm. Defaults to emb_cell, or to the "
            "project's own key when starting after latent2gene."
        ),
    ] = None

    def __post_init__(self):
        ConfigWithAutoPaths.__post_init__(self)
        validate_expression_contract(self, start_step=self.start_step)

        self._init_sumstats()
        self._init_annotation_list()

        self.dataset_type = DatasetType(self.dataset_type)
        self.sample_h5ad_dict = process_h5ad_inputs(
            self,
            {
                "h5ad_yaml": ("h5ad_yaml", "yaml"),
                "h5ad_path": ("h5ad_path", "list"),
                "h5ad_list_file": ("h5ad_list_file", "file"),
            },
        )
        if not self.sample_h5ad_dict:
            self._auto_detect_h5ad_files()

        if self.is_both_latent_and_gene_running:
            self.high_quality_neighbor_filter = self.high_quality_cell_qc
        elif self._resumes_from_find_latent_outputs:
            # A run resumed at latent2gene from gsMap's own find_latent outputs uses the
            # same dual-embedding settings as the full run that produced them; an
            # explicit --high-quality-neighbor-filter is kept.
            self.high_quality_neighbor_filter = (
                self.high_quality_neighbor_filter or self.high_quality_cell_qc
            )
        if self.start_step == "find_latent" or self._resumes_from_find_latent_outputs:
            # find_latent writes both embeddings, and latent2gene then uses both.
            if self.latent_representation_niche is None:
                self.latent_representation_niche = "emb_niche"
        elif self.start_step in ("spatial_ldsc", "cauchy", "report"):
            # The report still shows the embeddings that made the marker scores.
            recorded = self._recorded_latent2gene_settings()
            for name in ("latent_representation_cell", "latent_representation_niche"):
                if getattr(self, name) is None:
                    setattr(self, name, recorded.get(name))
        if self.latent_representation_cell is None:
            self.latent_representation_cell = "emb_cell"

        # LDSC/Cauchy-only runs consume existing scores, not spatial coordinates.
        if self.requires_spatial_inputs:
            validate_spatial_config(self)
            self._configure_dataset_parameters()

        # For scRNA, clear spatial_key and niche key so downstream steps (e.g. report)
        # skip spatial-coordinate-specific logic
        if self.dataset_type == DatasetType.SCRNA_SEQ:
            self.spatial_key = None
            self.latent_representation_niche = None
        self.show_config(QuickModeConfig)

    @property
    def requires_spatial_inputs(self) -> bool:
        return not (
            self.start_step in ("spatial_ldsc", "cauchy")
            and self.stop_step in ("spatial_ldsc", "cauchy")
        )

    def _recorded_latent2gene_settings(self) -> dict:
        """Settings recorded by this project's latent2gene step, empty if there are none."""
        try:
            metadata = yaml.safe_load(Path(self.latent2gene_metadata_path).read_text())
            return dict(metadata["config"])
        except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError):
            return {}

    @property
    def _resumes_from_find_latent_outputs(self) -> bool:
        """Starting at latent2gene with find_latent outputs present in this project."""
        stops_before = self.stop_step in ("find_latent",)
        return (
            self.start_step == "latent2gene"
            and not stops_before
            and self.dataset_type != DatasetType.SCRNA_SEQ
            and Path(self.find_latent_metadata_path).is_file()
        )

    @property
    def is_both_latent_and_gene_running(self) -> bool:
        """Check if both find_latent and latent2gene are in the execution range."""
        steps = ["find_latent", "latent2gene", "spatial_ldsc", "cauchy", "report"]
        try:
            start_idx = steps.index(self.start_step)
            stop_idx = steps.index(self.stop_step) if self.stop_step else len(steps) - 1
            return start_idx <= 0 and stop_idx >= 1
        except ValueError:
            return False

    @property
    def find_latent_config(self) -> FindLatentRepresentationsConfig:
        with reuse_spatial_validation(self):
            return FindLatentRepresentationsConfig(
                **{
                    f.name: getattr(self, f.name)
                    for f in fields(FindLatentRepresentationsConfig)
                    if f.init
                }
            )

    @property
    def latent2gene_config(self) -> LatentToGeneConfig:
        params = {f.name: getattr(self, f.name) for f in fields(LatentToGeneConfig) if f.init}
        with reuse_spatial_validation(self):
            return LatentToGeneConfig(**params)

    @property
    def spatial_ldsc_config(self) -> SpatialLDSCConfig:
        return SpatialLDSCConfig(
            **{f.name: getattr(self, f.name) for f in fields(SpatialLDSCConfig) if f.init}
        )

    @property
    def report_config(self) -> ReportConfig:
        return ReportConfig(
            **{
                f.name: getattr(self, f.name)
                for f in fields(ReportConfig)
                if f.init and hasattr(self, f.name)
            }
        )

    @property
    def cauchy_config(self) -> CauchyCombinationConfig:
        return CauchyCombinationConfig(
            **{
                f.name: getattr(self, f.name)
                for f in fields(CauchyCombinationConfig)
                if f.init and hasattr(self, f.name)
            }
        )


def check_report_done(config: QuickModeConfig, verbose: bool = False) -> bool:
    missing_data_files, missing_web_files = get_report_missing_files(config)
    missing_files = missing_data_files + missing_web_files

    if missing_files and verbose:
        logger.info("Report incomplete: %d missing, invalid or stale files:", len(missing_files))
        for f in missing_files[:10]:  # Show first 10
            logger.info(f"  - {f}")
        if len(missing_files) > 10:
            logger.info(f"  ... and {len(missing_files) - 10} more")

    return len(missing_files) == 0 and _report_visualization_config_matches(config, verbose)


def _report_visualization_config_matches(config: QuickModeConfig, verbose: bool = False) -> bool:
    """Return whether cached report payloads use the requested display limits."""
    report_meta_path = config.web_report_dir / "report_meta.json"
    report_meta = read_manifest(report_meta_path)
    if not report_meta:
        if verbose:
            logger.info("Missing or invalid report metadata: %s", report_meta_path)
        return False

    expected = {
        "spatial_layout": spatial_layout(config),
        "spatial_geometry": report_geometry(config),
        "downsampling_n_spots_umap": config.downsampling_n_spots_umap,
        "downsampling_n_spots_2d": config.downsampling_n_spots_2d,
        "downsampling_n_spots_3d": config.downsampling_n_spots_3d,
        "top_corr_genes": config.top_corr_genes,
        "trait_labels": trait_labels(config, config.trait_name_list),
        "trait_payload_version": 2,
    }
    for key in ("plot_origin", "generate_multi_sample_plots", "legend_marker_size"):
        if hasattr(config, key):
            expected[key] = getattr(config, key)
    # Regenerate a report that lacks the niche UMAP, but never drop one it has.
    if niche := getattr(config, "latent_representation_niche", None):
        expected["latent_representation_niche"] = niche
    if should_export_spatialvista(config):
        expected.update(
            export_spatialvista=True,
            spatialvista_max_spots=getattr(config, "spatialvista_max_spots", None),
        )
    mismatches = {
        key: (report_meta.get(key), value)
        for key, value in expected.items()
        if report_meta.get(key) != value
    }
    if mismatches and verbose:
        logger.info(f"Report visualization settings changed: {mismatches}")
    return not mismatches


def get_report_missing_files(config: QuickModeConfig) -> tuple[list[Path], list[Path]]:
    """
    List missing, empty or stale report files, categorized by type.

    Returns:
        Tuple of (missing_data_files, missing_web_files)
    """
    missing_data_files = []
    missing_web_files = []

    # Get dataset type (default to spatial2D if not found)
    dataset_type = config.dataset_type

    # === Web Report Files ===
    web_report_dir = config.web_report_dir
    js_data_dir = web_report_dir / "js_data"

    core_web_files = [
        web_report_dir / "index.html",
        web_report_dir / "report_meta.json",
        js_data_dir / "sample_index.js",
        js_data_dir / "report_meta.js",
        js_data_dir / "cauchy_index.js",
        js_data_dir / "association_overview_index.js",
        js_data_dir / "annotation_schemas.js",
    ]

    for f in core_web_files:
        if not current_file(f):
            missing_web_files.append(f)

    # The index alone cannot tell us whether all lazy trait shards survived.
    for prefix in ("cauchy", "association_overview"):
        path = js_data_dir / f"{prefix}_manifest.json"
        manifest = read_manifest(path)
        signed = prefix == "association_overview"
        if (signed and not isinstance(manifest.get("index"), dict)) or not outputs_current(
            js_data_dir, manifest.get("outputs"), f"{prefix}_index.js", signed=signed
        ):
            missing_web_files.append(path)

    # === Data Files ===
    report_data_dir = config.report_data_dir

    core_data_files = [
        report_data_dir / "spot_metadata.csv",
        report_data_dir / "gene_list.csv",
        report_data_dir / "cauchy_results.csv",
    ]
    if should_export_spatialvista(config):
        if not spatialvista_output_is_current(config):
            missing_data_files.append(
                config.project_dir / f"{config.project_dir.name}.spatialvista.h5ad"
            )

    for f in core_data_files:
        if not current_file(f):
            missing_data_files.append(f)

    # Per-trait files
    traits = config.trait_name_list
    annotation_list = config.annotation_list

    for trait in traits:
        trait_gss_csv = report_data_dir / "gss_stats" / f"gene_trait_correlation_{trait}.csv"
        trait_manhattan_csv = report_data_dir / "manhattan_data" / f"{trait}_manhattan.csv"

        if not current_file(trait_gss_csv):
            missing_data_files.append(trait_gss_csv)
        if not current_file(trait_manhattan_csv):
            missing_data_files.append(trait_manhattan_csv)

        trait_gss_js = js_data_dir / "gss_stats" / f"gene_trait_correlation_{trait}.js"
        trait_manhattan_js = js_data_dir / f"manhattan_{trait}.js"

        if not current_file(trait_gss_js, source=trait_gss_csv):
            missing_web_files.append(trait_gss_js)
        if not current_file(trait_manhattan_js, source=trait_manhattan_csv):
            missing_web_files.append(trait_manhattan_js)

    # Per-sample spatial JS files (Spatial only)
    if dataset_type in (DatasetType.SPATIAL_2D, DatasetType.SPATIAL_3D) and not is_thick_tissue(
        config
    ):
        sample_payload_dir = js_data_dir / "spatial_2d"
        sample_manifest = js_data_dir / "sample_spatial_manifest.json"
        sample_outputs = read_manifest(sample_manifest).get("outputs")
        if not isinstance(sample_outputs, list) or "sample_index.js" not in sample_outputs:
            missing_web_files.append(sample_manifest)
        sample_h5ad_dict = config.sample_h5ad_dict
        if sample_h5ad_dict:
            for sample_name in sample_h5ad_dict.keys():
                safe_name = "".join(c if c.isalnum() else "_" for c in sample_name)
                sample_base = sample_payload_dir / f"sample_{safe_name}_base.js"
                if not current_file(sample_base):
                    missing_web_files.append(sample_base)
                for trait in traits:
                    safe_trait = trait_file_token(trait)
                    trait_payload = (
                        sample_payload_dir / f"sample_{safe_name}_trait_{safe_trait}.js"
                    )
                    if not current_file(trait_payload):
                        missing_web_files.append(trait_payload)

        # Gene diagnostic plots directory (Spatial only)
        gene_plot_dir = web_report_dir / "gene_diagnostic_plots"
        if not gene_plot_dir.is_dir():
            missing_web_files.append(gene_plot_dir)

    # 3D specific files (Spatial 3D only)
    if dataset_type == DatasetType.SPATIAL_3D:
        three_d_data_dir = report_data_dir / "spatial_3d"
        three_d_payload_dir = js_data_dir / "spatial_3d"
        for data_file in (
            report_data_dir / "spatial_3d_coordinate_info.json",
            three_d_data_dir / "spatial_3d_display_spots.parquet",
        ):
            if not current_file(data_file):
                missing_data_files.append(data_file)

        manifest_path = three_d_data_dir / "spatial_3d_manifest.json"
        manifest = read_manifest(manifest_path)
        if not isinstance(manifest.get("viewer_info"), dict) or not isinstance(
            manifest.get("outputs"), list
        ):
            missing_data_files.append(manifest_path)

        for web_file in (
            three_d_payload_dir / "spatial_3d_base.js",
            three_d_payload_dir / "spatial_3d_index.js",
        ):
            if not current_file(web_file):
                missing_web_files.append(web_file)

        for trait in traits:
            safe_trait = trait_file_token(trait)
            trait_payload = three_d_payload_dir / f"trait_{safe_trait}.js"
            if not current_file(trait_payload):
                missing_web_files.append(trait_payload)

        for anno in annotation_list:
            safe_anno = "".join(c if c.isalnum() else "_" for c in anno)
            anno_payload = three_d_payload_dir / f"annotation_{safe_anno}.js"
            if not current_file(anno_payload):
                missing_web_files.append(anno_payload)

    # Multi-sample plots (Spatial only, and if enabled)
    if spatial_layout(config) == "sections" and config.generate_multi_sample_plots:
        spatial_plot_dir = web_report_dir / "spatial_plots"

        for trait in traits:
            safe_trait = trait_file_token(trait)
            plot_path = spatial_plot_dir / "by_trait" / f"ldsc_{safe_trait}.png"
            if not current_file(plot_path):
                missing_web_files.append(plot_path)

        for sample_name in config.sample_h5ad_dict or {}:
            safe_sample = "".join(c if c.isalnum() else "_" for c in sample_name)
            plot_path = spatial_plot_dir / "by_sample" / f"sample_{safe_sample}.png"
            if not current_file(plot_path):
                missing_web_files.append(plot_path)

    # UMAP data (optional)
    concat_adata_path = config.concatenated_latent_adata_path
    if concat_adata_path and concat_adata_path.exists():
        umap_file = report_data_dir / "umap_data.csv"
        umap_js = js_data_dir / "umap_data.js"
        if not current_file(umap_file):
            missing_data_files.append(umap_file)
        if not current_file(umap_js):
            missing_web_files.append(umap_js)

    return missing_data_files, missing_web_files
