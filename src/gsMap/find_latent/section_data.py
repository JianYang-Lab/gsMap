"""One expression-QC population shared by HVG, sampling, graph building and inference."""

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
from anndata.io import read_elem, sparse_dataset, write_elem

from gsMap.config.utils import h5ad_index_length
from gsMap.utils.csr_rows import read_csr_rows, select_columns, stack_rows
from gsMap.utils.expression_qc import canonical_expression_block
from gsMap.utils.h5ad import read_obsm_rows

logger = logging.getLogger(__name__)
SOURCE_ROW = "_gsmap_source_obs_index"
SOURCE_NAME = "_gsmap_source_obs_name"
GENE_EXCLUSION = r"^(HB.-|MT-)"
QC_VERSION = 1
# Bit flags in the per-original-row audit cache (multiple reasons may apply).
ZERO_EXPRESSION, LOW_GENES, LOW_COUNTS = 1, 2, 4


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def qc_contract(path, params):
    path = Path(path).resolve()
    stat = path.stat()
    return {
        "version": QC_VERSION,
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "data_layer": params.data_layer,
        "min_genes": getattr(params, "cell_qc_min_genes", 20),
        "min_counts": getattr(params, "cell_qc_min_counts", None),
        "gene_exclusion": GENE_EXCLUSION,
    }


def _write_csr(group, key, blocks, shape, row_sums=None):
    """Append CSR blocks to one AnnData ``csr_matrix`` element."""
    node = group.create_group(key)
    node.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0"})
    node.attrs["shape"] = shape
    lengths = []
    size = 0
    for block in blocks:
        if not lengths:
            for name, dtype in (("data", block.dtype), ("indices", np.int32)):
                node.create_dataset(name, (0,), dtype, maxshape=(None,), chunks=(65536,))
        stop = size + block.nnz
        for name in ("data", "indices"):
            node[name].resize((stop,))
            node[name][size:stop] = getattr(block, name)
        size = stop
        lengths.append(np.diff(block.indptr))
        if row_sums is not None:
            row_sums.append(np.asarray(block.sum(axis=1)).ravel())
    indptr = np.concatenate(([0], np.cumsum(np.concatenate(lengths), dtype=np.int64)))
    if size <= np.iinfo(np.int32).max:
        indptr = indptr.astype(np.int32)
    node.create_dataset("indptr", data=indptr, maxshape=(None,))


class SectionDataSource:
    """Lazy, bounded CSR reads; cache QC metrics, not another expression H5AD.

    The first load computes QC while collecting only accepted expression rows.
    Subsequent loads reuse the same mask and read only accepted rows. Original
    row IDs are provenance, never positions in the filtered graph.
    """

    def __init__(self, path, params):
        self.path = Path(path).resolve()
        self.contract = qc_contract(path, params)
        self.layer = params.data_layer
        self.spatial_key = getattr(params, "spatial_key", "spatial")
        self.chunk_rows = getattr(params, "cell_qc_chunk_size", 8192)
        if self.contract["min_genes"] < 0 or self.chunk_rows < 1:
            raise ValueError("cell_qc_min_genes must be nonnegative and chunk size positive")
        min_counts = self.contract["min_counts"]
        if min_counts is not None and (not np.isfinite(min_counts) or min_counts < 0):
            raise ValueError("cell_qc_min_counts must be finite and nonnegative")
        with h5py.File(self.path, "r") as handle:
            var = read_elem(handle["var"])
            self.n_source_rows = h5ad_index_length(handle["obs"])
        self.gene_columns = np.flatnonzero(~var.index.str.match(re.compile(GENE_EXCLUSION, re.I)))
        names = ad.AnnData(var=var.iloc[self.gene_columns].copy())
        names.var_names_make_unique()
        self.var = names.var
        self.keep_indices = None
        self.cache_path = None
        if getattr(params, "latent_dir", None) is not None:
            cache_dir = Path(params.latent_dir) / "cell_qc"
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_path = cache_dir / f"{self.path.stem}.{_digest(self.contract)[:20]}.npz"
        if self.cache_path is not None and self.cache_path.exists():
            self._load_cache()

    def _matrix(self, handle):
        if self.layer in handle.get("layers", {}):
            node = handle["layers"][self.layer]
        elif self.layer == "X":
            node = handle["X"]
        else:
            raise ValueError(f"Data layer {self.layer!r} not found in {self.path}")
        return self._matrix_node(node)

    @staticmethod
    def _matrix_node(node):
        if isinstance(node, h5py.Dataset):
            return node
        if node.attrs.get("encoding-type") == "csr_matrix":
            return sparse_dataset(node)
        # CSC row slicing repeatedly scans columns. Convert the selected sparse
        # layer once per load instead; no dense matrix or unrelated layers.
        return read_elem(node).tocsr()

    def _raw_blocks(self, matrix, rows, columns):
        """Yield column-selected blocks for sorted distinct rows."""
        for start in range(0, len(rows), self.chunk_rows):
            block = read_csr_rows(matrix, rows[start : start + self.chunk_rows], self.chunk_rows)
            yield select_columns(block, columns)

    def _blocks(self, matrix, rows, columns):
        """Yield canonical expression blocks for sorted distinct rows."""
        for block in self._raw_blocks(matrix, rows, columns):
            yield canonical_expression_block(block, copy=False)

    def _scan(self, matrix):
        """Compute cell QC while yielding the retained rows of every block."""
        self.n_genes = np.zeros(self.n_source_rows, dtype=np.int32)
        self.total_counts = np.zeros(self.n_source_rows, dtype=np.float64)
        self.reasons = np.zeros(self.n_source_rows, dtype=np.uint8)
        all_integer = True
        start = 0
        for block in self._blocks(matrix, np.arange(self.n_source_rows), self.gene_columns):
            rows = slice(start, start + block.shape[0])
            start = rows.stop
            all_integer = all_integer and bool(np.equal(block.data, np.floor(block.data)).all())
            self.n_genes[rows] = np.diff(block.indptr)
            self.total_counts[rows] = np.asarray(block.sum(axis=1, dtype=np.float64)).ravel()
            self.reasons[rows] |= np.where(
                self.total_counts[rows] <= 0, ZERO_EXPRESSION, 0
            ).astype(np.uint8)
            self.reasons[rows] |= np.where(
                self.n_genes[rows] < self.contract["min_genes"], LOW_GENES, 0
            ).astype(np.uint8)
            if self.contract["min_counts"] is not None:
                self.reasons[rows] |= np.where(
                    self.total_counts[rows] < self.contract["min_counts"], LOW_COUNTS, 0
                ).astype(np.uint8)
            retained = self.reasons[rows] == 0
            yield block if retained.all() else block[retained]
        named_counts = self.layer in {"count", "counts", "raw_counts", "impute_count"}
        if named_counts and not all_integer:
            raise ValueError(f"Cell QC {self.path.stem}: count layer must be integer-valued")
        self.is_count_data = all_integer
        if self.contract["min_counts"] is not None and not all_integer:
            raise ValueError(
                "cell_qc_min_counts requires a raw-count data_layer, not continuous expression"
            )
        self.keep_indices = np.flatnonzero(self.reasons == 0)
        self._validate_population()
        self._save_cache()
        logger.info(
            "Cell QC %s: %d/%d retained",
            self.path.stem,
            len(self.keep_indices),
            self.n_source_rows,
        )

    def iter_expression(self):
        """Yield canonical expression blocks of the retained cells with bounded reads.

        The first pass also establishes the QC population, so ``keep_indices`` and
        ``is_count_data`` are available once the iterator is exhausted.
        """
        self._assert_unchanged()
        with h5py.File(self.path, "r") as handle:
            matrix = self._matrix(handle)
            if self.keep_indices is None:
                yield from self._scan(matrix)
            else:
                self._validate_population()
                yield from self._blocks(matrix, self.keep_indices, self.gene_columns)

    def _validate_population(self):
        if len(self.keep_indices) < 2:
            raise ValueError(
                f"Cell QC {self.path.stem}: {len(self.keep_indices)} cells retained; "
                "need at least two. Refusing to silently remove/reindex a physical section."
            )

    def _cache_hash(self):
        digest = hashlib.sha256()
        for value in (self.n_genes, self.total_counts, self.reasons):
            digest.update(value.tobytes())
        digest.update(str(self.is_count_data).encode())
        return digest.hexdigest()

    def _load_cache(self):
        with np.load(self.cache_path, allow_pickle=False) as cache:
            if json.loads(str(cache["contract"])) != self.contract:
                raise ValueError(f"Cell QC cache contract mismatch: {self.cache_path}")
            self.n_genes = cache["n_genes"]
            self.total_counts = cache["total_counts"]
            self.reasons = cache["reasons"]
            self.is_count_data = bool(cache["is_count_data"])
            if any(
                x.shape != (self.n_source_rows,)
                for x in (self.n_genes, self.total_counts, self.reasons)
            ) or self._cache_hash() != str(cache["qc_hash"]):
                raise ValueError(f"Invalid cell QC cache: {self.cache_path}")
        self.keep_indices = np.flatnonzero(self.reasons == 0)
        self._validate_population()

    def _save_cache(self):
        if self.cache_path is None:
            return
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.cache_path.parent, delete=False) as handle:
                temporary = handle.name
                np.savez_compressed(
                    handle,
                    contract=json.dumps(self.contract),
                    n_genes=self.n_genes,
                    total_counts=self.total_counts,
                    reasons=self.reasons,
                    is_count_data=self.is_count_data,
                    qc_hash=self._cache_hash(),
                )
            os.replace(temporary, self.cache_path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)

    def _assert_unchanged(self):
        if self.contract != qc_contract(self.path, self._contract_params()):
            raise ValueError(f"Source changed during cell QC run: {self.path}")

    def _ensure_population(self):
        self._assert_unchanged()
        if self.keep_indices is None:
            for _ in self.iter_expression():
                pass
        # A previous failed load must not make an invalid population reusable.
        self._validate_population()

    def observations(self):
        """Metadata-only sampling pool; expression is read after focal rows are chosen."""
        self._ensure_population()
        with h5py.File(self.path, "r") as handle:
            obs = read_elem(handle["obs"]).iloc[self.keep_indices].copy()
        obs[SOURCE_ROW] = self.keep_indices
        obs[SOURCE_NAME] = obs.index.astype(str)
        return obs

    def _gene_positions(self, genes):
        if genes is None:
            return np.arange(len(self.var))
        positions = self.var.index.get_indexer(genes)
        if (positions < 0).any():
            raise ValueError(f"Requested genes absent from {self.path}")
        return positions

    def annotations(self, *, genes=None, all_obsm=True, original_rows=None):
        """Return obs, var, obsm and uns of retained cells without any expression matrix."""
        self._ensure_population()
        rows = (
            self.keep_indices
            if original_rows is None
            else np.asarray(original_rows, dtype=np.int64)
        )
        self.filtered_positions(rows)
        positions = self._gene_positions(genes)
        with h5py.File(self.path, "r") as handle:
            obs = read_elem(handle["obs"]).iloc[rows].copy()
            obsm_keys = list(handle.get("obsm", {})) if all_obsm else [self.spatial_key]
            uns = read_elem(handle["uns"]) if all_obsm and "uns" in handle else {}
        obs[SOURCE_ROW] = rows
        obs[SOURCE_NAME] = obs.index.astype(str)
        obs["cell_qc_n_genes"] = self.n_genes[rows]
        obs["cell_qc_total_counts"] = self.total_counts[rows]
        result = ad.AnnData(
            obs=obs,
            var=self.var.iloc[positions].copy(),
            obsm=read_obsm_rows(self.path, obsm_keys, rows),
            uns=uns,
        )
        result.uns["cell_qc"] = self.summary()
        return result

    def coordinates(self):
        """Return the spatial coordinates of the retained cells."""
        self._ensure_population()
        return np.asarray(
            read_obsm_rows(self.path, [self.spatial_key], self.keep_indices)[self.spatial_key]
        )

    def _other_layers(self, handle):
        return {
            name: self._matrix_node(node)
            for name, node in handle.get("layers", {}).items()
            if name != self.layer
        }

    def load(self, *, genes=None, all_obsm=False, original_rows=None):
        """Load retained cells, optionally restricted to ``genes`` or source rows.

        ``all_obsm`` also preserves other expression layers in training/output H5ADs.
        In particular, normalized X must not silently discard a counts layer needed by
        standalone latent2gene. Graph-only reads omit these.
        """
        result = self.annotations(genes=genes, all_obsm=all_obsm, original_rows=original_rows)
        rows = result.obs[SOURCE_ROW].to_numpy()
        targets = np.argsort(rows, kind="stable")
        rows = rows[targets]
        columns = self.gene_columns[self._gene_positions(genes)]
        with h5py.File(self.path, "r") as handle:
            result.X = stack_rows(list(self._blocks(self._matrix(handle), rows, columns)), targets)
            if all_obsm:
                for name, matrix in self._other_layers(handle).items():
                    result.layers[name] = stack_rows(
                        list(self._raw_blocks(matrix, rows, columns)), targets
                    )
        if self.layer != "X":
            result.layers[self.layer] = result.X
        return result

    def write_h5ad(self, path, annotated, genes, *, depth):
        """Write ``annotated`` plus the retained expression of ``genes``, block by block.

        The file equals ``AnnData.write_h5ad`` of the loaded section. ``depth`` adds
        the row sums of the written data layer to ``obs``.
        """
        rows, columns = self.keep_indices, self.gene_columns[self._gene_positions(genes)]
        if depth:
            annotated.obs = annotated.obs.drop(columns="depth", errors="ignore")
        annotated.write_h5ad(path)
        with h5py.File(self.path, "r") as handle, h5py.File(path, "r+") as output:
            if "X" in output:
                del output["X"]
            totals = []
            _write_csr(
                output,
                "X",
                self._blocks(self._matrix(handle), rows, columns),
                annotated.shape,
                totals if depth else None,
            )
            layers = output["layers"]
            if self.layer != "X":
                output.copy(output["X"], layers, name=self.layer)
            for name, matrix in self._other_layers(handle).items():
                _write_csr(layers, name, self._raw_blocks(matrix, rows, columns), annotated.shape)
            if depth:
                obs = output["obs"]
                write_elem(obs, "depth", np.concatenate(totals))
                obs.attrs["column-order"] = [*annotated.obs.columns, "depth"]

    def _contract_params(self):
        from types import SimpleNamespace

        return SimpleNamespace(
            data_layer=self.layer,
            cell_qc_min_genes=self.contract["min_genes"],
            cell_qc_min_counts=self.contract["min_counts"],
        )

    def filtered_positions(self, original_rows):
        self._ensure_population()
        original_rows = np.asarray(original_rows, dtype=np.int64)
        positions = np.searchsorted(self.keep_indices, original_rows)
        if (positions >= len(self.keep_indices)).any() or not np.array_equal(
            self.keep_indices[positions], original_rows
        ):
            raise RuntimeError("Training rows contain cells absent from the QC population")
        return positions

    def summary(self):
        self._ensure_population()
        return {
            "contract": self.contract,
            "n_input": self.n_source_rows,
            "n_retained": len(self.keep_indices),
            "n_zero_expression": int(((self.reasons & ZERO_EXPRESSION) != 0).sum()),
            "n_low_genes": int(((self.reasons & LOW_GENES) != 0).sum()),
            "n_low_counts": int(((self.reasons & LOW_COUNTS) != 0).sum()),
            "keep_sha256": hashlib.sha256(self.keep_indices.astype("<i8").tobytes()).hexdigest(),
            "cache_path": str(self.cache_path) if self.cache_path else "",
            "reason_bits": {
                "zero_expression": ZERO_EXPRESSION,
                "low_genes": LOW_GENES,
                "low_counts": LOW_COUNTS,
            },
        }


def section_source(path, params):
    key = str(Path(path).resolve())
    registry = getattr(params, "_section_sources", None)
    if registry is None:
        registry = {}
        params._section_sources = registry
    contract = qc_contract(path, params)
    if key not in registry:
        registry[key] = SectionDataSource(path, params)
    elif registry[key].contract != contract:
        raise ValueError(
            "Cell QC inputs/config changed during this run; create a fresh run/config"
        )
    return registry[key]


def cell_qc_summary(config):
    return {
        str(name): section_source(path, config).summary()
        for name, path in config.sample_h5ad_dict.items()
    }
