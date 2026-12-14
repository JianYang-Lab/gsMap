"""Optional GPU four-column moments; imported only after CUDA is selected.

Cell-specific weights and trait-specific SNP masks/jackknife blocks are retained.
Triton fuses the large reductions; JAX solves only the small normal equations.
"""

import os

import jax
import numpy as np
import torch
import triton
import triton.language as tl

from gsMap.config.spatial_ldsc_config import ALIGNED_GPU_BATCH_SIZE
from gsMap.spatial_ldsc.backends.ldscore import TorchLDScoreBackend
from gsMap.spatial_ldsc.backends.moment_design import prepare_moment_design
from gsMap.spatial_ldsc.kernels.packed_jackknife import finish_moments


@triton.jit
def _moments(
    LD,
    POS,
    FEATURES,
    LENGTHS,
    NBAR,
    H,
    OUT,
    C: tl.constexpr,
    PAD: tl.constexpr,
    TILES: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
    F64: tl.constexpr,
    FAST: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    GROUPED: tl.constexpr = False,
):
    # Schedule neighboring cell columns over the same eight SNP tiles while
    # their LD rows and trait features are hot. Do not change reduction order.
    if GROUPED:
        pid = tl.program_id(0)
        tile = pid // (8 * (C // BC)) * 8 + pid % 8
        column = (pid // 8) % (C // BC)
    else:
        tile = tl.program_id(0)
        column = tl.program_id(1)
    trait = tl.program_id(2)
    block = tile // TILES
    subtile = tile % TILES
    r = subtile * BS + tl.arange(0, BS)
    c = column * BC + tl.arange(0, BC)
    width = tl.load(LENGTHS + trait) // N_BLOCKS
    s = block * width + r
    valid = r < width
    p = tl.load(POS + trait * PAD + s, mask=valid, other=0)
    ld = tl.load(LD + p[:, None] * C + c[None, :], mask=valid[:, None] & (c[None, :] < C), other=0)
    # SoA features: original N; scaled base/all-gene; response; base LD sum;
    # max(w_ld,1). Preserve original multiply/divide order for the spatial term.
    off = trait * 6 * PAD + s
    n = tl.load(FEATURES + off, mask=valid, other=0)
    b0 = tl.load(FEATURES + off + PAD, mask=valid, other=0)
    b1 = tl.load(FEATURES + off + 2 * PAD, mask=valid, other=0)
    y = tl.load(FEATURES + off + 3 * PAD, mask=valid, other=0)
    total = tl.load(FEATURES + off + 4 * PAD, mask=valid, other=0)
    wl = tl.load(FEATURES + off + 5 * PAD, mask=valid, other=1)
    nb = tl.load(NBAR + trait)
    h = tl.load(H + trait * C + c, mask=c < C, other=0)
    if FAST:
        x = (ld * n[:, None]) / nb
        k = (h[None, :] * n[:, None]) / 10000.0
    else:
        x = tl.div_rn(ld * n[:, None], nb)
        k = tl.div_rn(h[None, :] * n[:, None], 10000.0)
    denom = 1.0 + k * tl.maximum(ld + total[:, None], 1.0)
    if FAST:
        w = 1.0 / ((2.0 * denom * denom) * wl[:, None])
    else:
        w = tl.div_rn(1.0, (2.0 * denom * denom) * wl[:, None])
    w = tl.where(valid[:, None], w, 0.0)
    # Packed upper triangle of [spatial,base,all-gene,intercept], then X'y.
    for field in tl.static_range(14):
        if field == 0:
            v = x * x * w
        elif field == 1:
            v = x * b0[:, None] * w
        elif field == 2:
            v = x * b1[:, None] * w
        elif field == 3:
            v = x * w
        elif field == 4:
            v = (b0 * b0)[:, None] * w
        elif field == 5:
            v = (b0 * b1)[:, None] * w
        elif field == 6:
            v = b0[:, None] * w
        elif field == 7:
            v = (b1 * b1)[:, None] * w
        elif field == 8:
            v = b1[:, None] * w
        elif field == 9:
            v = w
        elif field == 10:
            v = x * y[:, None] * w
        elif field == 11:
            v = (b0 * y)[:, None] * w
        elif field == 12:
            v = (b1 * y)[:, None] * w
        else:
            v = y[:, None] * w
        if F64:
            value = tl.sum(v.to(tl.float64), axis=0).to(tl.float32)
        else:
            value = tl.sum(v, axis=0)
        out = ((trait * N_BLOCKS * TILES + tile) * 14 + field) * C + c
        tl.store(OUT + out, value, mask=c < C)


@triton.jit
def _csr_ld_scores(MARKER, PTR, GENE, WEIGHT, OUT, N, ROWS: tl.constexpr, CELLS: tl.constexpr):
    """One owner per output row: no scatter, scratch matrix, or atomic adds."""
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    start = tl.load(PTR + row, mask=row < N, other=0)
    stop = tl.load(PTR + row + 1, mask=row < N, other=0)
    cell = tl.arange(0, CELLS)
    scores = tl.full((ROWS, CELLS), 0.0, tl.float64)
    # Adjacent SNPs tend to load the same genes. Process their original
    # order so marker rows stay hot and no sorting or inverse map is needed.
    width = tl.max(stop - start, axis=0)
    for i in range(0, width, 2):
        for lane in tl.static_range(2):
            entry = start + (i + lane)
            valid = entry < stop
            gene = tl.load(GENE + entry, mask=valid, other=0)
            weight = tl.load(WEIGHT + entry, mask=valid, other=0.0)
            x = tl.load(
                MARKER + gene[:, None] * CELLS + cell[None, :], mask=valid[:, None], other=0.0
            )
            scores += x.to(tl.float64) * weight[:, None].to(tl.float64)
    tl.store(OUT + row[:, None] * CELLS + cell[None, :], scores, mask=row[:, None] < N)


def _multiply_csr(matrix, marker, out):
    rows = 4
    _csr_ld_scores[(triton.cdiv(matrix.shape[0], rows),)](
        marker,
        matrix.crow_indices(),
        matrix.col_indices(),
        matrix.values(),
        out,
        matrix.shape[0],
        rows,
        marker.shape[1],
        num_warps=4,
    )


def _use_direct_csr(sparse, backend):
    """Restrict the measured FP64 path to V100 and short, compact CSR rows."""
    if not isinstance(backend, TorchLDScoreBackend):
        return False
    if os.environ.get("GSMAP_GPU_LDSCORE_BACKEND", "auto").strip().lower() != "auto":
        return False
    return (
        "v100" in torch.cuda.get_device_name(backend.device).lower()
        and ALIGNED_GPU_BATCH_SIZE == 128
        and sparse.indptr.dtype == sparse.indices.dtype == np.int32
        and all(x.flags.c_contiguous for x in (sparse.indptr, sparse.indices, sparse.data))
        and sparse.shape[0] >= 65_536
        and max(sparse.shape) * ALIGNED_GPU_BATCH_SIZE < 2**31
        and sparse.nnz < 2**31 - 256
        and np.diff(sparse.indptr).max() <= 256
    )


class GPUMomentRegression:
    """Returns results and explicit producer owners for the bounded async queue."""

    def __init__(self, sparse, prepared, n_blocks, ld_backend, trait_batch=4):
        design = prepare_moment_design(sparse, prepared, n_blocks)
        self.backend = ld_backend
        self.direct_csr = _use_direct_csr(sparse, ld_backend)
        self.n_blocks = n_blocks
        self.trait_batch = trait_batch
        self.count = len(prepared)
        self.pad = design["positions"].shape[1]
        self.bs, self.bc = 256, 16
        self.tiles = triton.cdiv(int(design["lengths"].max()) // n_blocks, self.bs)
        self.design = {k: torch.as_tensor(v, device=ld_backend.device) for k, v in design.items()}

    def compute(self, marker):
        marker = np.asarray(marker)
        half = self.direct_csr and marker.dtype == np.float16
        marker = np.ascontiguousarray(marker, dtype=np.float16 if half else np.float32)
        if marker.ndim != 2 or marker.shape[0] != self.design["q"].shape[1] or marker.shape[1] < 1:
            raise ValueError("Marker dimensions do not match SNP-gene matrix")
        # Avoid NumPy's scalar half-to-float conversions. With the sign
        # stripped, infinity and NaN are the only binary16 values >= 0x7c00.
        # Torch widens the pinned half buffer to FP32 on the GPU before use.
        finite = (
            np.max(marker.view(np.uint16) & 0x7FFF, initial=0) < 0x7C00
            if half
            else np.isfinite(marker).all()
        )
        if not finite:
            raise ValueError("Non-finite marker scores")
        if self.direct_csr and marker.shape[1] == ALIGNED_GPU_BATCH_SIZE:
            ld, gpu_marker = self.backend.compute_torch(marker, csr_kernel=_multiply_csr)
        else:
            ld, gpu_marker = self.backend.compute_torch(marker)
        p = self.design
        # This small projection must use FP32 products, even if the embedding
        # stage enabled TF32 in the same process. Restore the caller's setting.
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            h = torch.clamp(
                p["numerator"] / (p["q"] @ gpu_marker + p["offset"]), 0, 1
            ).contiguous()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        cells = marker.shape[1]
        results, owners = [], [ld, gpu_marker, h]
        for start in range(0, self.count, self.trait_batch):
            end = min(start + self.trait_batch, self.count)
            output = torch.empty(
                (end - start, self.n_blocks, self.tiles, 14, cells),
                dtype=torch.float32,
                device=self.backend.device,
            )
            tiles = self.n_blocks * self.tiles
            columns = triton.cdiv(cells, self.bc)
            grouped = cells == 128 and tiles % 8 == 0
            grid = (tiles * columns, 1) if grouped else (tiles, columns)
            _moments[(*grid, end - start)](
                ld,
                p["positions"][start:end],
                p["features"][start:end],
                p["lengths"][start:end],
                p["nbar"][start:end],
                h[start:end],
                output,
                cells,
                self.pad,
                self.tiles,
                self.bs,
                self.bc,
                False,
                True,
                self.n_blocks,
                grouped,
                num_warps=4,
                enable_fp_fusion=True,
            )
            results.append(
                finish_moments(
                    self.n_blocks,
                    jax.dlpack.from_dlpack(output),
                    jax.dlpack.from_dlpack(p["nbar"][start:end]),
                )
            )
            if self.count > 16:
                # Hundreds of traits must not retain every SNP-tile workspace
                # across all in-flight cell chunks (several GiB on an 11G GPU).
                jax.block_until_ready(results[-1])
            else:
                owners.append(output)
        return results, owners

    def close(self):
        self.design.clear()
