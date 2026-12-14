"""CPU four-column LDSC moments with bounded parallel jackknife solves."""

import numpy as np
from numba import config as numba_config
from numba import get_num_threads, njit, prange, set_num_threads

from gsMap.spatial_ldsc.backends.cpu_sparse import available_cpu_count
from gsMap.spatial_ldsc.backends.moment_design import gene_hsq, prepare_moment_design

_MAX_TILE_CELLS = 400
_TILE_ROWS = 512


@njit(inline="always")
def _row_parameters(spatial, positions, features, offset, trait, row):
    """Bind one SNP's LD row and scalar annotations outside the cell loop."""
    values = spatial[positions[trait, row] - offset]
    f = features[trait]
    return values, f[0, row], f[1, row], f[2, row], f[3, row], f[4, row], f[5, row]


@njit(inline="always")
def _row_terms(params, cell, h, nbar):
    """Packed X'WX (upper triangle) and X'Wy, with a unit intercept.

    The design, LD and h are all float32. Parentheses preserve the original
    multiplication order; in particular (x * weight) * b0 is not (x * b0) * weight.
    """
    values, n, b0, b1, y, total, wld = params
    value = values[cell]
    ld = max(value + total, np.float32(1))
    c = h * n / np.float32(10000)
    term = np.float32(1) + c * ld
    weight = np.float32(1) / (np.float32(2) * (term * term) * wld)
    x = value * n / nbar
    wx = x * weight
    return (
        x * x * weight,
        wx * b0,
        wx * b1,
        wx,
        weight * (b0 * b0),
        weight * (b0 * b1),
        weight * b0,
        weight * (b1 * b1),
        weight * b1,
        weight,
        wx * y,
        weight * (b0 * y),
        weight * (b1 * y),
        weight * y,
    )


@njit(inline="always")
def _add_rows(acc, spatial, positions, features, nbar, hsq, offset, trait, begin, end):
    """Accumulate rows in the original order for both memory layouts."""
    n_cells = spatial.shape[1]
    # Update each of the 14 accumulators once per eight SNPs, always left to
    # right. Never cross a partial-sum, jackknife block or tile boundary.
    # Constant tuple indices are deliberate: a dynamic loop over fields
    # makes Numba materialize the tuples instead of vectorizing over cells.
    limit = begin + (end - begin) // 8 * 8
    for row in range(begin, limit, 8):
        p0 = _row_parameters(spatial, positions, features, offset, trait, row)
        p1 = _row_parameters(spatial, positions, features, offset, trait, row + 1)
        p2 = _row_parameters(spatial, positions, features, offset, trait, row + 2)
        p3 = _row_parameters(spatial, positions, features, offset, trait, row + 3)
        p4 = _row_parameters(spatial, positions, features, offset, trait, row + 4)
        p5 = _row_parameters(spatial, positions, features, offset, trait, row + 5)
        p6 = _row_parameters(spatial, positions, features, offset, trait, row + 6)
        p7 = _row_parameters(spatial, positions, features, offset, trait, row + 7)
        for cell in range(n_cells):
            a = _row_terms(p0, cell, hsq[trait, cell], nbar[trait])
            b = _row_terms(p1, cell, hsq[trait, cell], nbar[trait])
            c = _row_terms(p2, cell, hsq[trait, cell], nbar[trait])
            d = _row_terms(p3, cell, hsq[trait, cell], nbar[trait])
            e = _row_terms(p4, cell, hsq[trait, cell], nbar[trait])
            f = _row_terms(p5, cell, hsq[trait, cell], nbar[trait])
            g = _row_terms(p6, cell, hsq[trait, cell], nbar[trait])
            h = _row_terms(p7, cell, hsq[trait, cell], nbar[trait])
            acc[0, cell] = acc[0, cell] + a[0] + b[0] + c[0] + d[0] + e[0] + f[0] + g[0] + h[0]
            acc[1, cell] = acc[1, cell] + a[1] + b[1] + c[1] + d[1] + e[1] + f[1] + g[1] + h[1]
            acc[2, cell] = acc[2, cell] + a[2] + b[2] + c[2] + d[2] + e[2] + f[2] + g[2] + h[2]
            acc[3, cell] = acc[3, cell] + a[3] + b[3] + c[3] + d[3] + e[3] + f[3] + g[3] + h[3]
            acc[4, cell] = acc[4, cell] + a[4] + b[4] + c[4] + d[4] + e[4] + f[4] + g[4] + h[4]
            acc[5, cell] = acc[5, cell] + a[5] + b[5] + c[5] + d[5] + e[5] + f[5] + g[5] + h[5]
            acc[6, cell] = acc[6, cell] + a[6] + b[6] + c[6] + d[6] + e[6] + f[6] + g[6] + h[6]
            acc[7, cell] = acc[7, cell] + a[7] + b[7] + c[7] + d[7] + e[7] + f[7] + g[7] + h[7]
            acc[8, cell] = acc[8, cell] + a[8] + b[8] + c[8] + d[8] + e[8] + f[8] + g[8] + h[8]
            acc[9, cell] = acc[9, cell] + a[9] + b[9] + c[9] + d[9] + e[9] + f[9] + g[9] + h[9]
            acc[10, cell] = (
                acc[10, cell] + a[10] + b[10] + c[10] + d[10] + e[10] + f[10] + g[10] + h[10]
            )
            acc[11, cell] = (
                acc[11, cell] + a[11] + b[11] + c[11] + d[11] + e[11] + f[11] + g[11] + h[11]
            )
            acc[12, cell] = (
                acc[12, cell] + a[12] + b[12] + c[12] + d[12] + e[12] + f[12] + g[12] + h[12]
            )
            acc[13, cell] = (
                acc[13, cell] + a[13] + b[13] + c[13] + d[13] + e[13] + f[13] + g[13] + h[13]
            )

    for row in range(limit, end):
        p0 = _row_parameters(spatial, positions, features, offset, trait, row)
        for cell in range(n_cells):
            a = _row_terms(p0, cell, hsq[trait, cell], nbar[trait])
            acc[0, cell] += a[0]
            acc[1, cell] += a[1]
            acc[2, cell] += a[2]
            acc[3, cell] += a[3]
            acc[4, cell] += a[4]
            acc[5, cell] += a[5]
            acc[6, cell] += a[6]
            acc[7, cell] += a[7]
            acc[8, cell] += a[8]
            acc[9, cell] += a[9]
            acc[10, cell] += a[10]
            acc[11, cell] += a[11]
            acc[12, cell] += a[12]
            acc[13, cell] += a[13]


@njit(nogil=True, parallel=True, cache=True)
def accumulate_partial(spatial, positions, lengths, features, nbar, hsq, n_blocks, partial=128):
    n_cells = spatial.shape[1]
    traits = len(lengths)
    terms = np.zeros((traits, n_blocks, 14, n_cells), np.float64)
    for task in prange(traits * n_blocks):
        trait = task // n_blocks
        block = task % n_blocks
        block_size = lengths[trait] // n_blocks
        acc = np.empty((14, n_cells), np.float32)
        for lo in range(block * block_size, (block + 1) * block_size, partial):
            for f in range(14):
                for c in range(n_cells):
                    acc[f, c] = np.float32(0)
            _add_rows(
                acc,
                spatial,
                positions,
                features,
                nbar,
                hsq,
                0,
                trait,
                lo,
                min(lo + partial, (block + 1) * block_size),
            )
            for f in range(14):
                for c in range(n_cells):
                    terms[trait, block, f, c] += np.float64(acc[f, c])
    return terms


@njit(inline="always", error_model="numpy")
def coefficient(v):
    # Cholesky of the symmetric 4x4 normal equation; only beta[0] is needed.
    a = np.sqrt(v[0])
    b = v[1] / a
    c = v[2] / a
    d = v[3] / a
    e = np.sqrt(v[4] - b * b)
    f = (v[5] - c * b) / e
    g = (v[6] - d * b) / e
    h = np.sqrt(v[7] - c * c - f * f)
    i = (v[8] - d * c - g * f) / h
    j = np.sqrt(v[9] - d * d - g * g - i * i)
    u = v[10] / a
    vv = (v[11] - b * u) / e
    w = (v[12] - c * u - f * vv) / h
    z = (v[13] - d * u - g * vv - i * w) / j
    x3 = z / j
    x2 = (w - i * x3) / h
    x1 = (vv - f * x2 - g * x3) / e
    return (u - b * x1 - c * x2 - d * x3) / a


@njit(nogil=True, parallel=True, cache=True, error_model="numpy")
def solve_parallel(terms, nbar):
    traits, blocks, _, cells = terms.shape
    out = np.empty((traits, cells, 2), np.float64)
    for task in prange(traits * cells):
        t = task // cells
        c = task % cells
        total = np.zeros(14, np.float64)
        deleted = np.empty(14, np.float64)
        for b in range(blocks):
            for k in range(14):
                total[k] += terms[t, b, k, c]
        full = coefficient(total)
        mean = 0.0
        ss = 0.0
        for b in range(blocks):
            for k in range(14):
                deleted[k] = total[k] - terms[t, b, k, c]
            val = coefficient(deleted)
            delta = val - mean
            mean += delta / (b + 1)
            ss += delta * (val - mean)
        out[t, c, 0] = (blocks * full - (blocks - 1) * mean) / nbar[t]
        out[t, c, 1] = np.sqrt(ss * (blocks - 1) / blocks) / nbar[t]
    return out


def _plan_streaming(design, n_rows, n_blocks, workers, trait_batch, indptr=None):
    """Give each worker whole jackknife blocks, balancing sparse and regression work."""
    lengths = design["lengths"]
    if n_rows < 65_536 or len(lengths) > trait_batch or n_blocks < workers:
        return None
    first = np.full(n_blocks, n_rows, dtype=np.int64)
    end = np.zeros(n_blocks, dtype=np.int64)
    for positions, size in zip(design["positions"], lengths, strict=True):
        rows = positions[:size]
        if np.any(rows[1:] <= rows[:-1]):
            return None
        block_size = size // n_blocks
        np.minimum(first, rows[::block_size], out=first)
        np.maximum(end, rows[block_size - 1 :: block_size].astype(np.int64) + 1, out=end)

    boundaries = np.arange(workers + 1, dtype=np.int64) * n_blocks // workers
    if indptr is not None and workers > 1:
        # One shared sparse product plus 14 per-trait moment updates per SNP.
        # Target the nearest block boundary to an equal share of that work.
        edges = np.append(first, end[-1])
        work = indptr[edges].astype(np.int64) - indptr[edges[0]]
        work += np.arange(n_blocks + 1) * (14 * sum(lengths) // n_blocks)
        cuts = np.searchsorted(work[:-1] + work[1:], np.linspace(0, 2 * work[-1], workers + 1))
        if np.all(np.diff(cuts) > 0) and np.max(np.diff(work[cuts])) < np.max(
            np.diff(work[boundaries])
        ):
            boundaries = cuts

    first = first[boundaries[:-1]]
    end = end[boundaries[1:] - 1]
    # Very different trait masks could repeatedly compute the same LD rows.
    # Prefer the full shared product for those panels or unbalanced tasks.
    spans = end - first
    if spans.sum() > 1.15 * n_rows or spans.max() * workers > 1.5 * n_rows:
        return None
    return np.column_stack((boundaries[:-1], boundaries[1:], first, end))


@njit(nogil=True, cache=True)
def _fill_ld_tile(indptr, indices, values, marker, tile, start, end):
    """Keep four consecutive additions in registers without reordering them."""
    for row in range(start, end):
        dest = row - start
        first, stop = indptr[row], indptr[row + 1]
        middle = first + (stop - first) // 4 * 4
        for c in range(marker.shape[1]):
            tile[dest, c] = np.float32(0)
        for j in range(first, middle, 4):
            g0, g1, g2, g3 = indices[j], indices[j + 1], indices[j + 2], indices[j + 3]
            w0, w1, w2, w3 = values[j], values[j + 1], values[j + 2], values[j + 3]
            for c in range(marker.shape[1]):
                value = tile[dest, c] + w0 * marker[g0, c]
                value += w1 * marker[g1, c]
                value += w2 * marker[g2, c]
                tile[dest, c] = value + w3 * marker[g3, c]
        for j in range(middle, stop):
            g, w = indices[j], values[j]
            for c in range(marker.shape[1]):
                tile[dest, c] += w * marker[g, c]


@njit(nogil=True, parallel=True, cache=True)
def sparse_out(indptr, indices, values, marker, out):
    """Materialize LD once when traits cannot share a bounded tile."""
    rows = len(indptr) - 1
    for block in prange((rows + _TILE_ROWS - 1) // _TILE_ROWS):
        start = block * _TILE_ROWS
        end = min(rows, start + _TILE_ROWS)
        _fill_ld_tile(indptr, indices, values, marker, out[start:end], start, end)


@njit(nogil=True, parallel=True, cache=True)
def _stream_moments(
    indptr, indices, values, marker, positions, lengths, features, nbar, hsq, blocks, plan
):
    """Stream a bounded SNP tile through all traits sharing a block range."""
    cells = marker.shape[1]
    if cells > _MAX_TILE_CELLS:
        raise ValueError("Marker batch exceeds the CPU tile width")
    traits = len(lengths)
    terms = np.zeros((traits, blocks, 14, cells), np.float64)
    for task in prange(len(plan)):
        left, right, first, last = plan[task]
        cursor = np.empty(traits, np.int64)
        for t in range(traits):
            cursor[t] = left * (lengths[t] // blocks)
        tile = np.empty((_TILE_ROWS, cells), np.float32)
        # Fixed stride lets LLVM vectorize this reduction, including short tails.
        scratch = np.zeros((traits, 14, _MAX_TILE_CELLS), np.float32)
        for offset in range(first, last, _TILE_ROWS):
            limit = min(offset + _TILE_ROWS, last)
            _fill_ld_tile(indptr, indices, values, marker, tile, offset, limit)
            for t in range(traits):
                size = lengths[t] // blocks
                start = cursor[t]
                finish = start + np.searchsorted(positions[t, start : right * size], limit)
                while start < finish:
                    block = start // size
                    # The reference reduces 128 consecutive float32 terms,
                    # then adds them to float64. Tile edges must not change
                    # where a partial sum ends, even across missing SNPs.
                    boundary = min((block + 1) * size, start + 128 - (start % size) % 128)
                    end = min(boundary, finish)
                    _add_rows(
                        scratch[t], tile, positions, features, nbar, hsq, offset, t, start, end
                    )
                    if end == boundary:
                        for f in range(14):
                            for c in range(cells):
                                terms[t, block, f, c] += np.float64(scratch[t, f, c])
                                scratch[t, f, c] = np.float32(0)
                    start = end
                cursor[t] = finish
    return terms


class CPUMomentRegression:
    """Synchronous shared-LD backend; buffers never escape to asynchronous users."""

    def __init__(self, sparse, prepared, n_blocks, threads=1, trait_batch=4):
        self.sparse = sparse
        self.design = prepare_moment_design(sparse, prepared, n_blocks)
        self.n_blocks = n_blocks
        self.threads = max(1, min(threads, numba_config.NUMBA_NUM_THREADS, available_cpu_count()))
        self.trait_batch = trait_batch
        self._tile_plan = _plan_streaming(
            self.design, sparse.shape[0], n_blocks, self.threads, trait_batch, sparse.indptr
        )
        self.output = None

    def compute(self, marker):
        marker = np.ascontiguousarray(marker, dtype=np.float32)
        if marker.ndim != 2 or marker.shape[0] != self.sparse.shape[1] or marker.shape[1] < 1:
            raise ValueError("Marker dimensions do not match SNP-gene matrix")
        if not np.isfinite(marker).all():
            raise ValueError("Non-finite marker scores")
        old = get_num_threads()
        try:
            set_num_threads(self.threads)
            a = self.sparse
            p = self.design
            h = gene_hsq(p, marker)
            if self._tile_plan is not None and marker.shape[1] <= _MAX_TILE_CELLS:
                self.output = None
                terms = _stream_moments(
                    a.indptr,
                    a.indices,
                    a.data,
                    marker,
                    p["positions"],
                    p["lengths"],
                    p["features"],
                    p["nbar"],
                    h,
                    self.n_blocks,
                    self._tile_plan,
                )
                result = solve_parallel(terms, p["nbar"]).transpose(0, 2, 1)
            else:
                result = self._materialized_regression(marker, h)
            if not np.isfinite(result).all() or np.any(result[:, 1] <= 0):
                from gsMap.spatial_ldsc.backends.regression import invalid_moments_error

                raise invalid_moments_error(result)
            return result
        finally:
            set_num_threads(old)

    def _materialized_regression(self, marker, h):
        a, p = self.sparse, self.design
        shape = (a.shape[0], marker.shape[1])
        if self.output is None or self.output.shape != shape:
            self.output = np.empty(shape, np.float32)
        sparse_out(a.indptr, a.indices, a.data, marker, self.output)
        values = []
        for start in range(0, len(p["lengths"]), self.trait_batch):
            end = start + self.trait_batch
            terms = accumulate_partial(
                self.output,
                p["positions"][start:end],
                p["lengths"][start:end],
                p["features"][start:end],
                p["nbar"][start:end],
                h[start:end],
                self.n_blocks,
                128,
            )
            values.append(solve_parallel(terms, p["nbar"][start:end]))
        return np.concatenate(values, axis=0).transpose(0, 2, 1)

    def close(self):
        self.output = None
