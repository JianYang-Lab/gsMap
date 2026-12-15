"""CPU four-column LDSC moments with bounded parallel jackknife solves."""

import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import prod
from threading import Lock

import numpy as np
from numba import config as numba_config
from numba import get_num_threads, njit, prange, set_num_threads

from gsMap.config.spatial_ldsc_config import MAX_LDSC_TRAIT_BATCH
from gsMap.spatial_ldsc.backends.cpu_sparse import available_cpu_count
from gsMap.spatial_ldsc.backends.moment_design import gene_hsq, prepare_moment_design

logger = logging.getLogger(__name__)
_MAX_TILE_CELLS = 400
_MOMENT_BUFFER_BYTES = 256 << 20
_BYTES_PER_BLOCK = 14 * np.dtype(np.float64).itemsize  # per trait and spot
_TILE_ROWS = 512


@njit(nogil=True, cache=True)
def _all_finite(marker):
    """Check the contiguous marker once, without a marker-sized boolean temporary."""
    valid = True
    for i in range(marker.size):
        valid &= np.isfinite(marker.flat[i])
    return valid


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
    if n_cells > _MAX_TILE_CELLS:
        raise ValueError("LD batch exceeds the CPU tile width")
    traits = len(lengths)
    terms = np.zeros((traits, n_blocks, 14, n_cells), np.float64)
    for task in prange(traits * n_blocks):
        trait = task // n_blocks
        block = task % n_blocks
        block_size = lengths[trait] // n_blocks
        # A runtime row stride disables SIMD in the unrolled spot loop.
        acc = np.empty((14, _MAX_TILE_CELLS), np.float32)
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


@njit(nogil=True, cache=True, error_model="numpy")
def _solve_group(terms, nbar, out):
    """Vectorize across independent spots; preserve block order in both passes."""
    traits, blocks, _, cells = terms.shape
    for t in range(traits):
        total = np.zeros((14, cells), np.float64)
        mean = np.zeros(cells, np.float64)
        ss = np.zeros(cells, np.float64)
        for b in range(blocks):
            for k in range(14):
                for c in range(cells):
                    total[k, c] += terms[t, b, k, c]
        for b in range(blocks):
            for c in range(cells):
                # Constant field indices avoid a per-spot array allocation and
                # keep the Cholesky solve inside the vectorized loop.
                val = coefficient(
                    (
                        total[0, c] - terms[t, b, 0, c],
                        total[1, c] - terms[t, b, 1, c],
                        total[2, c] - terms[t, b, 2, c],
                        total[3, c] - terms[t, b, 3, c],
                        total[4, c] - terms[t, b, 4, c],
                        total[5, c] - terms[t, b, 5, c],
                        total[6, c] - terms[t, b, 6, c],
                        total[7, c] - terms[t, b, 7, c],
                        total[8, c] - terms[t, b, 8, c],
                        total[9, c] - terms[t, b, 9, c],
                        total[10, c] - terms[t, b, 10, c],
                        total[11, c] - terms[t, b, 11, c],
                        total[12, c] - terms[t, b, 12, c],
                        total[13, c] - terms[t, b, 13, c],
                    )
                )
                delta = val - mean[c]
                mean[c] += delta / (b + 1)
                ss[c] += delta * (val - mean[c])
        for c in range(cells):
            full = coefficient(total[:, c])
            out[t, c, 0] = (blocks * full - (blocks - 1) * mean[c]) / nbar[t]
            out[t, c, 1] = np.sqrt(ss[c] * (blocks - 1) / blocks) / nbar[t]


def _plan_streaming(design, n_rows, n_blocks, workers, indptr=None):
    """Give each worker whole jackknife blocks, balancing sparse and regression work."""
    lengths = design["lengths"]
    if n_rows < 65_536:
        return None
    workers = min(workers, n_blocks)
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
    # Tasks from subsequent groups fill the idle slots even if a particular
    # block is longer. Only abandon tiling for excessive *total* overlap.
    spans = end - first
    if spans.sum() > 1.5 * n_rows:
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


@njit(cache=True, nogil=True, error_model="numpy")
def _stream_moments(
    indptr,
    indices,
    values,
    marker,
    positions,
    lengths,
    features,
    nbar,
    hsq,
    blocks,
    plan,
    terms,
    task,
):
    """One GIL-free task owns complete, disjoint jackknife blocks for a trait group."""
    cells = marker.shape[1]
    traits = len(lengths)
    if cells > _MAX_TILE_CELLS or traits > MAX_LDSC_TRAIT_BATCH:
        raise ValueError("CPU moment group exceeds tile capacity")
    left, right, first, last = plan[task]
    # Workers first-touch their own pages; no serial memset before dispatch.
    terms[:, left:right].fill(0.0)
    cursor = np.empty(traits, np.int64)
    for t in range(traits):
        cursor[t] = left * (lengths[t] // blocks)
    tile = np.empty((_TILE_ROWS, cells), np.float32)
    # Keep all three extents constant. A runtime trait count here disables
    # vectorization of the inner spot loop on both AVX2 and AVX-512.
    scratch = np.empty((MAX_LDSC_TRAIT_BATCH, 14, _MAX_TILE_CELLS), np.float32)
    scratch[:traits].fill(np.float32(0))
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
                _add_rows(scratch[t], tile, positions, features, nbar, hsq, offset, t, start, end)
                if end == boundary:
                    for f in range(14):
                        for c in range(cells):
                            terms[t, block, f, c] += np.float64(scratch[t, f, c])
                            scratch[t, f, c] = np.float32(0)
                start = end
            cursor[t] = finish


def _traits_per_ld_tile(count, batch, threads, n_blocks, chunk_width=_MAX_TILE_CELLS):
    """Reuse one sparse projection for nearby groups, keeping each solve bounded."""
    if count < MAX_LDSC_TRAIT_BATCH:
        return batch
    # Narrow batches (100 spots rounded up to 16 lanes) leave space to
    # share more traits. Wide pools otherwise need more independent tasks.
    target = 16 if threads <= 32 or chunk_width <= 112 else 8
    depth = 3 if threads <= 32 else 6
    limit = _MOMENT_BUFFER_BYTES // (depth * 100 * n_blocks * _BYTES_PER_BLOCK)
    return batch * max(1, min(target, limit, MAX_LDSC_TRAIT_BATCH) // batch)


def _workspace_plan(count, tile_traits, threads, n_blocks, chunk_width):
    """Return the projection queue depth and column strip width within the RAM cap."""
    slots = _MOMENT_BUFFER_BYTES // (min(count, tile_traits) * n_blocks * _BYTES_PER_BLOCK)

    def strip(depth):
        capacity = slots // depth
        aligned = capacity // 16 * 16
        # If the complete batch fits, don't peel a tiny tail just for alignment.
        if aligned < chunk_width <= capacity:
            return chunk_width
        return min(_MAX_TILE_CELLS, aligned or max(1, capacity))

    # Reserve room for a 100-spot strip per projection where possible.
    depth = min(6 if threads > 32 else 3, max(1, slots // 100))
    width = strip(depth)
    if depth == 6 and slots >= 700 and count > depth * tile_traits:
        # Keep a seventh projection in flight to hide the final solve.
        # On wide pools allow narrower strips but no extra passes.
        narrower = strip(depth + 1)
        if narrower >= chunk_width or (
            threads > 96 and (chunk_width - 1) // width == (chunk_width - 1) // narrower
        ):
            return depth + 1, narrower
    return depth, width


class CPUMomentRegression:
    """Stream complete blocks from adjacent batches through one CPU worker pool."""

    def __init__(self, sparse, prepared, n_blocks, threads=None, trait_batch=4, spot_batch=None):
        if not 1 <= trait_batch <= MAX_LDSC_TRAIT_BATCH:
            raise ValueError(f"trait_batch must be 1..{MAX_LDSC_TRAIT_BATCH}")
        self.sparse = sparse
        self.n_blocks = n_blocks
        budget = min(numba_config.NUMBA_NUM_THREADS, available_cpu_count())
        self.threads = budget if threads is None else max(1, min(threads, budget))
        self.design = prepare_moment_design(sparse, prepared, n_blocks, workers=self.threads)
        self.trait_batch = trait_batch
        chunk_width = min(spot_batch or _MAX_TILE_CELLS, _MAX_TILE_CELLS)
        self.tile_traits = _traits_per_ld_tile(
            len(prepared), trait_batch, self.threads, n_blocks, chunk_width
        )
        self.max_pending_groups, self._stripe_width = _workspace_plan(
            len(prepared), self.tile_traits, self.threads, n_blocks, chunk_width
        )
        self._tile_plan = self._plan_groups()
        if self._tile_plan is not None:
            logger.info(
                "Streaming CPU moments: %d traits in %d projection groups "
                "(up to %d traits/projection, %d traits/solve, %d groups in flight)",
                len(prepared),
                len(self._tile_plan),
                self.tile_traits,
                self.trait_batch,
                self.max_pending_groups,
            )
        else:
            logger.info("Materialized CPU moments: small SNP panel or unordered SNP mapping")
        self._pending = deque()
        self._pool = None
        self.output = None

    def _plan_groups(self):
        p, a = self.design, self.sparse
        # With several groups outstanding, keep roughly two tasks per core
        # in the queue. Avoid serial dispatch of hundreds of tiny tasks.
        waves = (2 * self.threads + self.max_pending_groups - 1) // self.max_pending_groups
        tasks = min(self.threads, max(32, (waves + 7) // 8 * 8))

        # A highly divergent pair of SNP masks can make the union of each
        # block much larger than its members. Split only the affected group;
        # a single ordered trait never has overlapping block spans.
        def plan_group(start, stop):
            group = slice(start, stop)
            subset = {k: p[k][group] for k in ("positions", "lengths")}
            plan = _plan_streaming(subset, a.shape[0], self.n_blocks, tasks, a.indptr)
            if plan is not None:
                plans.append((group, plan))
                return True
            if stop - start == 1 or a.shape[0] < 65_536:
                return False
            # Split at an original group boundary before splitting a solve.
            mid = (start + stop) // 2
            if stop - start > self.trait_batch:
                mid = start + max(1, (mid - start) // self.trait_batch) * self.trait_batch
            return plan_group(start, mid) and plan_group(mid, stop)

        plans = []
        count = len(p["lengths"])
        for start in range(0, count, self.tile_traits):
            if not plan_group(start, min(count, start + self.tile_traits)):
                return None
        return plans

    def compute(self, marker):
        """Synchronous entry point for a standalone batch."""
        return self.submit(marker).to_host()

    def submit(self, marker):
        """Keep the caller's marker alive and read-only until its batch completes."""
        from gsMap.spatial_ldsc.backends.regression import RegressionBatch

        marker = np.ascontiguousarray(marker, dtype=np.float32)
        if marker.ndim != 2 or marker.shape[0] != self.sparse.shape[1] or marker.shape[1] < 1:
            raise ValueError("Marker dimensions do not match SNP-gene matrix")
        if not _all_finite(marker):
            raise ValueError("Non-finite marker scores")
        p = self.design
        h = gene_hsq(p, marker)
        result = np.empty((len(p["lengths"]), marker.shape[1], 2), np.float64)

        # Preserve the initializer's full-width matrix product. Split only
        # independent spot columns, never a trait's SNP reductions.
        def stripes():
            width = self._stripe_width if self._tile_plan is not None else _MAX_TILE_CELLS
            for start in range(0, marker.shape[1], width):
                cols = slice(start, start + width)
                yield (
                    np.ascontiguousarray(marker[:, cols]),
                    np.ascontiguousarray(h[:, cols]),
                    result[:, cols],
                )

        futures = []
        if self._tile_plan is not None:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self.threads, thread_name_prefix="ldsc-cpu"
                )
            for x, init, out in stripes():
                for group, plan in self._tile_plan:
                    # The solve publishes only beta/SE to out, so once its
                    # last block returns the moment scratch can be recycled
                    # even if the result itself is still in the writer queue.
                    reuse = len(self._pending) >= self.max_pending_groups
                    buffer = self._drain_group() if reuse else None
                    shape = (group.stop - group.start, self.n_blocks, 14, x.shape[1])
                    size = prod(shape)
                    if buffer is None or buffer.size < size:
                        buffer = np.empty(size, np.float64)
                    terms = buffer[:size].reshape(shape)
                    tasks = self._submit_group(x, init, group, plan, out[group], terms)
                    self._pending.append((tasks, buffer))
                    futures.extend(tasks)
        else:
            # Small/unordered designs use a shared dense buffer and Numba's
            # own parallel loop, never concurrently with the block pool.
            old = get_num_threads()
            try:
                set_num_threads(self.threads)
                for x, init, out in stripes():
                    self._materialized_regression(x, init, out)
            finally:
                set_num_threads(old)
        return RegressionBatch(
            [result.transpose(0, 2, 1)], validate_moments=True, cpu_futures=futures
        )

    def _drain_group(self):
        tasks, buffer = self._pending.popleft()
        for task in tasks:
            task.result()
        return buffer

    def _submit_group(self, marker, h, group, plan, out, terms):
        p, a = self.design, self.sparse
        lengths = p["lengths"][group]
        nbar = p["nbar"][group]
        args = (
            a.indptr,
            a.indices,
            a.data,
            marker,
            p["positions"][group],
            lengths,
            p["features"][group],
            nbar,
            h[group],
            self.n_blocks,
            plan,
            terms,
        )
        remaining = len(plan)
        lock = Lock()

        def run(task):
            nonlocal remaining
            _stream_moments(*args, task)
            # Only the last successful task solves the group. No worker waits
            # on another future, including when the pool has just one thread.
            with lock:
                remaining -= 1
                if remaining:
                    return
            # Adjacent groups may have consumed the same LD tile. They
            # retain their own trait parameters and independent solves.
            for start in range(0, len(lengths), self.trait_batch):
                rows = slice(start, start + self.trait_batch)
                _solve_group(terms[rows], nbar[rows], out[rows])

        return [self._pool.submit(run, task) for task in range(len(plan))]

    def _materialized_regression(self, marker, h, result):
        a, p = self.sparse, self.design
        shape = (a.shape[0], marker.shape[1])
        if self.output is None or self.output.shape != shape:
            self.output = np.empty(shape, np.float32)
        sparse_out(a.indptr, a.indices, a.data, marker, self.output)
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
            _solve_group(terms, p["nbar"][start:end], result[start:end])

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self._pending.clear()
        self.output = None
