"""Reuse antialiased marker coverage across diagnostic plots of one sample.

The same solid circles are recolored many times. Render them once into
separate squares, preserving fractional pixel positions. Replay the alpha
masks in observation order, never dropping or merging overlapping spots.
Only the unchanging interior is cached. Agg handles the clip boundary.
"""

import logging

import numpy as np
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.transforms import IdentityTransform
from numba import njit

logger = logging.getLogger(__name__)


@njit(cache=True, nogil=True)
def _paint(frame, origin, coverage, rgb, left, bottom, right, top):
    """Source-over on opaque Agg pixels, with Agg's integer rounding."""
    side = coverage.shape[1]
    for i in range(len(origin)):
        for dy in range(side):
            y = origin[i, 1] + dy
            if y < bottom or y >= top:
                continue
            row = len(frame) - 1 - y
            for dx in range(side):
                alpha = int(coverage[i, dy, dx])
                if alpha == 0:
                    continue
                x = origin[i, 0] + dx
                if x < left or x >= right:
                    continue
                for k in range(3):
                    color = int(rgb[i, k])
                    if alpha < 255:
                        old = int(frame[row, x, k])
                        color = (color * 256 * alpha + old * 255 * (256 - alpha)) // (
                            65280 + alpha
                        )
                    frame[row, x, k] = color


class _ScatterRenderer:
    """Delegate everything except this one collection to the real renderer."""

    def __init__(self, renderer, cache):
        self.renderer = renderer
        self.cache = cache

    def __getattr__(self, name):
        return getattr(self.renderer, name)

    def draw_path_collection(self, *args, **kwargs):
        renderer, cache = self.renderer, self.cache
        # Matplotlib 3.11 passes hatchcolors even for solid circles and
        # probes the renderer with an empty path list before the real draw.
        # Hatch colors have no effect without a hatch pattern.
        if len(args) != 13 or kwargs.keys() - {"hatchcolors"} or args[0].get_hatch():
            return renderer.draw_path_collection(*args, **kwargs)
        gc, master, paths, scales, points, transform, colors, edges, *options = args
        clip = gc.get_clip_rectangle()
        if (
            clip is None
            or gc.get_clip_path()[0] is not None
            or len(paths) != 1
            or len(scales) != 1
            or len(edges)
            or len(colors) != len(points)
            or not (colors[:, 3] == 1).all()
            or not transform.is_affine
            or not isinstance(master, IdentityTransform)
        ):
            return renderer.draw_path_collection(*args, **kwargs)
        frame = np.asarray(renderer.buffer_rgba())
        # Colorbar tick labels can widen the PNG without moving the axes.
        # Only the locations inside the clip rectangle affect coverage.
        signature = (
            len(points),
            tuple(clip.extents),
            scales.tobytes(),
            transform.get_matrix().tobytes(),
        )
        if cache.signature is not None and cache.signature != signature:
            return renderer.draw_path_collection(*args)
        first = cache.signature is None
        if first:
            half = int(np.ceil(scales[0, 0, 0] / 2)) + 1
            side = 2 * half
            size = int(np.ceil(np.sqrt(len(points))))
            # Bound the temporary RGBA sheet to 32 MiB per worker.
            if (side * size) ** 2 > 8 << 20:
                cache.disabled = True
                return renderer.draw_path_collection(*args)
            xy = np.asarray(transform.transform(points))
            if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 2**30:
                cache.disabled = True
                return renderer.draw_path_collection(*args)
            cache.origin = np.floor(xy).astype(np.int32) - half
            shifted = xy - cache.origin
            index = np.arange(len(points))
            shifted[:, 0] += side * (index % size)
            shifted[:, 1] += side * (index // size)
            sheet = RendererAgg(side * size, side * size, renderer.dpi)
            sheet.draw_path_collection(
                sheet.new_gc(),
                master,
                paths,
                scales,
                shifted,
                IdentityTransform(),
                colors,
                edges,
                *options,
            )
            # Agg buffers start at the top; display coordinates start at the bottom.
            alpha = np.asarray(sheet.buffer_rgba())[::-1, :, 3]
            cache.coverage = (
                alpha.reshape(size, side, size, side)
                .transpose(0, 2, 1, 3)
                .reshape(-1, side, side)
                .copy()
            )
            cache.signature = signature
            original = frame.copy()

        side = cache.coverage.shape[1]
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = np.rint(clip.extents).astype(int)
        left, bottom = max(x0 + side, 0), max(y0 + side, 0)
        right, top = min(x1 - side, width), min(y1 - side, height)
        inner = frame[height - top : height - bottom, left:right]
        if left >= right or bottom >= top or not (inner[:, :, 3] == 255).all():
            cache.disabled = True
            return renderer.draw_path_collection(*args)

        # Clipping can change coverage by one level near a fractional axis edge.
        # Keep Agg's own pixels there, then replay *all* spots inside the frame.
        x, y = cache.origin.T
        edge = (x < left) | (y < bottom) | (x + side > right) | (y + side > top)
        if edge.any():
            saved = inner.copy()
            renderer.draw_path_collection(
                gc, master, paths, scales, points[edge], transform, colors[edge], edges, *options
            )
            inner[:] = saved

        rgb = (colors[:, :3] * 255 + 0.5).astype(np.uint8)
        _paint(frame, cache.origin, cache.coverage, rgb, left, bottom, right, top)
        if first:
            # A changed Agg blending implementation must never silently
            # change the figures. Publish the reference for the first plot.
            replay = frame.copy()
            frame[:] = original
            renderer.draw_path_collection(*args)
            if not np.array_equal(frame, replay):
                cache.disabled = True
                logger.debug("Using the regular Agg renderer: first marker raster differed")


class CachedMarkerLayer(Artist):
    """A batch-local artist for the standard fixed-size opaque scatter only."""

    def __init__(self, scatter):
        super().__init__()
        self.scatter = scatter
        self.signature = None
        self.disabled = False
        self.set_zorder(scatter.get_zorder())
        self.set_in_layout(False)
        scatter.set_visible(False)

    def draw(self, renderer):
        if not self.get_visible():
            return
        self.scatter.set_visible(True)
        try:
            if not self.disabled and isinstance(renderer, RendererAgg):
                renderer = _ScatterRenderer(renderer, self)
            self.scatter.draw(renderer)
        finally:
            self.scatter.set_visible(False)
