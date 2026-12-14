"""Isolated plotting jobs. Keep the analysis stack out of spawned workers."""

import gc
import os
from pathlib import Path

import numpy as np


def _render_single_sample_gene_plot_task(task_data: dict):
    """
    Parallel task to render single-sample Expression or GSS plot.
    Creates a single plot for one gene in one sample.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    gene = task_data["gene"]
    sample_name = task_data["sample_name"]
    plot_type = task_data["plot_type"]
    coords = task_data["coords"]
    values = task_data["values"]
    output_path = Path(task_data["output_path"])
    fig_width = task_data.get("fig_width", 6.0)
    dpi = task_data.get("dpi", 150)

    if coords is None or values is None or len(coords) == 0:
        raise ValueError(f"No data for {gene} in {sample_name}")

    vmin = 0
    with np.errstate(all="ignore"):
        non_nan_values = values[np.isfinite(values)] if len(values) > 0 else np.array([])
        vmax = np.percentile(non_nan_values, 99.5) if len(non_nan_values) > 0 else 1.0

    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1.0

    canvas = task_data.get("_canvas")
    if canvas is not None and canvas:
        fig, ax, scatter, cbar, layer = canvas
        # Axes.scatter casts numeric colors to float64 on creation. Preserve
        # that cast when reusing the artist at colormap bin boundaries.
        scatter.set_array(np.asarray(values, dtype=float))
        scatter.set_clim(vmin, vmax)
    else:
        custom_colors = [
            "#313695",
            "#4575b4",
            "#74add1",
            "#abd9e9",
            "#e0f3f8",
            "#fee090",
            "#fdae61",
            "#f46d43",
            "#d73027",
        ]
        custom_cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", custom_colors)

        fig, ax = plt.subplots(figsize=(fig_width, fig_width))

        from gsMap.report.visualize import estimate_matplotlib_scatter_marker_size

        geometry = task_data.get("geometry", {})
        point_size = estimate_matplotlib_scatter_marker_size(ax, coords, **geometry)
        point_size = min(max(point_size, 1), 200)

        scatter = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=values,
            cmap=custom_cmap,
            s=point_size,
            vmin=vmin,
            vmax=vmax,
            marker="o",
            edgecolors="none",
            rasterized=True,
        )

        if task_data.get("plot_origin", "upper") == "upper":
            ax.invert_yaxis()

        ax.axis("off")
        ax.set_aspect("equal")

        cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        layer = scatter
        if canvas is not None and len(coords) >= 4096 and task_data.get("_reuse_markers"):
            from gsMap.report.agg_markers import CachedMarkerLayer

            layer = ax.add_artist(CachedMarkerLayer(scatter))
        if canvas is not None:
            canvas.extend((fig, ax, scatter, cbar, layer))
    cbar.set_label("Expression" if plot_type == "exp" else "GSS", fontsize=10)
    ax.set_title(
        f"{gene} - {'Expression' if plot_type == 'exp' else 'GSS'}",
        fontsize=12,
        fontweight="bold",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp.png")
    temporary.unlink(missing_ok=True)
    try:
        # A scatter is clipped to its axes and cannot enlarge the tight bbox.
        # Lay out labels/colorbar without drawing millions of markers twice.
        fig.set_dpi(dpi)
        layer.set_visible(False)
        # get_tightbbox updates the tick labels and axes geometry itself.
        # This fixed layout has no constrained-layout pass to run before it.
        if fig.get_layout_engine() is not None:
            fig.draw_without_rendering()
        tight_bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(
            matplotlib.rcParams["savefig.pad_inches"]
        )
        layer.set_visible(True)
        fig.savefig(
            temporary,
            dpi=dpi,
            bbox_inches=tight_bbox,
            facecolor="white",
            pil_kwargs={"compress_level": 1},
        )
        os.replace(temporary, output_path)
    finally:
        if canvas is None:
            plt.close(fig)
        temporary.unlink(missing_ok=True)
    return True


def _render_single_sample_gene_pair_task(task_data: dict):
    """Render expression and GSS once for a unique sample-gene pair."""

    common = {
        "_canvas": task_data.get("_canvas"),
        "_reuse_markers": task_data.get("_reuse_markers", False),
        "gene": task_data["gene"],
        "sample_name": task_data["sample_name"],
        "coords": task_data["coords"],
        "plot_origin": task_data.get("plot_origin", "upper"),
        "fig_width": task_data.get("fig_width", 6.0),
        "dpi": task_data.get("dpi", 150),
        "geometry": task_data.get("geometry", {}),
    }
    _render_single_sample_gene_plot_task(
        {
            **common,
            "plot_type": "exp",
            "values": task_data["exp_values"],
            "output_path": task_data["exp_output_path"],
        }
    )
    _render_single_sample_gene_plot_task(
        {
            **common,
            "plot_type": "gss",
            "values": task_data["gss_values"],
            "output_path": task_data["gss_output_path"],
        }
    )
    return True


def _render_sample_gene_batch_task(task_data: dict):
    """Send shared coordinates once per gene batch, not once per figure pair."""
    # Axes, coordinates, colour map and marker size are shared within a
    # sample batch. Never reuse an artist whose offsets were masked by NaNs.
    reusable = (
        np.isfinite(task_data["coords"]).all()
        and np.isfinite(task_data["expression"]).all()
        and np.isfinite(task_data["markers"]).all()
    )
    canvas = [] if reusable else None
    try:
        for index, request in enumerate(task_data["requests"]):
            _render_single_sample_gene_pair_task(
                {
                    **request,
                    "_canvas": canvas,
                    "_reuse_markers": len(task_data["requests"]) >= 4,
                    "coords": task_data["coords"],
                    "geometry": task_data["geometry"],
                    "plot_origin": task_data["plot_origin"],
                    "fig_width": task_data.get("fig_width", 6.0),
                    "dpi": task_data.get("dpi", 150),
                    "exp_values": task_data["expression"][:, index],
                    "gss_values": task_data["markers"][:, index],
                }
            )
    finally:
        if canvas:
            import matplotlib.pyplot as plt

            plt.close(canvas[0])
        gc.collect(0)
    return True
