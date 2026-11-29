"""Draw the DESI and previously published candidate map in the paper layout."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import numpy as np


RA_CENTRE_DEG = 180.0
FIGURE_DPI = 600
EXPORT_TOP_MARGIN_IN = 0.35
EXPORT_BOTTOM_MARGIN_IN = 0.16
EXPORT_SIDE_MARGIN_IN = 0.16
DECLINATION_LABEL_PAD_PT = 6
FOOTPRINT_COLORS = {"WIDE": "#b7d5e8", "DEEP": "#8176ae"}
DARK_GREY = "#555555"
LIGHT_GREY = "#969696"
# Marker, face colour, opacity, marker area and outline area (pt²).
POINT_STYLES = {
    "PUBLISHED": ("^", DARK_GREY, 1.0, 14, 54),
    "DESI_NO_FLAG": ("o", DARK_GREY, 1.0, 7, 32),
    "DESI_POSSIBLE": ("o", LIGHT_GREY, 0.60, 7, 32),
}


def draw_map(rows, polygons, outdir):
    """Export PDF, PNG and SVG, and return the measured figure layout in inches."""
    categories = np.array([row["PLOT_CATEGORY"] for row in rows])
    inside = np.array([row["IN_DR1_VIS_MOSAIC"] for row in rows])
    if inside.dtype != np.bool_:
        raise ValueError("IN_DR1_VIS_MOSAIC must contain boolean coverage results")
    unknown = set(categories).difference(POINT_STYLES)
    if unknown:
        raise ValueError(f"Unknown plot categories: {sorted(unknown)}")

    ra = np.array([float(row["RA_DEG"]) for row in rows])
    dec = np.array([float(row["DEC_DEG"]) for row in rows])
    longitude = np.deg2rad((RA_CENTRE_DEG - ra + 180) % 360 - 180)
    latitude = np.deg2rad(dec)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.linewidth": 0.8, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(13.6, 8.2), facecolor="white")
    ax = fig.add_axes([0.065, 0.20, 0.89, 0.65], projection="mollweide")
    ax.set_facecolor("#fbfcfd")
    for mode, color in FOOTPRINT_COLORS.items():
        projected = [ax.transProjection.transform(poly) for poly in polygons[mode]]
        ax.add_collection(PolyCollection(
            projected, facecolor=color, edgecolor="none", linewidth=0, antialiased=False,
            zorder=1, transform=ax.transAffine + ax.transAxes, gid="footprint_" + mode.lower(),
        ))
    for category, (marker, color, alpha, point_area, outline_area) in POINT_STYLES.items():
        selected = categories == category
        covered = selected & inside
        ax.scatter(
            longitude[selected], latitude[selected], s=point_area, c=color, marker=marker,
            alpha=alpha, linewidths=0, zorder=3, gid="candidates_" + category.lower(),
        )
        ax.scatter(
            longitude[covered], latitude[covered], s=outline_area, marker=marker,
            facecolors="none", edgecolors=color, linewidths=1.15, zorder=5,
            gid="coverage_" + category.lower(),
        )

    ticks = np.arange(-150, 151, 30)
    ax.set_xticks(np.deg2rad(ticks))
    ax.set_xticklabels(
        [f"{int((RA_CENTRE_DEG - tick) % 360)}°" for tick in ticks],
        fontsize=9, color="#52606a",
    )
    ax.set_yticks(np.deg2rad(np.arange(-60, 61, 30)))
    ax.set_yticklabels(["−60°", "−30°", "0°", "30°", "60°"], fontsize=9, color="#52606a")
    ax.grid(color="#84929c", alpha=0.28, lw=0.55)
    ax.spines["geo"].set_edgecolor("#79848c")
    ra_label = fig.text(0.5, 0.178, "Right ascension (ICRS; increasing to the left)",
                        ha="center", va="center")
    dec_label = ax.set_ylabel("Declination (ICRS)", labelpad=DECLINATION_LABEL_PAD_PT)

    coverage_handles = [Patch(facecolor=color, edgecolor="none") for color in FOOTPRINT_COLORS.values()]
    coverage_handles.append(Line2D(
        [], [], marker="o", color="none", markerfacecolor="none", markeredgecolor="#455761",
        markeredgewidth=1.15, markersize=6,
    ))
    published_symbol = Line2D(
        [], [], marker="^", color="none", markerfacecolor=DARK_GREY, markeredgewidth=0, markersize=5,
    )
    desi_symbols = tuple(
        Line2D([], [], marker="o", color="none", markerfacecolor=color, markeredgewidth=0,
               markersize=4, alpha=alpha)
        for category, (_, color, alpha, _, _) in POINT_STYLES.items() if category.startswith("DESI_")
    )
    groups = [
        (0.19, coverage_handles,
         ["Euclid DR1 VIS WIDE", "Euclid DR1 VIS DEEP", "Within Euclid footprint"]),
        (0.50, [published_symbol, desi_symbols],
         ["Previously published candidates", "DESI candidates"]),
    ]
    paper_labels = [ra_label, dec_label]
    for x, handles, labels in groups:
        legend = fig.legend(
            handles, labels, alignment="left", loc="upper left",
            bbox_to_anchor=(x, 0.155), borderaxespad=0, borderpad=0.35, frameon=False,
            handler_map={tuple: HandlerTuple(ndivide=None)}, handlelength=1.8,
            fontsize=10, labelspacing=0.9,
        )
        paper_labels.extend(legend.get_texts())

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    content = fig.get_tightbbox(renderer)
    # Enlarging the declination label also widens the crop. Match 10 TeX pt at 7 inches
    # using the final integer PNG width, including both side margins.
    previous_width_px = 0
    width_px = int((content.width + 2 * EXPORT_SIDE_MARGIN_IN) * FIGURE_DPI)
    while width_px != previous_width_px:
        fontsize = 10 * (72 / 72.27) * (width_px / FIGURE_DPI) / 7
        for label in paper_labels:
            label.set_fontsize(fontsize)
        previous_width_px = width_px
        content = fig.get_tightbbox(renderer)
        width_px = int((content.width + 2 * EXPORT_SIDE_MARGIN_IN) * FIGURE_DPI)
    export_box = Bbox.from_extents(
        content.x0 - EXPORT_SIDE_MARGIN_IN, content.y0 - EXPORT_BOTTOM_MARGIN_IN,
        content.x1 + EXPORT_SIDE_MARGIN_IN, content.y1 + EXPORT_TOP_MARGIN_IN,
    )
    map_box = ax.get_window_extent(renderer)
    label_box = ax.yaxis.label.get_window_extent(renderer)
    layout = {
        "top_margin_inches": EXPORT_TOP_MARGIN_IN, "bottom_margin_inches": EXPORT_BOTTOM_MARGIN_IN,
        "side_margin_inches": EXPORT_SIDE_MARGIN_IN,
        "mollweide_axes_width_to_height": map_box.width / map_box.height,
        "declination_label_gap_points": (map_box.x0 - label_box.x1) * 72 / fig.dpi,
        "export_width_inches": export_box.width, "export_height_inches": export_box.height,
    }
    try:
        for ext in ("pdf", "png", "svg"):
            path = Path(outdir) / f"combined_euclid_dr1_sky.{ext}"
            fig.savefig(path, dpi=FIGURE_DPI, bbox_inches=export_box, pad_inches=0)
    finally:
        plt.close(fig)
    return layout
