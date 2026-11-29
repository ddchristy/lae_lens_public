"""Render the eight adopted native-pixel profiles, optionally paired with the paper VIS images."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from matplotlib.ticker import MaxNLocator
from PIL import Image
import native
from fit import DATA, load

EXCLUDED_COLOR = "#efe8df"
RESIDUAL_COLOR = "#246a9c"
NOISE_COLOR = "#dadada"
CANDIDATE_COLOR = "#329453"
PROFILE_STYLES = {"skew": ("Single skew-Gaussian", "#b32939"), "double_skew": ("Double-skew", "#16836a")}
FOOTER_EXTRA_ROW_GAP_IN = 0.12
FOOTER_EXTRA_XLABEL_SPACE_IN = 0.13


def manuscript_fontsize(fig):
    """Matplotlib points for 10 TeX pt at a printed width of 7 inches."""
    return 10 * (72 / 72.27) * fig.get_figwidth() / 7


def plot_vis(ax, path):
    with Image.open(path) as img:
        opaque = Image.new("RGBA", img.size, (0,0,0,255))
        opaque.alpha_composite(img.convert("RGBA"))
        pixels = np.asarray(opaque.convert("RGB"))
    size = 10.
    ax.imshow(pixels, origin="upper", interpolation="none", resample=False,
              extent=(0, size, 0, size))
    ax.set_axis_off()
    label_box = dict(facecolor="black", edgecolor="none", alpha=.55, pad=.7)
    ax.text(.06, .94, "VIS", transform=ax.transAxes, va="top", color="white",
            fontsize=6.5, bbox=label_box)
    bar = 1.
    ax.plot([.65, .65 + bar], [.62, .62], color="white", lw=1.25, solid_capstyle="butt")
    ax.text(.65, 1.05, '1″', color="white", fontsize=6.5, va="bottom", bbox=label_box)


def plot_key(ax, paginated=False, footer=False):
    ax.axis("off")
    handles = [
        Line2D([], [], color=RESIDUAL_COLOR, lw=.85, drawstyle="steps-mid", label="Residual spectrum"),
        Patch(facecolor=NOISE_COLOR, label=r"$\pm 1\sigma$ noise"),
        Line2D([], [], color=CANDIDATE_COLOR, ls="--", lw=.85, label="Candidate wavelength"),
        Line2D([], [], color=PROFILE_STYLES["skew"][1], lw=1.2, label="Single skew-Gaussian fit"),
        Line2D([], [], color=PROFILE_STYLES["double_skew"][1], lw=1.2, label="Double skew-Gaussian fit"),
        Patch(facecolor=EXCLUDED_COLOR, label="Excluded from fit"),
    ]
    fontsize = 8 if paginated else 7.3
    # Matplotlib measures labelspacing in units of the legend's base font size.
    labelspacing = .3 + FOOTER_EXTRA_ROW_GAP_IN * 72 / fontsize if footer else .9
    legend = ax.legend(handles=handles, loc="center" if paginated or footer else "center left",
                       ncol=3 if paginated or footer else 2, fontsize=fontsize,
                       frameon=False, columnspacing=1.25, handlelength=1.9, handletextpad=.55,
                       labelspacing=labelspacing, borderaxespad=0)
    if footer:
        # The eight-panel PNG uses the full canvas width. Keep the original legend handles.
        for label in legend.get_texts():
            label.set_fontsize(manuscript_fontsize(ax.figure))

def plot_source(ax, record):
    obs, fit = load(record['source_label'])
    peak, good = obs['wave0'], obs['good']
    grid = fit['display_grid_A']
    wave = np.linspace(*grid)
    kind, params = fit['model'], fit['adopted_parameters']
    curve = params[-2] + native.model(wave-peak,params,kind,obs['step'])
    if fit['excluded_bounds_A']:
        lo, hi = fit['excluded_bounds_A']
        excluded = (obs['wave']>lo) & (obs['wave']<hi)
        curve[(wave>lo)&(wave<hi)] = np.nan
        ax.axvspan(lo, hi, color=EXCLUDED_COLOR, lw=0., zorder=0)
        ax.stairs(np.where(excluded, obs['residual'], np.nan), np.r_[obs['lower_edges'][0], obs['upper_edges']],
                  baseline=None, color="#888680", lw=.65)
    error = np.full(good.shape, np.nan)
    error[good] = 1 / np.sqrt(obs["weight"][good])
    ax.fill_between(obs["wave"], -error, error, step="mid", color=NOISE_COLOR, lw=0)
    ax.step(obs["wave"], np.where(good, obs["residual"], np.nan), where="mid",
            color=RESIDUAL_COLOR, lw=.65)
    ax.axvline(peak, color=CANDIDATE_COLOR, ls="--", lw=.65)
    ax.plot(wave, curve, color=PROFILE_STYLES[kind][1], lw=1.05)
    ax.set_xlim(peak - 40, peak + 40)
    ax.ticklabel_format(useOffset=False, style="plain")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.tick_params(labelsize=7., width=.6, length=3, pad=2)

def plot_pair(fig, cell, record, vis_dir):
    paginated = False
    pair = cell.subgridspec(2, 2, height_ratios=(.19, 1),
                            width_ratios=(1, 2.8 if paginated else 2.35), wspace=.20, hspace=.08)
    header = fig.add_subplot(pair[0, :])
    header.set_axis_off()
    header.text(0, .55, f"({record['panel']})  {record['euclid_coordinate_name']}",
                va="center", fontsize=9.25 if paginated else 8.15, fontweight="semibold")
    image_ax = fig.add_subplot(pair[1, 0])
    plot_vis(image_ax, vis_dir / record["source_label"] / "VIS.png")
    spectrum_ax = fig.add_subplot(pair[1, 1])
    plot_source(spectrum_ax, record)
    spectrum_ax.set_title("", loc="left")
    spectrum_ax.tick_params(labelsize=8.1 if paginated else 7.15)
    return header, image_ax, spectrum_ax

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vis-dir', type=Path, help='Root containing rNNNN/VIS.png from compose.py')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with (DATA.parent/'catalogues/final_eight.csv').open() as stream:
        records = list(csv.DictReader(stream))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.vis_dir is None:
        fig, axes = plt.subplots(4,2,figsize=(8,8),layout="constrained")
        for ax, record in zip(axes.flat, records):
            plot_source(ax,record)
            ax.set_title(record['euclid_coordinate_name'], fontsize=9)
        fig.supxlabel('Observed vacuum wavelength (Å)')
        fig.supylabel(r'Residual flux density [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]')
        fig.savefig(args.output/'eight_profiles.pdf')
        plt.close(fig)
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False})

    fig_height, grid_top, grid_bottom, nrows = 7.45, .977, .080, 5
    row_spacing = .35
    row_height = fig_height * (grid_top - grid_bottom) / (nrows + (nrows - 1) * row_spacing)
    top_margin = fig_height * (1 - grid_top)
    nrows = 4
    # Keep the compact panel size and take the x-label clearance from the three row gaps.
    row_spacing -= FOOTER_EXTRA_XLABEL_SPACE_IN / ((nrows - 1) * row_height)
    fig_height = 6.28 - FOOTER_EXTRA_XLABEL_SPACE_IN
    grid_top = 1 - top_margin / fig_height
    grid_bottom = grid_top - row_height * (nrows + (nrows - 1) * row_spacing) / fig_height
    fig = plt.figure(figsize=(8.05, fig_height))
    grid = fig.add_gridspec(nrows, 2, left=.062, right=.962, top=grid_top, bottom=grid_bottom,
                            wspace=.105, hspace=row_spacing)

    for i, record in enumerate(records):
        plot_pair(fig, grid[i // 2,i % 2], record,args.vis_dir)
    key_bottom = .045 - FOOTER_EXTRA_ROW_GAP_IN / 2 - FOOTER_EXTRA_XLABEL_SPACE_IN
    plot_key(fig.add_axes((.062, key_bottom / fig_height, .90, .34 / fig_height)), footer=True)
    export_box = Bbox.from_extents(0, -FOOTER_EXTRA_ROW_GAP_IN - FOOTER_EXTRA_XLABEL_SPACE_IN,
                                   fig.get_figwidth(), fig_height)
    axis_label_size = manuscript_fontsize(fig)
    fig.supylabel(r"Residual flux density [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$]",
                  x=.013, fontsize=axis_label_size)
    fig.supxlabel(r"Observed vacuum wavelength [$\mathrm{\AA}$]",
                  y=.365 / fig_height, fontsize=axis_label_size)

    for fmt in ("pdf","png"):
        fig.savefig(args.output / f'selected8_vis_and_line_profiles.{fmt}',dpi=300,facecolor='white',bbox_inches=export_box)
    plt.close(fig)

if __name__ == '__main__':
    main()
