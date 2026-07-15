#!/usr/bin/env python3

"""cNMF program usage heatmap and functional annotation dotplot."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

BASE = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "fibroblast_program_screen/"
    "all_fibroblast_state_programs"
)
TABLE_DIR = BASE / "tables"
FIG_DIR = BASE / "figures"

USAGE_MATRIX = TABLE_DIR / "figure_all_program_state_association_heatmap_plot_matrix.csv"
DOTPLOT_DATA = TABLE_DIR / "figure_cNMF_strict_state_function_pathway_dotplot_data.csv"

OUT_PREFIX = FIG_DIR / "figure_combined_program_usage_heatmap_function_dotplot_selected7_A4_ratio2p2"
OUT_DATA = TABLE_DIR / "figure_combined_program_usage_heatmap_function_dotplot_selected7_A4_ratio2p2_data.csv"

LIBERATION_SANS_REGULAR = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
LIBERATION_SANS_ITALIC = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf")

STATE_ORDER = [
    "TNFRSF11B+ fib",
    "ASIP+ fib",
    "Antigen-presenting fib",
    "WNT16+ fib",
    "Inflammatory fib",
    "PRSS35+ fib",
    "CXCL6+ fib",
    "CCL21+ FRC-like fib",
    "Stress-responsive fib",
    "Peri-epithelial fib",
    "Perineural fib",
    "Universal fib",
    "Perivascular fib",
]

STATE_LABEL_MAP = {
    "Antigen-presenting fib": "Antigen-pres. fib",
    "Stress-responsive fib": "Stress-resp. fib",
    "Peri-epithelial fib": "Peri-epi fib",
    "PRSS35+ fib": "PRSS35+ fib",
}

TERMS = [
    "Canonical WNT signaling regulation",
    "Interferon-gamma response",
    "Skeletal system development",
    "TNF/NF-kB signaling",
    "Collagen fibril organization",
    "Response to bacterial molecule",
    "Response to unfolded protein",
]

DISPLAY_TERM = {
    "Canonical WNT signaling regulation": "Canonical WNT",
    "Interferon-gamma response": "IFN-gamma",
    "Skeletal system development": "Skeletal dev.",
    "TNF/NF-kB signaling": "TNF/NF-kB",
    "Collagen fibril organization": "Collagen fibril",
    "Response to bacterial molecule": "Bacterial response",
    "Response to unfolded protein": "Unfolded protein",
}

DISPLAY_ORDER = [STATE_LABEL_MAP.get(s, s) for s in STATE_ORDER]

def natural_program_order(cols: list[str]) -> list[str]:
    return sorted(cols, key=lambda x: int(str(x).replace("C", "")))

def setup_font() -> None:
    for p in [
        LIBERATION_SANS_REGULAR,
        LIBERATION_SANS_ITALIC,
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"),
    ]:
        if p.exists():
            font_manager.fontManager.addfont(str(p))

    mpl.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.45,
            "xtick.major.width": 0.45,
            "ytick.major.width": 0.45,
        }
    )

def main() -> None:
    setup_font()
    italic_fp_cx = (
        font_manager.FontProperties(fname=str(LIBERATION_SANS_ITALIC), size=5.2)
        if LIBERATION_SANS_ITALIC.exists()
        else font_manager.FontProperties(family="Liberation Sans", style="italic", size=5.2)
    )
    italic_fp_term = (
        font_manager.FontProperties(fname=str(LIBERATION_SANS_ITALIC), size=5.4)
        if LIBERATION_SANS_ITALIC.exists()
        else font_manager.FontProperties(family="Liberation Sans", style="italic", size=5.4)
    )

    usage = pd.read_csv(USAGE_MATRIX, index_col=0)
    usage = usage.reindex(DISPLAY_ORDER)
    usage = usage[natural_program_order(list(usage.columns))]

    dot = pd.read_csv(DOTPLOT_DATA)
    dot = dot[~dot["missing_from_ora_table"].astype(bool)].copy()
    dot["state_y"] = dot["state_display"].replace(STATE_LABEL_MAP)
    dot = dot[dot["term_label"].isin(TERMS)].copy()
    dot = dot[dot["state_y"].isin(DISPLAY_ORDER)].copy()
    dot["term_label"] = pd.Categorical(dot["term_label"], categories=TERMS, ordered=True)
    dot["state_y"] = pd.Categorical(dot["state_y"], categories=DISPLAY_ORDER, ordered=True)
    dot = dot.sort_values(["state_y", "term_label"]).copy()
    dot["display_term"] = dot["term_label"].map(DISPLAY_TERM)
    dot["x"] = dot["term_label"].cat.codes.astype(float)
    dot["y"] = dot["state_y"].cat.codes.astype(float)
    dot["minus_log10_fdr_plot"] = dot["minus_log10_fdr"].clip(0, 16)
    dot.to_csv(OUT_DATA, index=False)

    heat_cmap = LinearSegmentedColormap.from_list(
        "usage_soft_purple", ["#fffaf6", "#f2c3aa", "#d78490", "#744796"]
    )
    dot_cmap = LinearSegmentedColormap.from_list(
        "function_soft_purple", ["#fffaf6", "#f2c3aa", "#d78490", "#673481"]
    )

    n_states = len(DISPLAY_ORDER)
    n_prog = usage.shape[1]
    n_terms = len(TERMS)

    fig_w = 8.27
    fig_h = fig_w / 2.2
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_alpha(0)
    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[4.85, 3.05],
        left=0.145,
        right=0.985,
        bottom=0.285,
        top=0.815,
        wspace=0.105,
    )
    ax_hm = fig.add_subplot(gs[0, 0])
    ax_dp = fig.add_subplot(gs[0, 1], sharey=ax_hm)
    for ax in (ax_hm, ax_dp):
        ax.set_facecolor((1, 1, 1, 0))

    im = ax_hm.imshow(
        usage.values,
        aspect="auto",
        interpolation="nearest",
        cmap=heat_cmap,
        vmin=0,
        vmax=1,
        origin="upper",
    )
    ax_hm.set_xticks(np.arange(n_prog))
    ax_hm.set_xticklabels(
        usage.columns,
        rotation=45,
        ha="right",
        va="top",
        fontsize=5.2,
        fontstyle="italic",
        rotation_mode="anchor",
    )
    for tick_label in ax_hm.get_xticklabels():
        tick_label.set_fontproperties(italic_fp_cx)
        tick_label.set_fontstyle("italic")
    ax_hm.set_yticks(np.arange(n_states))
    ax_hm.set_yticklabels(DISPLAY_ORDER, fontsize=6.0)
    ax_hm.tick_params(axis="y", length=0, pad=1.5)
    ax_hm.tick_params(axis="x", length=2, pad=1.0)
    ax_hm.set_xlim(-0.5, n_prog - 0.5)
    ax_hm.set_ylim(n_states - 0.5, -0.5)
    ax_hm.set_title("b  Program usage", loc="left", fontsize=7.5, pad=4)
    ax_hm.set_xticks(np.arange(-0.5, n_prog, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n_states, 1), minor=True)
    ax_hm.grid(which="minor", color="#303030", linewidth=0.18, alpha=0.58)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_hm.spines.values():
        spine.set_linewidth(0.5)

    overlaps = dot["overlap"].astype(float).clip(lower=1)
    max_overlap = max(2.0, float(overlaps.max()))
    sizes = 13 + (np.sqrt(overlaps) - 1) / (np.sqrt(max_overlap) - 1 + 1e-9) * 72
    sc = ax_dp.scatter(
        dot["x"],
        dot["y"],
        c=dot["minus_log10_fdr_plot"],
        s=sizes,
        cmap=dot_cmap,
        vmin=0,
        vmax=16,
        edgecolors="#262626",
        linewidths=0.55,
        zorder=3,
    )
    display_terms = [DISPLAY_TERM[t] for t in TERMS]
    ax_dp.set_xticks(np.arange(n_terms))
    ax_dp.set_xticklabels(
        display_terms,
        rotation=45,
        ha="right",
        va="top",
        fontsize=5.4,
        fontstyle="italic",
        rotation_mode="anchor",
    )
    for tick_label in ax_dp.get_xticklabels():
        tick_label.set_fontproperties(italic_fp_term)
        tick_label.set_fontstyle("italic")
    ax_dp.tick_params(axis="y", labelleft=False, length=0)
    ax_dp.tick_params(axis="x", length=2, pad=1.0)
    ax_dp.set_xlim(-0.6, n_terms - 0.4)
    ax_dp.set_ylim(n_states - 0.5, -0.5)
    ax_dp.set_title("c  Functional annotation", loc="left", fontsize=7.5, pad=4)
    ax_dp.grid(axis="both", color="#d3d3d3", linewidth=0.22, alpha=0.78)
    ax_dp.set_axisbelow(True)
    ax_dp.spines["top"].set_visible(False)
    ax_dp.spines["right"].set_visible(False)
    ax_dp.spines["left"].set_linewidth(0.5)
    ax_dp.spines["bottom"].set_linewidth(0.5)

    hm_pos = ax_hm.get_position()
    dp_pos = ax_dp.get_position()
    square_width = hm_pos.height * fig_h / fig_w
    ax_dp.set_position([dp_pos.x0, hm_pos.y0, square_width, hm_pos.height])

    hm_pos = ax_hm.get_position()
    dp_pos = ax_dp.get_position()
    cax_h = fig.add_axes([hm_pos.x0 + 0.012, 0.865, hm_pos.width * 0.42, 0.018])
    cb_h = fig.colorbar(im, cax=cax_h, orientation="horizontal")
    cb_h.ax.set_title("Row-scaled usage", fontsize=5.2, pad=1.5)
    cb_h.ax.tick_params(labelsize=5.0, width=0.4, length=1.8, pad=0.8)
    cb_h.outline.set_linewidth(0.45)

    cax_d = fig.add_axes([dp_pos.x0 + 0.01, 0.865, dp_pos.width * 0.48, 0.018])
    cb_d = fig.colorbar(sc, cax=cax_d, orientation="horizontal")
    cb_d.ax.set_title("-log10(FDR)", fontsize=5.2, pad=1.5)
    cb_d.ax.tick_params(labelsize=5.0, width=0.4, length=1.8, pad=0.8)
    cb_d.outline.set_linewidth(0.45)

    legend_sizes = [6, 12, 33]
    legend_sizes = [s for s in legend_sizes if s <= max_overlap]
    if legend_sizes:
        size_ax = fig.add_axes([dp_pos.x0 + dp_pos.width * 0.60, 0.842, dp_pos.width * 0.38, 0.075])
        size_ax.set_xlim(0, 1)
        size_ax.set_ylim(0, 1)
        size_ax.axis("off")
        size_ax.text(0.02, 0.86, "Overlap genes", fontsize=5.2, ha="left", va="top")
        xs = np.linspace(0.12, 0.78, len(legend_sizes))
        for x, s in zip(xs, legend_sizes):
            ss = 13 + (np.sqrt(s) - 1) / (np.sqrt(max_overlap) - 1 + 1e-9) * 72
            size_ax.scatter(
                [x],
                [0.36],
                s=ss,
                facecolor="#f2c3aa",
                edgecolor="#262626",
                linewidth=0.5,
                clip_on=False,
            )
            size_ax.text(x + 0.10, 0.36, str(s), fontsize=5.0, ha="left", va="center")

    for suffix in (".pdf", ".png", ".svg"):
        fig.savefig(OUT_PREFIX.with_suffix(suffix), dpi=1200, transparent=True)
    plt.close(fig)
    print(f"Saved: {OUT_PREFIX.with_suffix('.pdf')}")
    print(f"Saved: {OUT_PREFIX.with_suffix('.png')}")
    print(f"Saved: {OUT_PREFIX.with_suffix('.svg')}")
    print(f"Saved plotting data: {OUT_DATA}")

if __name__ == "__main__":
    main()
