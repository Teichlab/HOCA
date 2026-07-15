#!/usr/bin/env python3

"""Joint full-atlas disease-coloured UMAP with a right-side disease legend."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager

LIBERATION_SANS = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
if LIBERATION_SANS.exists():
    font_manager.fontManager.addfont(str(LIBERATION_SANS))
    matplotlib.rcParams["font.family"] = "Liberation Sans"
else:
    matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import sys
_SHARED = next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
from plot_joint_full_umaps import (
    DISEASE_COL,
    DISEASE_COLORS,
    DISEASE_LABEL_MAP,
    DISEASE_PLOT_ORDER,
    H5AD_PATH,
    LEVEL3_COL,
    OUTDIR,
    POINT_SIZE,
    UMAP_KEY,
    _add_disease_plot_column,
    _clean_level4_names,
    _darken,
    _display_label,
    _read_h5ad_obs_and_umap,
)

if LIBERATION_SANS.exists():
    matplotlib.rcParams["font.family"] = "Liberation Sans"
else:
    matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]

RASTER_DPI = 1200
POINT_SIZE_SCALE = 0.68
RIGHT_LEGEND_LABEL_MAP = dict(DISEASE_LABEL_MAP)
RIGHT_LEGEND_LABEL_MAP["Gingivitis"] = "Gingivitis"

def _format_square_umap_with_right_legend_space(ax, umap, right_space_frac=0.30):
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="box")

    xmin, xmax = float(np.nanmin(umap[:, 0])), float(np.nanmax(umap[:, 0]))
    ymin, ymax = float(np.nanmin(umap[:, 1])), float(np.nanmax(umap[:, 1]))
    xspan = xmax - xmin
    yspan = ymax - ymin
    pad = max(xspan, yspan) * 0.025
    right_space = xspan * right_space_frac
    final_span = max(xspan + right_space + 2 * pad, yspan + 2 * pad)

    xleft = xmin - pad
    xright = xleft + final_span
    ymid = (ymin + ymax) / 2
    ax.set_xlim(xleft, xright)
    ax.set_ylim(ymid - final_span / 2, ymid + final_span / 2)

def _plot_disease_right_legend(umap, values, ordered_labels, out_pdf, out_png):
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.set_position([0.012, 0.012, 0.976, 0.976])
    ax.set_facecolor((1, 1, 1, 0))
    fig.patch.set_alpha(0)

    colors = np.array([DISEASE_COLORS.get(v, "#BBBBBB") for v in values], dtype=object)
    ax.scatter(
        umap[:, 0],
        umap[:, 1],
        s=POINT_SIZE * POINT_SIZE_SCALE,
        c=colors,
        alpha=0.80,
        linewidths=0,
        rasterized=True,
    )
    _format_square_umap_with_right_legend_space(ax, umap, right_space_frac=0.24)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=5.6,
            markerfacecolor=DISEASE_COLORS[label],
            markeredgecolor="none",
            label=_display_label(label, RIGHT_LEGEND_LABEL_MAP, 24),
        )
        for label in ordered_labels
    ]
    legend = ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.772, 0.5),
        bbox_transform=ax.transAxes,
        ncol=1,
        frameon=False,
        fontsize=9.4,
        title=DISEASE_COL,
        title_fontsize=9.6,
        handletextpad=0.28,
        labelspacing=0.18,
        borderaxespad=0.0,
    )
    for text, label in zip(legend.get_texts(), ordered_labels):
        text.set_color(_darken(DISEASE_COLORS[label], light_mult=0.62, sat_mult=0.9))

    fig.savefig(out_pdf, dpi=RASTER_DPI, transparent=True)
    fig.savefig(out_png, dpi=RASTER_DPI, transparent=True)
    plt.close(fig)

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    obs, umap = _read_h5ad_obs_and_umap(
        H5AD_PATH,
        [
            LEVEL3_COL,
            "dataset_name",
            "Disease_level4",
            "Disease_level5",
            "celltype_level1",
            "celltype_level2",
            "celltype_level4",
        ],
        UMAP_KEY,
    )
    obs = _clean_level4_names(obs)
    obs = _add_disease_plot_column(obs)

    bad_pattern = r"(?i)LowQ|Doublet|Doub|Unknown|\bUnk\b"
    keep = np.ones(obs.shape[0], dtype=bool)
    for col in ["celltype_level1", "celltype_level2", LEVEL3_COL, "celltype_level4"]:
        keep &= ~obs[col].astype("string").str.contains(bad_pattern, regex=True, na=False).to_numpy()
    keep &= obs[DISEASE_COL].notna().to_numpy()
    obs = obs.loc[keep].copy()
    umap = umap[keep]

    disease = obs[DISEASE_COL].astype("string").astype(str)
    present_dis = set(disease.unique())
    ordered_dis = [x for x in DISEASE_PLOT_ORDER if x in present_dis]
    _plot_disease_right_legend(
        umap,
        disease.to_numpy(dtype=str),
        ordered_dis,
        OUTDIR / "Joint_full_Disease_level4_umap.pdf",
        OUTDIR / "Joint_full_Disease_level4_umap.png",
    )
    print("wrote", OUTDIR / "Joint_full_Disease_level4_umap.pdf")

if __name__ == "__main__":
    main()
