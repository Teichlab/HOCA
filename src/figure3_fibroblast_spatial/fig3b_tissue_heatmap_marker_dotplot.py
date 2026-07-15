#!/usr/bin/env python3

"""Combined fibroblast tissue-distribution heatmap and marker dotplot."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors

H5AD = Path(f"{HOCA_DATA}/h5ad/Lineage_h5ad_recomputed/Healthy_non_pulp_mesenchyme_fibroblast_umap.h5ad")
FIG3_DIR = Path(f"{HOCA_DATA}/fibroblast_analysis/Figure3_fibroblast_panels")
TABLE_DIR = FIG3_DIR / "source_tables"
FIG_DIR = FIG3_DIR / "main_program"

MARKER_DOTPLOT_DATA = TABLE_DIR / "16g_marker_dotplot_TNFRSF11Bfirst_sqrtSize_data.csv"
OUT_STEM = "combined_tissue_heatmap_marker_dotplot"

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

DISPLAY_LABEL = {
    "TNFRSF11B+ fib": "TNFRSF11B+ fib",
    "ASIP+ fib": "ASIP+ fib",
    "Antigen-presenting fib": "Antigen-pres. fib",
    "WNT16+ fib": "WNT16+ fib",
    "Inflammatory fib": "Inflammatory fib",
    "PRSS35+ fib": "PRSS35+ fib",
    "CXCL6+ fib": "CXCL6+ fib",
    "CCL21+ FRC-like fib": "CCL21+ FRC-like fib",
    "Stress-responsive fib": "Stress-resp. fib",
    "Peri-epithelial fib": "Peri-epi fib",
    "Perineural fib": "Perineural fib",
    "Universal fib": "Universal fib",
    "Perivascular fib": "Perivascular fib",
}

TISSUE_ORDER = [
    "Buccal Mucosa",
    "Gingival Mucosa",
    "Labial Mucosa",
    "Tongue",
    "Papillae",
    "Hard Palate",
    "Soft Palate",
    "Periodontium",
    "Oropharynx",
    "Hypopharynx",
    "Tonsil",
    "Labial Minor Salivary Gland",
    "Lingual Minor Salivary Gland",
    "Parotid Gland",
    "Submandibular Gland",
]

TISSUE_LABEL = {
    "Buccal Mucosa": "Buccal",
    "Gingival Mucosa": "Gingiva",
    "Labial Mucosa": "Labial",
    "Tongue": "Tongue",
    "Papillae": "Papillae",
    "Hard Palate": "Hard palate",
    "Soft Palate": "Soft palate",
    "Periodontium": "Periodont.",
    "Oropharynx": "Oropharynx",
    "Hypopharynx": "Hypopharynx",
    "Tonsil": "Tonsil",
    "Labial Minor Salivary Gland": "Labial MSG",
    "Lingual Minor Salivary Gland": "Lingual MSG",
    "Parotid Gland": "Parotid",
    "Submandibular Gland": "Submandib.",
}

GENE_ORDER = [
    "TNFRSF11B",
    "NOTUM",
    "DKK3",
    "IGFBP2",
    "ASIP",
    "CIITA",
    "WNT16",
    "LIF",
    "PRSS35",
    "CXCL6",
    "CCL21",
    "IGF2",
    "GREM2",
    "NGFR",
    "GPX3",
    "TBX15",
]

CMAP = mcolors.LinearSegmentedColormap.from_list(
    "CNSrosePurple", ["#FCF8F6", "#E8C7C0", "#C76F78", "#7B4EA3"]
)
LINEAR_NORM = mcolors.Normalize(0, 1)
GRID = "#4A4A4A"
TEXT = "#111111"

def decode_values(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in {"S", "O"}:
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])
    return arr

def read_obs_col(obs_group: h5py.Group, col: str) -> np.ndarray:
    obj = obs_group[col]
    if isinstance(obj, h5py.Group) and {"codes", "categories"}.issubset(obj.keys()):
        codes = np.asarray(obj["codes"])
        cats = decode_values(obj["categories"])
        return np.array(["nan" if code < 0 else str(cats[int(code)]) for code in codes])
    if isinstance(obj, h5py.Dataset):
        return decode_values(obj)
    raise TypeError(f"Unsupported obs column encoding for {col}: {type(obj)}")

def load_tissue_matrix() -> pd.DataFrame:
    with h5py.File(H5AD, "r") as h5:
        obs = h5["obs"]
        states = pd.Series(read_obs_col(obs, "celltype_level4"), name="state")
        tissues = pd.Series(read_obs_col(obs, "tissue"), name="tissue")

    df = pd.DataFrame({"state": states, "tissue": tissues})
    df = df[df["state"].isin(STATE_ORDER) & df["tissue"].isin(TISSUE_ORDER)].copy()
    counts = pd.crosstab(df["state"], df["tissue"]).reindex(index=STATE_ORDER, columns=TISSUE_ORDER).fillna(0)

    # Fraction of each tissue occupied by each state, then min-max scaled per state.
    tissue_total = counts.sum(axis=0).replace(0, np.nan)
    niche_prop = counts.div(tissue_total, axis=1).fillna(0)
    row_min = niche_prop.min(axis=1)
    row_max = niche_prop.max(axis=1)
    prop = niche_prop.sub(row_min, axis=0).div((row_max - row_min).replace(0, np.nan), axis=0).fillna(0)

    niche_prop.to_csv(TABLE_DIR / f"{OUT_STEM}_tissue_proportion_in_niche_raw.csv")
    prop.to_csv(TABLE_DIR / f"{OUT_STEM}_tissue_proportion_in_niche_row_scaled.csv")
    counts.to_csv(TABLE_DIR / f"{OUT_STEM}_tissue_distribution_counts.csv")
    return prop

def load_marker_dotplot() -> pd.DataFrame:
    dot = pd.read_csv(MARKER_DOTPLOT_DATA)
    dot["state"] = dot["state"]
    dot = dot[dot["state"].isin(STATE_ORDER) & dot["gene"].isin(GENE_ORDER)].copy()
    dot["state"] = pd.Categorical(dot["state"], categories=STATE_ORDER, ordered=True)
    dot["gene"] = pd.Categorical(dot["gene"], categories=GENE_ORDER, ordered=True)
    dot = dot.sort_values(["state", "gene"])
    dot.to_csv(TABLE_DIR / f"{OUT_STEM}_marker_dotplot_data.csv", index=False)
    return dot

def draw_inline_colorbar(
    fig,
    rect,
    title: str,
    label: str,
    fontsize: float,
    norm: mcolors.Normalize,
    ticks: list[float],
) -> None:
    title_ax = fig.add_axes([rect[0] - 0.125, rect[1] - 0.004, 0.11, rect[3] + 0.020])
    title_ax.axis("off")
    title_ax.text(1.0, 0.50, title, ha="right", va="center", fontsize=fontsize + 1.0, color=TEXT)
    cax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=fontsize - 1.0, pad=0.5, length=2.8, width=0.8)
    cb.outline.set_linewidth(0.9)
    cb.ax.set_title(label, fontsize=fontsize - 1.5, pad=1.5)

def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    tissue_prop = load_tissue_matrix()
    dot = load_marker_dotplot()

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 11.5,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
        }
    )

    fig = plt.figure(figsize=(13.9, 6.0))
    fig.patch.set_alpha(0)

    ax_hm = fig.add_axes([0.090, 0.170, 0.425, 0.640])
    ax_dot = fig.add_axes([0.575, 0.170, 0.390, 0.640])
    ax_hm.set_facecolor("none")
    ax_dot.set_facecolor("none")

    draw_inline_colorbar(
        fig,
        [0.215, 0.860, 0.175, 0.025],
        "Tissue distribution",
        "Rel. tissue prop.",
        11.5,
        LINEAR_NORM,
        [0, 0.5, 1.0],
    )
    draw_inline_colorbar(
        fig,
        [0.690, 0.860, 0.175, 0.025],
        "Marker expression",
        "Rel. mean expr.",
        11.5,
        LINEAR_NORM,
        [0, 0.5, 1.0],
    )

    hm_values = tissue_prop.loc[STATE_ORDER, TISSUE_ORDER].to_numpy()
    ax_hm.pcolormesh(
        np.arange(len(TISSUE_ORDER) + 1),
        np.arange(len(STATE_ORDER) + 1),
        hm_values[::-1, :],
        cmap=CMAP,
        norm=LINEAR_NORM,
        edgecolors=GRID,
        linewidth=0.34,
        antialiased=True,
    )
    ax_hm.set_xlim(0, len(TISSUE_ORDER))
    ax_hm.set_ylim(0, len(STATE_ORDER))
    ax_hm.set_box_aspect(len(STATE_ORDER) / (len(TISSUE_ORDER) * 1.2))
    ax_hm.set_xticks(np.arange(len(TISSUE_ORDER)) + 0.5)
    ax_hm.set_xticklabels([TISSUE_LABEL[t] for t in TISSUE_ORDER], rotation=45, ha="right", fontsize=11.0)
    ax_hm.set_yticks(np.arange(len(STATE_ORDER)) + 0.5)
    ax_hm.set_yticklabels([DISPLAY_LABEL[s] for s in STATE_ORDER[::-1]], fontsize=11.8)
    ax_hm.tick_params(axis="both", length=3.0, width=0.9, pad=1.5)
    for spine in ax_hm.spines.values():
        spine.set_linewidth(1.15)
        spine.set_color("#2A2A2A")

    y_lookup = {state: len(STATE_ORDER) - 1 - i + 0.5 for i, state in enumerate(STATE_ORDER)}
    x_lookup = {gene: i + 0.5 for i, gene in enumerate(GENE_ORDER)}
    dot["plot_x"] = dot["gene"].astype(str).map(x_lookup)
    dot["plot_y"] = dot["state"].astype(str).map(y_lookup)
    ax_dot.scatter(
        dot["plot_x"],
        dot["plot_y"],
        s=dot["dot_size_sqrt_pct"],
        c=dot["mean_relative_gamma"],
        cmap=CMAP,
        vmin=0,
        vmax=1,
        edgecolors="#2D2D2D",
        linewidths=0.55,
        alpha=0.96,
    )
    ax_dot.set_xlim(0, len(GENE_ORDER))
    ax_dot.set_ylim(0, len(STATE_ORDER))
    ax_dot.set_xticks(np.arange(len(GENE_ORDER)) + 0.5)
    ax_dot.set_xticklabels(GENE_ORDER, rotation=45, ha="right", fontsize=11.0)
    ax_dot.set_yticks([])
    ax_dot.tick_params(axis="x", length=3.0, width=0.9, pad=1.5)
    ax_dot.spines["top"].set_visible(False)
    ax_dot.spines["right"].set_visible(False)
    ax_dot.spines["left"].set_linewidth(1.25)
    ax_dot.spines["bottom"].set_linewidth(1.25)
    ax_dot.spines["left"].set_color("#111111")
    ax_dot.spines["bottom"].set_color("#111111")

    for ext in ["pdf", "png"]:
        for ax in fig.axes:
            ax.set_facecolor("none")
        fig.savefig(
            FIG_DIR / f"{OUT_STEM}.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.02,
            transparent=True,
        )
    plt.close(fig)
    print(FIG_DIR / f"{OUT_STEM}.pdf")

if __name__ == "__main__":
    main()
