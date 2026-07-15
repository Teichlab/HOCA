#!/usr/bin/env python

"""Generate DFSS mechanism panels.

"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import argparse
import json
import textwrap
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.patheffects as path_effects
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
from scipy import sparse
from scipy.spatial import cKDTree

BASE = Path(f"{HOCA_DATA}/scDRS/analyses/figure5_gwas_integration")
FOCUS = Path(f"{HOCA_DATA}/scDRS/analyses/dental_periodontal_focus")
H5AD = Path(f"{HOCA_DATA}/h5ad/healthy_subset/Healthy_gland_epithelium_well_annotated_clean.h5ad")
# The embedding these panels use is written beside the source object, never into it:
# four other scripts read the source and would inherit this figure's UMAP.
UMAP_H5AD = Path(f"{HOCA_DATA}/h5ad/healthy_subset/Healthy_gland_epithelium_figure5_umap.h5ad")
OUT = BASE / "downstream_gene_analysis/DFSS_locus_eqtl/figure5_dfss_panels"
FIG = OUT / "figures"
TAB = OUT / "tables"

SCORE = FOCUS / "healthy_ref/scores/glide_dfss_eur.score.gz"
C4_GROUP = FOCUS / "healthy_ref/c4_downstream/glide_dfss_eur.scdrs_group.celltype_level4"
CONCORDANCE = BASE / "tables/dfss_ductal_scdrs_gsmap_gene_concordance.tsv"
HEATMAP_PNG = (
    FOCUS
    / "figures/healthy_ref_display_subset/c3_heatmap_ordered_modules/"
    "healthy_ref.C3_trait_assoc_mcz_heatmap.ordered_modules.png"
)
GS_SPOT_TABLE = (
    BASE
    / "downstream_gene_analysis/DFSS_locus_eqtl/tables/"
    "warner_spatial_dfss_ductal_spot_table.tsv.gz"
)
WARNER_H5AD_DIR = (
    Path(f"{HOCA_DATA}/scDRS/analyses/gsmap_warner_salivary_dfss")
    / "inputs/processed_h5ad"
)

LABEL_COL_CANDIDATES = ["celltype_level4", "celltype_state"]
MAIN_GENE = "DEFB1"
RNG_SEED = 17

def clean_label(value: object) -> str:
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "na"}:
        return "Unassigned"
    return text

SHORT_LABELS = {
    "Seromucous acinar cell": "Seromucous acinar",
    "Serous acinar cell": "Serous acinar",
    "MEIS2+ serous acinar cell": "MEIS2+ serous acinar",
    "MEIS2+ Serous acinar cell": "MEIS2+ serous acinar",
    "MUC5B+ TFF3+ mucous acinar cell": "MUC5B+ TFF3+ mucous",
    "MUC5B+ TFF3+ Mucous acinar cell": "MUC5B+ TFF3+ mucous",
    "MUC5B+ TFF3- mucous acinar cell": "MUC5B+ TFF3- mucous",
    "MUC5B+ TFF3- Mucous acinar cell": "MUC5B+ TFF3- mucous",
    "Intercalated duct cell": "Intercalated duct",
    "Luminal excretory duct cell": "Luminal excretory duct",
    "Luminal excretory ductual cell": "Luminal excretory duct",
    "Basal duct cell": "Basal duct",
    "Basal ductal cell": "Basal duct",
    "Striated duct cell": "Striated duct",
    "Striated ductal cell": "Striated duct",
    "Basal duct progenitor": "Basal duct progenitor",
    "MHC-II+ ductal epi": "MHC-II+ ductal epi",
    "MHC-II+ ductal epithelial": "MHC-II+ ductal epi",
    "Myoepithelial": "Myoepithelial",
    "Myoepithelial cell": "Myoepithelial",
}

PALETTE = {
    "Serous acinar": "#8EA9BC",
    "Seromucous acinar": "#2E9FB3",
    "MEIS2+ serous acinar": "#8EA9BC",
    "MUC5B+ TFF3+ mucous": "#D29A22",
    "MUC5B+ TFF3- mucous": "#D29A22",
    "Intercalated duct": "#4FA96F",
    "Basal duct": "#19766F",
    "Basal duct progenitor": "#A57AB8",
    "Luminal excretory duct": "#8F2D2E",
    "Striated duct": "#6E4C9B",
    "Ionocyte": "#7F8954",
    "MHC-II+ ductal epi": "#B23B35",
    "Myoepithelial": "#B96F5B",
    "Other/rare": "#cfcfcf",
}

DRAW_ORDER_B = [
    "Serous acinar",
    "Seromucous acinar",
    "MEIS2+ serous acinar",
    "MUC5B+ TFF3+ mucous",
    "MUC5B+ TFF3- mucous",
    "Myoepithelial",
    "Intercalated duct",
    "Basal duct",
    "Basal duct progenitor",
    "Luminal excretory duct",
    "Striated duct",
    "Ionocyte",
    "MHC-II+ ductal epi",
]

B_LABEL_GROUPS = [
    {
        "label": "Serous acinar",
        "members": ["Serous acinar", "MEIS2+ serous acinar"],
        "color_key": "Serous acinar",
    },
    {
        "label": "Mucous acinar",
        "members": ["MUC5B+ TFF3+ mucous", "MUC5B+ TFF3- mucous"],
        "color_key": "MUC5B+ TFF3+ mucous",
    },
    {
        "label": "Seromucous acinar",
        "members": ["Seromucous acinar"],
        "color_key": "Seromucous acinar",
    },
    {
        "label": "Myoepithelial",
        "members": ["Myoepithelial"],
        "color_key": "Myoepithelial",
    },
    {
        "label": "Intercalated duct",
        "members": ["Intercalated duct"],
        "color_key": "Intercalated duct",
    },
    {
        "label": "Luminal excretory duct",
        "members": ["Luminal excretory duct"],
        "color_key": "Luminal excretory duct",
    },
    {
        "label": "Basal duct",
        "members": ["Basal duct"],
        "color_key": "Basal duct",
    },
    {
        "label": "Basal duct progenitor",
        "members": ["Basal duct progenitor"],
        "color_key": "Basal duct progenitor",
    },
    {
        "label": "Striated duct",
        "members": ["Striated duct"],
        "color_key": "Striated duct",
    },
    {
        "label": "Ionocyte",
        "members": ["Ionocyte"],
        "color_key": "Ionocyte",
    },
    {
        "label": "MHC-II+ ductal epi",
        "members": ["MHC-II+ ductal epi"],
        "color_key": "MHC-II+ ductal epi",
    },
]

B_LABEL_MANUAL_POSITIONS = {
    "Serous acinar": (4.00, -8.55),
    "Mucous acinar": (1.05, 3.30),
    "Seromucous acinar": (-2.25, -6.95),
    "Myoepithelial": (12.20, -0.25),
    "Intercalated duct": (4.20, -0.95),
    "Luminal excretory duct": (-6.35, -2.15),
    "Basal duct": (8.05, 7.35),
    "Basal duct progenitor": (7.45, 4.55),
    "Striated duct": (-0.75, 9.05),
    "Ionocyte": (4.55, 11.05),
    "MHC-II+ ductal epi": (-7.05, 3.45),
}

DUCTAL_C4_ORDER = [
    "Luminal secretory duct cell",
    "Luminal excretory duct cell",
    "Intercalated duct cell",
    "Ionocyte",
    "Basal duct progenitor",
    "Basal duct cell",
    "Striated duct cell",
    "MHC-II+ ductal epi",
]

DUCTAL_C4_DISPLAY = {
    "Luminal secretory duct cell": "Lum. secretory",
    "Luminal excretory duct cell": "Lum. excretory",
    "Intercalated duct cell": "Intercalated",
    "Ionocyte": "Ionocyte",
    "Basal duct progenitor": "Basal prog.",
    "Basal duct cell": "Basal duct",
    "Striated duct cell": "Striated",
    "MHC-II+ ductal epi": "MHC-II+ duct",
}

SALIVARY_SUBTYPE_DISPLAY = {
    "Luminal excretory duct": "Lum. excr.",
    "Ionocyte": "Ionocyte",
    "Striated duct": "Striated",
    "Basal duct": "Basal duct",
    "Basal duct progenitor": "Basal prog.",
    "MUC5B+ TFF3+ mucous": "MUC5B+",
    "MUC5B+ TFF3- mucous": "MUC5B-",
    "Intercalated duct": "Intercal.",
    "MHC-II+ ductal epi": "MHC-II+",
    "Myoepithelial": "Myoepithelial",
    "Seromucous acinar": "Seromucous",
    "Serous acinar": "Serous acinar",
}

G_DUCTAL_SUBTYPE_ORDER = [
    "Luminal excretory duct",
    "Ionocyte",
    "Striated duct",
    "Basal duct",
    "Basal duct progenitor",
    "Intercalated duct",
    "MHC-II+ ductal epi",
]

def ensure_dirs() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

def to_dense_1d(x) -> np.ndarray:
    if sparse.issparse(x):
        return np.asarray(x.toarray()).ravel()
    return np.asarray(x).ravel()

def choose_label_col(a: ad.AnnData) -> str:
    for col in LABEL_COL_CANDIDATES:
        if col in a.obs.columns:
            return col
    raise ValueError(f"None of label columns exist: {LABEL_COL_CANDIDATES}")

def recompute_umap_and_write() -> ad.AnnData:
    if not H5AD.exists():
        raise FileNotFoundError(H5AD)
    a = sc.read_h5ad(H5AD)
    if "X_scVI" not in a.obsm:
        raise KeyError("X_scVI not found in h5ad obsm")

    sc.pp.neighbors(a, use_rep="X_scVI", n_neighbors=20)
    sc.tl.umap(a, min_dist=0.3, random_state=RNG_SEED)
    a.uns["figure5_dfss_umap"] = {
        "use_rep": "X_scVI",
        "n_neighbors": 20,
        "min_dist": 0.3,
        "random_state": RNG_SEED,
        "script": str(Path(__file__).resolve()),
    }
    a.write_h5ad(UMAP_H5AD)
    return a

def attach_scores_and_expression(a: ad.AnnData) -> pd.DataFrame:
    label_col = choose_label_col(a)
    obs = a.obs.copy()
    obs["cell_id"] = obs.index.astype(str)
    obs["celltype_label_raw"] = obs[label_col].map(clean_label)
    obs["celltype_label"] = obs["celltype_label_raw"].map(lambda x: SHORT_LABELS.get(x, x))
    obs["UMAP1"] = np.asarray(a.obsm["X_umap"])[:, 0]
    obs["UMAP2"] = np.asarray(a.obsm["X_umap"])[:, 1]

    if MAIN_GENE not in a.var_names:
        raise KeyError(f"{MAIN_GENE} not found in var_names")
    gene_x = to_dense_1d(a[:, MAIN_GENE].X).astype(float)
    obs[f"{MAIN_GENE}_expr"] = gene_x
    obs[f"{MAIN_GENE}_detected"] = gene_x > 0

    score = pd.read_csv(SCORE, sep="\t", index_col=0)
    score = score[["norm_score", "zscore", "pval", "nlog10_pval"]].copy()
    score.columns = ["dfss_norm_score", "dfss_zscore", "dfss_pval", "dfss_nlog10_pval"]
    obs = obs.join(score, how="left")
    obs.to_csv(TAB / "salivary_epithelium_umap_dfss_cell_table.tsv.gz", sep="\t", index=False, compression="gzip")

    meta = {
        "n_cells": int(a.n_obs),
        "n_genes": int(a.n_vars),
        "label_column": label_col,
        "n_dfss_score_matched": int(obs["dfss_norm_score"].notna().sum()),
        "dfss_score_file": str(SCORE),
        "h5ad": str(H5AD),
    }
    (TAB / "panel_generation_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return obs

def plot_ordered(df: pd.DataFrame, value: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    if value is None:
        return df.iloc[rng.permutation(len(df))].copy()
    return df.sort_values(value, na_position="first").copy()

def finish_umap(ax, show_axis_labels: bool = True) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP1" if show_axis_labels else "", fontsize=7)
    ax.set_ylabel("UMAP2" if show_axis_labels else "", fontsize=7)
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_visible(False)

def make_grouped_umap_label_df(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for spec in B_LABEL_GROUPS:
        members = list(spec["members"])
        sub = df[df["celltype_label"].isin(members)]
        if sub.empty:
            continue
        rows.append(
            {
                "umap_label": spec["label"],
                "text": textwrap.fill(str(spec["label"]), width=18),
                "anchor_x": float(np.nanmedian(sub["UMAP1"])),
                "anchor_y": float(np.nanmedian(sub["UMAP2"])),
                "color_key": spec["color_key"],
                "members": ";".join(members),
                "n_cells": int(len(sub)),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "B_salivary_epithelium_umap_selected_labels.tsv", sep="\t", index=False)
    return out

def repel_label_positions(ax, label_df: pd.DataFrame, font_size: float = 5.25) -> list[dict[str, object]]:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xr = x1 - x0
    yr = y1 - y0
    items: list[dict[str, object]] = []
    size_factor = font_size / 2.25
    for row in label_df.to_dict(orient="records"):
        text = str(row["text"])
        longest = max(len(line) for line in text.split("\n"))
        x = float(row["anchor_x"])
        y = float(row["anchor_y"])
        items.append(
            {
                "label": str(row["umap_label"]),
                "text": text,
                "anchor_x": x,
                "anchor_y": y,
                "x": x,
                "y": y,
                "color_key": str(row["color_key"]),
                "w": size_factor * max(0.090 * xr, 0.0085 * xr * longest),
                "h": size_factor * max(0.055 * yr, 0.036 * yr * len(text.split("\n"))),
            }
        )

    for _ in range(300):
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a = items[i]
                b = items[j]
                dx = float(a["x"]) - float(b["x"])
                dy = float(a["y"]) - float(b["y"])
                overlap_x = (float(a["w"]) + float(b["w"])) / 2 - abs(dx)
                overlap_y = (float(a["h"]) + float(b["h"])) / 2 - abs(dy)
                if overlap_x <= 0 or overlap_y <= 0:
                    continue
                if abs(dx) < 1e-8:
                    dx = 1e-8
                if abs(dy) < 1e-8:
                    dy = 1e-8
                sx = np.sign(dx) * overlap_x * 0.10
                sy = np.sign(dy) * overlap_y * 0.10
                a["x"] = float(a["x"]) + sx
                b["x"] = float(b["x"]) - sx
                a["y"] = float(a["y"]) + sy
                b["y"] = float(b["y"]) - sy
                moved = True
        for item in items:
            item["x"] = float(item["x"]) * 0.990 + float(item["anchor_x"]) * 0.010
            item["y"] = float(item["y"]) * 0.990 + float(item["anchor_y"]) * 0.010
            item["x"] = min(max(float(item["x"]), x0 + 0.025 * xr), x1 - 0.025 * xr)
            item["y"] = min(max(float(item["y"]), y0 + 0.025 * yr), y1 - 0.025 * yr)
        if not moved:
            break
    for item in items:
        manual = B_LABEL_MANUAL_POSITIONS.get(str(item["label"]))
        if manual is not None:
            item["x"], item["y"] = manual
    return items

def save_fig(fig, name: str, transparent: bool = False) -> None:
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", transparent=transparent)
    fig.savefig(FIG / f"{name}.png", dpi=360, bbox_inches="tight", transparent=transparent)
    plt.close(fig)

def darken_color(color: str, factor: float = 0.50) -> tuple[float, float, float]:
    rgb = np.array(mpl.colors.to_rgb(color))
    return tuple(np.clip(rgb * factor, 0, 1))

def panel_b_subtype_umap(df: pd.DataFrame) -> None:
    d = plot_ordered(df)
    label_df = make_grouped_umap_label_df(d)
    fig, ax = plt.subplots(figsize=(3.05, 3.05), dpi=360)
    for lab in DRAW_ORDER_B:
        sub = d[d["celltype_label"] == lab]
        if sub.empty:
            continue
        n = len(sub)
        is_large = n >= 5000
        is_rare = n < 800
        alpha = 1.0
        size = 0.26 if is_large else (0.42 if is_rare else 0.32)
        ax.scatter(
            sub["UMAP1"],
            sub["UMAP2"],
            c=PALETTE.get(lab, "#bdbdbd"),
            s=size,
            linewidths=0,
            alpha=alpha,
            rasterized=False,
            zorder=2 if is_large else (4 if is_rare else 3),
        )
    other = d[~d["celltype_label"].isin(DRAW_ORDER_B)]
    if len(other):
        ax.scatter(
            other["UMAP1"],
            other["UMAP2"],
            c="#cfcfcf",
            s=0.22,
            linewidths=0,
            alpha=1.0,
            rasterized=False,
            zorder=1,
        )
    xpad = 0.13 * (float(d["UMAP1"].max()) - float(d["UMAP1"].min()))
    ypad = 0.13 * (float(d["UMAP2"].max()) - float(d["UMAP2"].min()))
    ax.set_xlim(float(d["UMAP1"].min()) - xpad, float(d["UMAP1"].max()) + xpad)
    ax.set_ylim(float(d["UMAP2"].min()) - ypad, float(d["UMAP2"].max()) + ypad)
    ax.set_title("Gland epithelial subtypes", fontsize=7.5, pad=1.5)
    finish_umap(ax, show_axis_labels=False)
    items = repel_label_positions(ax, label_df, font_size=5.25)
    for item in items:
        label_color = darken_color(PALETTE.get(str(item["color_key"]), "#333333"), factor=0.44)
        if abs(float(item["x"]) - float(item["anchor_x"])) > 0.20 or abs(float(item["y"]) - float(item["anchor_y"])) > 0.20:
            ax.plot(
                [float(item["anchor_x"]), float(item["x"])],
                [float(item["anchor_y"]), float(item["y"])],
                color=label_color,
                lw=0.22,
                alpha=0.55,
                zorder=5,
            )
        txt = ax.text(
            float(item["x"]),
            float(item["y"]),
            str(item["text"]),
            fontsize=5.25,
            weight="bold",
            ha="center",
            va="center",
            color=label_color,
            zorder=6,
        )
        txt.set_path_effects([path_effects.withStroke(linewidth=0.75, foreground="white", alpha=0.86)])
    pd.DataFrame(
        [{"celltype_label": k, "color": v, "label_color": mpl.colors.to_hex(darken_color(v, 0.44))} for k, v in PALETTE.items()]
    ).to_csv(TAB / "B_salivary_epithelium_umap_palette.tsv", sep="\t", index=False)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    save_fig(fig, "B_salivary_epithelium_umap_celltype_level4", transparent=True)

def panel_c_dfss_score_umap(df: pd.DataFrame) -> None:
    d = plot_ordered(df, "dfss_norm_score")
    vals = d["dfss_norm_score"].to_numpy(dtype=float)
    q = {p: float(np.nanquantile(vals, p)) for p in [0.005, 0.50, 0.75, 0.90, 0.95, 0.98, 0.995]}
    raw_anchors = [q[0.005], 0.0, q[0.50], q[0.75], q[0.90], q[0.95], q[0.98], q[0.995]]
    raw_positions = [0.00, 0.10, 0.20, 0.32, 0.50, 0.68, 0.88, 1.00]
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "dfss_gray_gold_ruby_raw_tail",
        [
            "#708d91",
            "#d9ded7",
            "#f2df9b",
            "#e79542",
            "#bc3d37",
            "#5d102b",
        ],
        N=256,
    )
    fig, ax = plt.subplots(figsize=(2.35, 2.35), dpi=360)
    sca = ax.scatter(
        d["UMAP1"],
        d["UMAP2"],
        c=np.interp(d["dfss_norm_score"].to_numpy(dtype=float), raw_anchors, raw_positions, left=0.0, right=1.0),
        cmap=cmap,
        norm=Normalize(vmin=0, vmax=1),
        s=0.18,
        linewidths=0,
        alpha=1.0,
        rasterized=False,
    )
    ax.set_title("DFSS scDRS score", fontsize=7.5, pad=2)
    finish_umap(ax, show_axis_labels=False)
    cb = fig.colorbar(sca, ax=ax, fraction=0.018, pad=0.006, shrink=0.54, aspect=18)
    tick_values = np.array([0.0, 1.0, 2.0, 3.0])
    tick_positions = np.interp(tick_values, raw_anchors, raw_positions, left=0.0, right=1.0)
    cb.set_ticks(tick_positions)
    cb.set_ticklabels([f"{x:g}" for x in tick_values])
    cb.set_label("scDRS score", fontsize=4.7)
    cb.ax.tick_params(labelsize=4.5, length=1.0, width=0.35)
    cb.outline.set_linewidth(0.35)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    save_fig(fig, "C_salivary_epithelium_umap_DFSS_scDRS_norm_score", transparent=True)

def panel_f_defb1_expression_umap(df: pd.DataFrame) -> None:
    d = plot_ordered(df, f"{MAIN_GENE}_expr")
    vals = d[f"{MAIN_GENE}_expr"].to_numpy(dtype=float)
    q = {p: float(np.nanquantile(vals, p)) for p in [0.75, 0.90, 0.95, 0.98, 0.995]}
    expr_anchors = [0.0, q[0.75], q[0.90], q[0.95], q[0.98], q[0.995]]
    expr_positions = [0.00, 0.12, 0.38, 0.62, 0.82, 1.00]
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "defb1_gray_lavender_cranberry",
        ["#eeece8", "#d8d4dc", "#c49bb4", "#b85d74", "#8b2545", "#3b1224"],
        N=256,
    )
    fig, ax = plt.subplots(figsize=(2.35, 2.35), dpi=360)
    sca = ax.scatter(
        d["UMAP1"],
        d["UMAP2"],
        c=np.interp(vals, expr_anchors, expr_positions, left=0.0, right=1.0),
        cmap=cmap,
        norm=Normalize(vmin=0, vmax=1),
        s=0.18,
        linewidths=0,
        alpha=1.0,
        rasterized=False,
    )
    ax.set_title("DEFB1 expression", fontsize=7.5, pad=2)
    finish_umap(ax, show_axis_labels=False)
    cb = fig.colorbar(sca, ax=ax, fraction=0.018, pad=0.006, shrink=0.54, aspect=18)
    tick_values = np.array([0.0, 2.0, 4.0, 5.0])
    tick_positions = np.interp(tick_values, expr_anchors, expr_positions, left=0.0, right=1.0)
    cb.set_ticks(tick_positions)
    cb.set_ticklabels([f"{x:g}" for x in tick_values])
    cb.set_label("Expression", fontsize=4.7)
    cb.ax.tick_params(labelsize=4.5, length=1.0, width=0.35)
    cb.outline.set_linewidth(0.35)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    save_fig(fig, "F_salivary_epithelium_umap_expression", transparent=True)

def summarize_defb1_by_subtype(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby("celltype_label", dropna=False)
        .agg(
            n_cells=("cell_id", "size"),
            mean_expr=(f"{MAIN_GENE}_expr", "mean"),
            median_expr=(f"{MAIN_GENE}_expr", "median"),
            pct_detected=(f"{MAIN_GENE}_detected", lambda x: 100.0 * float(np.mean(x))),
            mean_dfss_score=("dfss_norm_score", "mean"),
        )
        .reset_index()
    )
    out = out[out["celltype_label"] != "Unassigned"].copy()
    out = out.sort_values(["mean_expr", "pct_detected"], ascending=False)
    out.to_csv(TAB / "G_expression_by_salivary_epithelial_subtype.tsv", sep="\t", index=False)
    return out

def panel_g_defb1_dotplot(df: pd.DataFrame) -> None:
    summary = summarize_defb1_by_subtype(df)
    summary = summary[summary["celltype_label"].isin(G_DUCTAL_SUBTYPE_ORDER)].copy()
    order = [x for x in G_DUCTAL_SUBTYPE_ORDER if x in set(summary["celltype_label"])]
    summary = summary.set_index("celltype_label").loc[order].reset_index()
    summary["celltype_label"] = pd.Categorical(summary["celltype_label"], categories=order[::-1], ordered=True)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "defb1_gray_lavender_cranberry",
        ["#eeece8", "#d8d4dc", "#c49bb4", "#b85d74", "#8b2545", "#3b1224"],
        N=256,
    )
    fig, ax = plt.subplots(figsize=(1.9, 4.75), dpi=360)
    y = summary["celltype_label"].cat.codes
    size = np.clip(summary["pct_detected"], 0, 100) * 0.72 + 6
    ax.scatter(
        summary["mean_expr"],
        y,
        s=size,
        c=summary["mean_expr"],
        cmap=cmap,
        edgecolor="#252525",
        linewidth=0.45,
        vmin=0,
        vmax=max(5.0, float(summary["mean_expr"].max())),
    )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(
        [SALIVARY_SUBTYPE_DISPLAY.get(x, x) for x in order[::-1]],
        fontsize=10.3,
    )
    ax.set_xlim(0, max(4.05, summary["mean_expr"].max() * 1.10))
    ax.set_xlabel("Mean\nexpression", fontsize=9.4, labelpad=5)
    ax.set_ylabel("")
    ax.set_title("DEFB1\nexpression", fontsize=11.0, pad=4)
    ax.grid(axis="y", color="#e5e5e5", lw=0.35)
    ax.grid(axis="x", color="#f0f0f0", lw=0.30)
    ax.tick_params(axis="x", labelsize=8.8, length=2.2)
    ax.tick_params(axis="y", length=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_linewidth(0.45)
    ax.spines["bottom"].set_linewidth(0.45)
    for pct in [25, 75]:
        ax.scatter([], [], s=pct * 0.72 + 6, c="#c49bb4", edgecolor="#252525", linewidth=0.45, label=f"{pct}%")
    ax.legend(
        title="Detected",
        frameon=False,
        fontsize=6.8,
        title_fontsize=6.8,
        loc="lower right",
        ncol=1,
        handletextpad=0.25,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.57, right=0.96, bottom=0.15, top=0.90)
    fig.savefig(FIG / "G_salivary_epithelium_dotplot_by_subtype.pdf")
    fig.savefig(FIG / "G_salivary_epithelium_dotplot_by_subtype.png", dpi=360)
    plt.close(fig)

def panel_d_c4_bar() -> None:
    d = pd.read_csv(C4_GROUP, sep="\t")
    d = d[d["group"].isin(DUCTAL_C4_ORDER)].copy()
    if d.empty:
        raise ValueError("No ductal celltype_level4 groups found in celltype_level4 downstream file")
    d["group"] = pd.Categorical(d["group"], categories=DUCTAL_C4_ORDER, ordered=True)
    d = d.sort_values("assoc_mcz", ascending=True)
    d.to_csv(TAB / "D_glide_dfss_eur_ductal_C4_assoc_mcz.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(1.9, 4.75), dpi=360)
    vals = d["assoc_mcz"].to_numpy(dtype=float)
    norm = Normalize(vmin=max(0.0, float(vals.min()) - 0.15), vmax=float(vals.max()) + 0.15)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "ductal_dot_caries",
        ["#d8e5a2", "#d89b6e", "#9b343a"],
        N=256,
    )
    y = np.arange(len(d))
    ax.scatter(
        vals,
        y,
        s=72,
        c=vals,
        cmap=cmap,
        norm=norm,
        edgecolor="#303030",
        linewidth=0.55,
        zorder=3,
    )
    ax.axvline(0, color="#4a4a4a", lw=0.55, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [DUCTAL_C4_DISPLAY.get(x, x) for x in d["group"].astype(str)],
        fontsize=10.3,
    )
    ax.set_xlabel("scDRS group\nassociation z", fontsize=9.4, labelpad=5)
    ax.set_ylabel("")
    ax.set_title("Caries\nDuctal subtypes", fontsize=11.0, pad=4)
    ax.tick_params(axis="x", labelsize=8.8, length=2.2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", lw=0.45)
    ax.grid(axis="y", color="#f0f0f0", lw=0.35)
    ax.set_ylim(-0.55, len(d) - 0.45)
    ax.set_xlim(0, max(3.6, float(vals.max()) * 1.12))
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    fig.subplots_adjust(left=0.49, right=0.96, bottom=0.15, top=0.93)
    save_fig(fig, "D_Caries_DFSS_C4_ductal_subtype_bar")

def panel_e_candidate_scatter() -> None:
    d = pd.read_csv(CONCORDANCE, sep="\t")
    d = d.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["scdrs_priority_percentile", "gsmap_spatial_gene_support_percentile"]
    )
    d["joint_rank_score"] = 1 - (d["rank_joint"] - 1) / max(float(d["rank_joint"].max() - 1), 1.0)
    d["alpha"] = 0.18 + 0.58 * d["joint_rank_score"].clip(0, 1)
    d.to_csv(TAB / "E_dfss_ductal_scdrs_gsmap_gene_concordance_used.tsv", sep="\t", index=False)
    defb1 = d[d["gene_symbol"] == MAIN_GENE].iloc[0]
    defb1_magma = 0.0 if pd.isna(defb1["magma_neglog10p"]) else float(np.clip(defb1["magma_neglog10p"], 0, 5))
    defb1_point_size = 7 + 20 * defb1_magma / 5.0
    defb1_stroke_color = "#7a003f"
    defb1_fill = mpl.cm.viridis(float(0.5 if pd.isna(defb1["c3_specificity_percentile_all_genes"]) else defb1["c3_specificity_percentile_all_genes"]))

    fig, ax = plt.subplots(figsize=(2.65, 2.65), dpi=360)
    colors = mpl.cm.viridis(d["c3_specificity_percentile_all_genes"].fillna(0.5).to_numpy())
    colors[:, 3] = d["alpha"].to_numpy()
    sizes = 7 + 20 * d["magma_neglog10p"].fillna(0).clip(0, 5).to_numpy() / 5.0
    ax.scatter(
        d["scdrs_priority_percentile"],
        d["gsmap_spatial_gene_support_percentile"],
        s=sizes,
        c=colors,
        edgecolor="none",
        rasterized=True,
    )
    ax.scatter(
        [defb1["scdrs_priority_percentile"]],
        [defb1["gsmap_spatial_gene_support_percentile"]],
        s=defb1_point_size,
        c=[defb1_fill],
        edgecolors=defb1_stroke_color,
        linewidth=0.95,
        zorder=6,
    )
    ax.annotate(
        "DEFB1",
        xy=(defb1["scdrs_priority_percentile"], defb1["gsmap_spatial_gene_support_percentile"]),
        xytext=(15, 18),
        textcoords="offset points",
        fontsize=6.8,
        weight="bold",
        color=defb1_stroke_color,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color=defb1_stroke_color, lw=0.50),
        path_effects=[path_effects.withStroke(linewidth=1.8, foreground="white", alpha=0.94)],
    )
    ax.axvline(0.90, color="#595959", ls="--", lw=0.45, alpha=0.75)
    ax.axhline(0.95, color="#595959", ls="--", lw=0.45, alpha=0.75)
    ax.set_xlim(-0.02, 1.04)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("scDRS-aligned gene priority percentile", fontsize=6.3)
    ax.set_ylabel("gsMAP spatial support percentile", fontsize=6.3)
    ax.set_title("Caries x ductal candidate genes", fontsize=7.5, pad=2)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=5.7, length=2)
    ax.grid(color="#e4e4e4", lw=0.35)
    sm = mpl.cm.ScalarMappable(
        norm=Normalize(vmin=0, vmax=1),
        cmap="viridis",
    )
    cb = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.018)
    cb.set_label("Ductal specificity percentile", fontsize=5.4)
    cb.ax.tick_params(labelsize=5.0, length=1.3)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    save_fig(fig, "E_DFSS_ductal_scDRS_gsMAP_gene_priority")

def load_warner_hires_image(sample: str) -> np.ndarray | None:
    path = WARNER_H5AD_DIR / f"{sample}.warner_gsmap_ready.h5ad"
    if not path.exists():
        return None
    a = ad.read_h5ad(path, backed="r")
    for lib in a.uns.get("spatial", {}).values():
        if isinstance(lib, dict) and "images" in lib and "hires" in lib["images"]:
            return np.asarray(lib["images"]["hires"])
    return None

def style_warner_axis(ax, sub: pd.DataFrame, hires: bool, pad: float = 60.0, frame: bool = False) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    if hires:
        ax.set_xlim(float(sub["spatial_x_hires"].min()) - pad, float(sub["spatial_x_hires"].max()) + pad)
        ax.set_ylim(float(sub["spatial_y_hires"].max()) + pad, float(sub["spatial_y_hires"].min()) - pad)
    else:
        ax.set_xlim(float(sub["spatial_x"].min()) - pad, float(sub["spatial_x"].max()) + pad)
        ax.set_ylim(float(sub["spatial_y"].max()) + pad, float(sub["spatial_y"].min()) - pad)
    for spine in ax.spines.values():
        spine.set_visible(frame)
        spine.set_linewidth(0.75)
        spine.set_color("#252525")

def save_warner_panel(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=360, bbox_inches="tight")
    plt.close(fig)

def estimate_hex_radius(sub: pd.DataFrame, x_col: str, y_col: str, shrink: float = 0.92) -> tuple[float, float]:
    xy = sub[[x_col, y_col]].dropna().to_numpy(dtype=float)
    if len(xy) < 2:
        return 1.0, np.nan
    dist, _ = cKDTree(xy).query(xy, k=2)
    pitch = float(np.nanmedian(dist[:, 1]))
    radius = shrink * pitch / np.sqrt(3.0)
    return radius, pitch

def add_hex_tiles(
    ax,
    sub: pd.DataFrame,
    x_col: str,
    y_col: str,
    radius: float,
    values: pd.Series | np.ndarray | None = None,
    cmap: mpl.colors.Colormap | str | None = None,
    norm: mpl.colors.Normalize | None = None,
    facecolor: str | tuple | None = None,
    edgecolor: str | tuple = "#ffffff",
    linewidth: float = 0.12,
    alpha: float = 0.95,
    zorder: int = 3,
):
    patches = [
        mpatches.RegularPolygon(
            (float(x), float(y)),
            numVertices=6,
            radius=radius,
            orientation=0.0,
        )
        for x, y in zip(sub[x_col], sub[y_col])
    ]
    coll = PatchCollection(
        patches,
        match_original=False,
        cmap=cmap,
        norm=norm,
        edgecolors=edgecolor,
        linewidths=linewidth,
        alpha=alpha,
        zorder=zorder,
    )
    if values is not None:
        coll.set_array(np.asarray(values, dtype=float))
    if facecolor is not None:
        coll.set_facecolor(facecolor)
    ax.add_collection(coll)
    return coll

def plot_warner_spatial_panels() -> None:
    if not GS_SPOT_TABLE.exists():
        raise FileNotFoundError(GS_SPOT_TABLE)
    all_spots = pd.read_csv(GS_SPOT_TABLE, sep="\t")
    sub = all_spots[all_spots["sample_name"].eq("block_09")].copy()
    if sub.empty:
        raise ValueError("No rows found in Warner spatial spot table")
    sub.to_csv(TAB / "H_Warner_spatial_spot_table_used.tsv", sep="\t", index=False)

    img = load_warner_hires_image("block_09")
    expr_norm = Normalize(vmin=0, vmax=max(1.0, float(np.nanpercentile(sub["defb1_expr"], 98))))
    expr_cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "warner_defb1_expr",
        ["#f6f0eb", "#dfcad7", "#c389a6", "#a7446a", "#671038"],
        N=256,
    )
    z_abs = max(1.8, min(3.0, float(np.nanpercentile(np.abs(sub["gsmap_z"]), 98))))
    z_norm = TwoSlopeNorm(vmin=-z_abs, vcenter=0, vmax=z_abs)
    z_cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "warner_dfss_z",
        ["#2c6670", "#91b7b1", "#f2eadb", "#d98b53", "#8e2445"],
        N=256,
    )
    ductal_norm = Normalize(vmin=0, vmax=max(1.0, float(np.nanpercentile(sub["ductal_abundance"], 98))))
    ductal_cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "warner_ductal_abundance",
        ["#f0eee6", "#b7d7d0", "#55aea4", "#167b83", "#243b53"],
        N=256,
    )

    raw_radius, raw_pitch = estimate_hex_radius(sub, "spatial_x", "spatial_y", shrink=0.98)
    hires_radius, hires_pitch = estimate_hex_radius(sub, "spatial_x_hires", "spatial_y_hires", shrink=0.98)
    with open(TAB / "H_Warner_hex_tile_metadata.json", "w") as fh:
        json.dump(
            {
                "sample_name": "block_09",
                "raw_pitch": raw_pitch,
                "raw_hex_radius": raw_radius,
                "hires_pitch": hires_pitch,
                "hires_hex_radius": hires_radius,
                "radius_formula": "0.98 * median_nearest_neighbor_pitch / sqrt(3)",
                "orientation_degrees": 0.0,
            },
            fh,
            indent=2,
        )

    fig, ax = plt.subplots(figsize=(2.0, 2.35), dpi=360)
    sc = add_hex_tiles(
        ax,
        sub,
        "spatial_x",
        "spatial_y",
        radius=raw_radius,
        values=sub["defb1_expr"],
        cmap=expr_cmap,
        norm=expr_norm,
        edgecolor="#ffffff",
        linewidth=0.10,
        alpha=0.98,
    )
    ax.set_title("DEFB1 expression", fontsize=7.2, pad=1.5)
    style_warner_axis(ax, sub, hires=False, frame=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.034, pad=0.010, shrink=0.66, aspect=18)
    cb.set_label("log1p(CP10K)", fontsize=4.8)
    cb.ax.tick_params(labelsize=4.5, length=1.0, width=0.35)
    cb.outline.set_linewidth(0.35)
    save_warner_panel(fig, "H1_Warner_expression_hex")

    fig, ax = plt.subplots(figsize=(2.0, 2.35), dpi=360)
    sc = add_hex_tiles(
        ax,
        sub,
        "spatial_x",
        "spatial_y",
        radius=raw_radius,
        values=sub["gsmap_z"],
        cmap=z_cmap,
        norm=z_norm,
        edgecolor="#ffffff",
        linewidth=0.10,
        alpha=0.98,
    )
    ax.set_title("Caries gsMAP z", fontsize=7.2, pad=1.5)
    style_warner_axis(ax, sub, hires=False, frame=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.034, pad=0.010, shrink=0.66, aspect=18)
    cb.set_label("z", fontsize=4.8)
    cb.ax.tick_params(labelsize=4.5, length=1.0, width=0.35)
    cb.outline.set_linewidth(0.35)
    save_warner_panel(fig, "H2_Warner_DFSS_gsMAP_z_hex")

    fig, ax = plt.subplots(figsize=(2.0, 2.35), dpi=360)
    sc = add_hex_tiles(
        ax,
        sub,
        "spatial_x",
        "spatial_y",
        radius=raw_radius,
        values=sub["ductal_abundance"],
        cmap=ductal_cmap,
        norm=ductal_norm,
        edgecolor="#ffffff",
        linewidth=0.10,
        alpha=0.98,
    )
    ax.set_title("Ductal abundance", fontsize=7.2, pad=1.5)
    style_warner_axis(ax, sub, hires=False, frame=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.034, pad=0.010, shrink=0.66, aspect=18)
    cb.set_label("abundance", fontsize=4.8)
    cb.ax.tick_params(labelsize=4.5, length=1.0, width=0.35)
    cb.outline.set_linewidth(0.35)
    save_warner_panel(fig, "H3_Warner_ductal_abundance_hex")

    fig, ax = plt.subplots(figsize=(2.0, 2.35), dpi=360)
    if img is not None:
        ax.imshow(img, origin="upper", alpha=0.90)
    other = ~(sub["ductal_region"] | sub["dfss_high"] | sub["triple_overlap"])
    add_hex_tiles(
        ax,
        sub.loc[other],
        "spatial_x_hires",
        "spatial_y_hires",
        radius=hires_radius,
        facecolor="#444444",
        edgecolor="none",
        linewidth=0,
        alpha=0.18,
        zorder=2,
    )
    add_hex_tiles(
        ax,
        sub.loc[sub["ductal_region"]],
        "spatial_x_hires",
        "spatial_y_hires",
        radius=hires_radius,
        facecolor="#168f8a",
        edgecolor="#0b5553",
        linewidth=0.12,
        alpha=0.62,
        zorder=3,
    )
    add_hex_tiles(
        ax,
        sub.loc[sub["dfss_high"]],
        "spatial_x_hires",
        "spatial_y_hires",
        radius=hires_radius,
        facecolor="none",
        edgecolor="#c84732",
        linewidth=0.55,
        alpha=0.98,
        zorder=4,
    )
    add_hex_tiles(
        ax,
        sub.loc[sub["triple_overlap"]],
        "spatial_x_hires",
        "spatial_y_hires",
        radius=hires_radius,
        facecolor="#8b1238",
        edgecolor="#4a0a1d",
        linewidth=0.14,
        alpha=0.98,
        zorder=5,
    )
    ax.set_title("Spatial overlap", fontsize=7.2, pad=1.5)
    style_warner_axis(ax, sub, hires=True)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#168f8a", edgecolor="#0b5553", label="ductal-rich", alpha=0.62),
            mpatches.Patch(facecolor="none", edgecolor="#c84732", label="top Caries z", linewidth=0.75),
            mpatches.Patch(facecolor="#8b1238", edgecolor="#4a0a1d", label="overlap"),
        ],
        frameon=True,
        fontsize=4.3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        borderpad=0.22,
        handletextpad=0.25,
        columnspacing=0.35,
    )
    save_warner_panel(fig, "H4_Warner_spatial_overlap_hex")

    panel_names = [
        "H1_Warner_expression_hex",
        "H2_Warner_DFSS_gsMAP_z_hex",
        "H3_Warner_ductal_abundance_hex",
        "H4_Warner_spatial_overlap_hex",
    ]
    fig = plt.figure(figsize=(7.8, 2.25), dpi=360)
    for i, name in enumerate(panel_names):
        add_image_panel(fig, [0.005 + i * 0.248, 0.02, 0.245, 0.94], FIG / f"{name}.png")
    fig.savefig(FIG / "H_Warner_DFSS_ductal_spatial_support.pdf", bbox_inches="tight")
    fig.savefig(FIG / "H_Warner_DFSS_ductal_spatial_support.png", dpi=360, bbox_inches="tight")
    plt.close(fig)

def add_image_panel(fig, rect, image_path: Path, label: str | None = None) -> None:
    ax = fig.add_axes(rect)
    img = mpimg.imread(image_path)
    ax.imshow(img)
    ax.set_axis_off()
    if label:
        ax.text(
            0.01,
            0.99,
            label,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=11,
            weight="bold",
            color="black",
            path_effects=[path_effects.withStroke(linewidth=2.2, foreground="white", alpha=0.95)],
        )

def make_layouts() -> None:
    panel_paths = {
        "B": FIG / "B_salivary_epithelium_umap_celltype_level4.png",
        "C": FIG / "C_salivary_epithelium_umap_DFSS_scDRS_norm_score.png",
        "D": FIG / "D_Caries_DFSS_C4_ductal_subtype_bar.png",
        "E": FIG / "E_DFSS_ductal_scDRS_gsMAP_gene_priority.png",
        "F": FIG / "F_salivary_epithelium_umap_expression.png",
        "G": FIG / "G_salivary_epithelium_dotplot_by_subtype.png",
        "H": FIG / "H_Warner_DFSS_ductal_spatial_support.png",
    }
    missing = [str(p) for p in panel_paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing panel pngs for layout: {missing}")

    fig = plt.figure(figsize=(7.2, 5.3), dpi=300)
    add_image_panel(fig, [0.02, 0.58, 0.28, 0.34], panel_paths["B"], "B")
    add_image_panel(fig, [0.33, 0.58, 0.28, 0.34], panel_paths["C"], "C")
    add_image_panel(fig, [0.66, 0.58, 0.30, 0.34], panel_paths["D"], "D")
    add_image_panel(fig, [0.02, 0.31, 0.36, 0.24], panel_paths["E"], "E")
    add_image_panel(fig, [0.42, 0.31, 0.27, 0.24], panel_paths["F"], "F")
    add_image_panel(fig, [0.72, 0.31, 0.24, 0.24], panel_paths["G"], "G")
    add_image_panel(fig, [0.02, 0.02, 0.94, 0.25], panel_paths["H"], "H")
    fig.savefig(FIG / "figure5_DFSS_right_block_layout.pdf", bbox_inches="tight")
    fig.savefig(FIG / "figure5_DFSS_right_block_layout.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    if HEATMAP_PNG.exists():
        fig = plt.figure(figsize=(9.6, 6.35), dpi=300)
        add_image_panel(fig, [0.01, 0.05, 0.34, 0.90], HEATMAP_PNG, "A")
        add_image_panel(fig, [0.39, 0.66, 0.17, 0.25], panel_paths["B"], "B")
        add_image_panel(fig, [0.59, 0.66, 0.17, 0.25], panel_paths["C"], "C")
        add_image_panel(fig, [0.79, 0.66, 0.18, 0.25], panel_paths["D"], "D")
        add_image_panel(fig, [0.39, 0.39, 0.25, 0.22], panel_paths["E"], "E")
        add_image_panel(fig, [0.65, 0.39, 0.15, 0.22], panel_paths["F"], "F")
        add_image_panel(fig, [0.81, 0.39, 0.16, 0.22], panel_paths["G"], "G")
        add_image_panel(fig, [0.39, 0.05, 0.58, 0.27], panel_paths["H"], "H")
        fig.savefig(FIG / "figure5_DFSS_full_layout_with_heatmap.pdf", bbox_inches="tight")
        fig.savefig(FIG / "figure5_DFSS_full_layout_with_heatmap.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate DFSS panels.")
    parser.add_argument(
        "--skip-umap",
        action="store_true",
        help="Reuse the embedding an earlier run wrote instead of recomputing it.",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    ensure_dirs()
    sns.set_theme(style="white", font="DejaVu Sans")
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["axes.linewidth"] = 0.55

    a = sc.read_h5ad(UMAP_H5AD) if args.skip_umap else recompute_umap_and_write()
    df = attach_scores_and_expression(a)
    panel_b_subtype_umap(df)
    panel_c_dfss_score_umap(df)
    panel_d_c4_bar()
    panel_e_candidate_scatter()
    panel_f_defb1_expression_umap(df)
    panel_g_defb1_dotplot(df)
    plot_warner_spatial_panels()
    make_layouts()

    print("Wrote panels to:", FIG)
    print("Wrote tables to:", TAB)
    print("Cells:", len(df), "DFSS score matched:", int(df["dfss_norm_score"].notna().sum()))
    print("Top DEFB1 subtypes:")
    print(
        pd.read_csv(TAB / "G_expression_by_salivary_epithelial_subtype.tsv", sep="\t")
        .head(8)
        .to_string(index=False)
    )

if __name__ == "__main__":
    main()
