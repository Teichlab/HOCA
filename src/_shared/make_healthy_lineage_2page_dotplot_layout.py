#!/usr/bin/env python3

"""Two-page healthy lineage supplement layout using compact marker dotplots.

Also writes the same two-page layout with compact marker heatmaps instead of dotplots.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
import re

RESOURCES = Path(os.environ.get("HOCA_PKG", ".")) / "resources"
import sys

import anndata as ad
import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(f"{HOCA_DATA}/h5ad")
OUT = ROOT / "supplement_lineage_layout_portrait_2page_healthy"
DOT_DIR = OUT / "compact_marker_dotplots"
HEAT_DIR = OUT / "compact_marker_heatmaps"
OUT.mkdir(parents=True, exist_ok=True)
DOT_DIR.mkdir(parents=True, exist_ok=True)
HEAT_DIR.mkdir(parents=True, exist_ok=True)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from lineage_layout_helpers import (  # noqa: E402
    INTERMEDIATE,
    PAGE_H,
    PAGE_W,
    display_label,
    place_image,
)

LOWQ_RE = re.compile(r"(?:lowq|low\s*q|lowq_r2|doublet|doulet)", re.IGNORECASE)

HEALTHY_H5AD = {
    "T / NK / ILC": ROOT / "healthy_lineages_plotting/Healthy_T_scVI_well_annotated.h5ad",
    "B / plasma": ROOT / "healthy_lineages_plotting/Healthy_B_scVI_well_annotated.h5ad",
    "Myeloid": ROOT / "healthy_lineages_plotting/Healthy_myeloid_scVI_well_annotated.h5ad",
    "Endothelial": ROOT / "healthy_lineages_plotting/Healthy_endothelium_scVI_well_annotated.h5ad",
    "Mural": ROOT / "healthy_lineages_plotting/Healthy_mural_scVI_well_annotated.h5ad",
    "Gland epithelium": ROOT / "healthy_lineages_plotting/Healthy_gland_epithelium_scVI_well_annotated_clean.h5ad",
    "Non-gland epithelium": ROOT / "healthy_lineages_plotting/Healthy_non_gland_epithelium_scVI_well_annotated_clean.h5ad",
    "Pulp mesenchyme": ROOT / "healthy_lineages_plotting/Healthy_pulp_mesenchyme_scVI_well_annotated.h5ad",
    "Neural": ROOT / "healthy_lineages_plotting/Healthy_neural_scVI_well_annotated.h5ad",
    "Muscle": ROOT / "healthy_lineages_plotting/Healthy_muscle_scVI_well_annotated.h5ad",
}

PAGE1_ORDER = [
    ("T / NK / ILC", 2.68),
    ("B / plasma", 2.25),
    ("Myeloid", 2.28),
    ("Endothelial", 1.86),
    ("Mural", 1.43),
]

PAGE2_ORDER = [
    ("Non-gland epithelium", 2.76),
    ("Gland epithelium", 2.34),
    ("Pulp mesenchyme", 1.92),
    ("Neural", 1.72),
    ("Muscle", 1.42),
]

N_MARKERS = {
    "T / NK / ILC": 1,
    "B / plasma": 1,
    "Myeloid": 1,
    "Non-gland epithelium": 1,
    "Endothelial": 2,
    "Gland epithelium": 2,
    "Mural": 3,
    "Pulp mesenchyme": 3,
    "Neural": 3,
    "Muscle": 3,
}

def load_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(RESOURCES / "lineage_annotation_layout_manifest.tsv", sep="\t")
    complexity = pd.read_csv(RESOURCES / "lineage_layout_complexity_summary.tsv", sep="\t")
    cols = ["group", "lineage", "n_celltypes", "n_unique_marker_genes", "n_marker_rows", "top3_table"]
    out = manifest.merge(complexity[cols], on=["group", "lineage"], how="left")
    out = out[(out["group"] == "Healthy") & (out["lineage"] != "Non-pulp mesenchyme")].copy()
    return out

def read_marker_table(path: Path, n_markers: int, present_clusters: set[str], var_names: pd.Index) -> tuple[list[str], list[str]]:
    df = pd.read_csv(path, sep="\t")
    rank_col = "selected_rank" if "selected_rank" in df.columns else "rank"
    df = df[df["cluster"].astype(str).isin(present_clusters)].copy()
    df = df[df["gene"].astype(str).isin(var_names)].copy()
    df = df.sort_values(["cluster", rank_col])
    clusters = []
    genes = []
    for cl, sub in df.groupby("cluster", sort=False):
        clusters.append(str(cl))
        for gene in sub["gene"].astype(str).head(n_markers):
            if gene not in genes:
                genes.append(gene)
    return clusters, genes

def filter_obs(obs: pd.DataFrame, lineage: str, label_col: str = "celltype_level4") -> pd.Series:
    keep = obs[label_col].notna()
    for col in ["Annotated", "celltype_joint", "celltype_state", "celltype_level4", "celltype_level3", "celltype_level2"]:
        if col in obs.columns:
            keep &= ~obs[col].astype("string").str.contains(LOWQ_RE, na=False)
    return keep

def compute_dotplot_matrices(h5ad_path: Path, marker_path: Path, lineage: str, n_markers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = ad.read_h5ad(h5ad_path, backed="r")
    label_col = "celltype_level4"
    obs = a.obs.copy()
    obs[label_col] = obs[label_col].astype(str)
    keep = filter_obs(obs, lineage, label_col)
    obs = obs.loc[keep].copy()
    present_clusters = set(obs[label_col].astype(str))
    clusters, genes = read_marker_table(marker_path, n_markers, present_clusters, a.var_names)
    clusters = [c for c in clusters if c in present_clusters]
    if len(clusters) == 0 or len(genes) == 0:
        if hasattr(a, "file") and a.file is not None:
            a.file.close()
        return pd.DataFrame(), pd.DataFrame()

    row_idx = np.where(keep.to_numpy())[0]
    X = a[row_idx, genes].X
    if sp.issparse(X):
        X_csr = X.tocsr()
    else:
        X_csr = sp.csr_matrix(np.asarray(X))
    if hasattr(a, "file") and a.file is not None:
        a.file.close()

    mean = pd.DataFrame(index=clusters, columns=genes, dtype=float)
    frac = pd.DataFrame(index=clusters, columns=genes, dtype=float)
    labels = obs[label_col].astype(str).to_numpy()
    for cl in clusters:
        idx = np.where(labels == cl)[0]
        if len(idx) == 0:
            mean.loc[cl, :] = 0.0
            frac.loc[cl, :] = 0.0
            continue
        sub = X_csr[idx]
        mean.loc[cl, :] = np.asarray(sub.mean(axis=0)).ravel()
        frac.loc[cl, :] = np.asarray((sub > 0).mean(axis=0)).ravel()

    # Gene-wise scaling for compact color display.
    scaled = mean.copy()
    for g in genes:
        vals = scaled[g].astype(float)
        vmin, vmax = float(vals.min()), float(vals.max())
        scaled[g] = 0 if vmax <= vmin else (vals - vmin) / (vmax - vmin)
    return scaled, frac

def dotplot_path(row: pd.Series) -> Path:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", row["lineage"]).strip("_")
    return DOT_DIR / f"Healthy_{safe}_compact_marker_dotplot.pdf"

def heatmap_path(row: pd.Series) -> Path:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", row["lineage"]).strip("_")
    return HEAT_DIR / f"Healthy_{safe}_compact_marker_heatmap.pdf"

def make_compact_dotplot(row: pd.Series) -> Path:
    out = dotplot_path(row)
    marker_path = ROOT / row["top3_table"]
    h5ad_path = HEALTHY_H5AD[row["lineage"]]
    n_markers = N_MARKERS[row["lineage"]]
    scaled, frac = compute_dotplot_matrices(h5ad_path, marker_path, row["lineage"], n_markers)
    if scaled.empty:
        return out

    n_rows, n_cols = scaled.shape
    fig_w = max(2.6, min(5.8, 0.17 * n_cols + 1.25))
    fig_h = max(1.15, min(3.0, 0.118 * n_rows + 0.65))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="none")
    ax.set_facecolor("none")
    xs, ys = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
    vals = scaled.to_numpy(dtype=float)
    fr = frac.to_numpy(dtype=float)
    sizes = 1.8 + 22.0 * np.sqrt(np.clip(fr, 0, 1))
    ax.scatter(
        xs.ravel(),
        ys.ravel(),
        c=vals.ravel(),
        s=sizes.ravel(),
        cmap="Reds",
        vmin=0,
        vmax=1,
        edgecolors="#4F4F4F",
        linewidths=0.08,
    )
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(scaled.columns, rotation=90, ha="center", va="top", fontsize=5.5)
    ax.set_yticklabels([display_label(x) for x in scaled.index], fontsize=5.5)
    ax.tick_params(axis="both", length=0, pad=1)
    ax.grid(which="major", color="#E8E8E8", linewidth=0.25)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.22, right=0.995, top=0.99, bottom=0.25)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    scaled.to_csv(out.with_suffix(".scaled_mean.tsv"), sep="\t")
    frac.to_csv(out.with_suffix(".fraction.tsv"), sep="\t")
    return out

def make_compact_heatmap(row: pd.Series) -> Path:
    out = heatmap_path(row)
    marker_path = ROOT / row["top3_table"]
    h5ad_path = HEALTHY_H5AD[row["lineage"]]
    n_markers = N_MARKERS[row["lineage"]]
    scaled, frac = compute_dotplot_matrices(h5ad_path, marker_path, row["lineage"], n_markers)
    if scaled.empty:
        return out

    # Compact marker score: high only when the marker is both expressed and
    # relatively high in mean expression.
    score = scaled * np.sqrt(frac.clip(0, 1))
    n_rows, n_cols = score.shape
    fig_w = max(2.65, min(5.8, 0.16 * n_cols + 1.25))
    fig_h = max(1.10, min(2.75, 0.105 * n_rows + 0.58))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="none")
    ax.set_facecolor("none")
    im = ax.imshow(score.to_numpy(dtype=float), aspect="auto", cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(score.columns, rotation=90, ha="center", va="top", fontsize=5.5)
    ax.set_yticklabels([display_label(x) for x in score.index], fontsize=5.5)
    ax.tick_params(axis="both", length=0, pad=1)
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.23, right=0.995, top=0.995, bottom=0.25)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    score.to_csv(out.with_suffix(".marker_score.tsv"), sep="\t")
    return out

def new_page() -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.axis("off")
    return fig, ax

def draw_module(ax, row: pd.Series, y_top: float, h: float, letter: str, marker_pdf: Path) -> None:
    x = 0.20
    w = 7.88
    y = y_top - h
    n_state = int(row["n_celltypes"]) if pd.notna(row["n_celltypes"]) else 0
    ax.text(x, y_top - 0.015, letter, fontsize=7.6, fontweight="bold", ha="left", va="top")
    ax.text(x + 0.20, y_top - 0.015, f"{row['lineage']} ({n_state} states)", fontsize=6.6, fontweight="bold", ha="left", va="top")
    panel_y = y + 0.02
    panel_h = h - 0.22
    ax.plot([x, x + w], [panel_y + panel_h, panel_y + panel_h], color="#D3D3D3", lw=0.35)
    umap_size = min(panel_h - 0.02, 2.28 if h >= 2.5 else 2.02 if h >= 2.0 else 1.68 if h >= 1.5 else 1.35)
    place_image(ax, ROOT / row["umap_pdf"], (x + 0.02, panel_y + (panel_h - umap_size) / 2, umap_size, umap_size), dpi=235)
    dot_x = x + umap_size + 0.18
    place_image(ax, marker_pdf, (dot_x, panel_y + 0.05, w - (dot_x - x) - 0.02, panel_h - 0.08), dpi=245)

def draw_page(pdf: PdfPages, manifest: pd.DataFrame, page_order: list[tuple[str, float]], title: str, marker_paths: dict[str, Path]) -> None:
    fig, ax = new_page()
    ax.text(0.20, 11.60, title, fontsize=7.2, fontweight="bold", ha="left", va="top")
    ax.plot([0.20, 8.08], [11.45, 11.45], color="#D0D0D0", lw=0.35)
    row_by_lineage = {r.lineage: r for r in manifest.itertuples(index=False)}
    y_top = 11.34
    for i, (lineage, h) in enumerate(page_order):
        row = pd.Series(row_by_lineage[lineage]._asdict())
        draw_module(ax, row, y_top, h, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i], marker_paths[lineage])
        y_top -= h + 0.045
    pdf.savefig(fig, dpi=300)
    plt.close(fig)

def main() -> None:
    manifest = load_manifest()
    manifest.to_csv(OUT / "Healthy_2page_dotplot_included_lineages.tsv", sep="\t", index=False)
    dot_paths = {}
    heat_paths = {}
    for _, row in manifest.iterrows():
        dot_paths[row["lineage"]] = make_compact_dotplot(row)
        print(f"dotplot {row['lineage']}: {dot_paths[row['lineage']]}", flush=True)
        heat_paths[row["lineage"]] = make_compact_heatmap(row)
        print(f"heatmap {row['lineage']}: {heat_paths[row['lineage']]}", flush=True)

    out_pdf = OUT / "Healthy_lineage_annotation_2page_A4_portrait_compactDotplot.pdf"
    with PdfPages(out_pdf) as pdf:
        draw_page(pdf, manifest, PAGE1_ORDER, "Healthy lineage annotation compact dotplots, page 1", dot_paths)
        draw_page(pdf, manifest, PAGE2_ORDER, "Healthy lineage annotation compact dotplots, page 2", dot_paths)
    print(out_pdf)

    out_heat_pdf = OUT / "Healthy_lineage_annotation_2page_A4_portrait_compactHeatmap.pdf"
    with PdfPages(out_heat_pdf) as pdf:
        draw_page(pdf, manifest, PAGE1_ORDER, "Healthy lineage annotation compact marker heatmaps, page 1", heat_paths)
        draw_page(pdf, manifest, PAGE2_ORDER, "Healthy lineage annotation compact marker heatmaps, page 2", heat_paths)
    print(out_heat_pdf)

if __name__ == "__main__":
    main()
