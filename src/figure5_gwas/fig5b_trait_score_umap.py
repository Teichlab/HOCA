#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib import patheffects
from scipy.ndimage import gaussian_filter
from sklearn.cluster import DBSCAN

H5AD = Path(f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA.h5ad")
SCORE = Path(
    f"{HOCA_DATA}/scDRS/analyses/dental_periodontal_focus/"
    "healthy_ref/scores/glide_dfss_eur.score.gz"
)
OUT = Path(
    f"{HOCA_DATA}/scDRS/analyses/figure5_gwas_integration/"
    "downstream_gene_analysis/DFSS_locus_eqtl/"
    "figure5_dfss_panels"
)
FIG = OUT / "figures"
TAB = OUT / "tables"

GLAND_C3 = {"Acinar", "Ductal", "Myoepithelial"}

def load_score() -> pd.Series:
    score = pd.read_csv(SCORE, sep="\t")
    if "Unnamed: 0" in score.columns:
        score = score.rename(columns={"Unnamed: 0": "cell_id"})
    if "cell_id" not in score.columns:
        score = score.rename(columns={score.columns[0]: "cell_id"})
    return pd.to_numeric(score.set_index("cell_id")["norm_score"], errors="coerce")

def add_density_contour(ax, xy: np.ndarray, color: str = "#0e6b74") -> tuple[float, float]:
    x = xy[:, 0]
    y = xy[:, 1]
    pad_x = 0.04 * (x.max() - x.min())
    pad_y = 0.04 * (y.max() - y.min())
    x_edges = np.linspace(x.min() - pad_x, x.max() + pad_x, 220)
    y_edges = np.linspace(y.min() - pad_y, y.max() + pad_y, 220)
    hist, x_edges, y_edges = np.histogram2d(x, y, bins=[x_edges, y_edges])
    smooth = gaussian_filter(hist.T, sigma=4.0)
    positive = smooth[smooth > 0]
    if positive.size == 0:
        return float(np.median(x)), float(np.median(y))

    level = max(np.percentile(positive, 1.0), positive.max() * 0.006)
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    ax.contour(
        x_centers,
        y_centers,
        smooth,
        levels=[level],
        colors=["white"],
        linewidths=2.8,
        linestyles="--",
        alpha=0.82,
        zorder=5,
    )
    ax.contour(
        x_centers,
        y_centers,
        smooth,
        levels=[level],
        colors=[color],
        linewidths=1.85,
        linestyles="--",
        alpha=0.98,
        zorder=6,
    )

    max_i = np.unravel_index(np.argmax(smooth), smooth.shape)
    return float(x_centers[max_i[1]]), float(y_centers[max_i[0]])

def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["font.family"] = "DejaVu Sans"

    score = load_score()
    adata = sc.read_h5ad(H5AD, backed="r")
    if "celltype_level3" not in adata.obs.columns:
        raise KeyError("celltype_level3 column not found in healthy reference h5ad")
    obs = adata.obs[["celltype_level3"]].copy()
    h5_order = pd.Index(adata.obs_names)
    umap = np.asarray(adata.obsm["X_umap"])
    adata.file.close()

    matched = score.index.intersection(obs.index)
    obs = obs.loc[matched].copy()
    # Map matched cell IDs to original UMAP rows through the h5ad obs index order.
    row_idx = h5_order.get_indexer(matched)
    vals = score.reindex(matched).to_numpy(dtype=float)
    xy = umap[row_idx, :]

    c3 = obs["celltype_level3"].astype(str)
    gland = c3.isin(GLAND_C3).to_numpy()
    table = pd.DataFrame(
        {
            "cell_id": matched,
            "UMAP1": xy[:, 0],
            "UMAP2": xy[:, 1],
            "celltype_level3": c3.to_numpy(),
            "is_gland_epithelium": gland,
            "caries_scdrs_norm_score": vals,
        }
    )
    table.to_csv(TAB / "Caries_all_cells_umap_gland_epithelium_score_table.tsv.gz", sep="\t", index=False, compression="gzip")

    finite = np.isfinite(vals)
    order = np.argsort(np.nan_to_num(vals, nan=-np.inf))
    vmin = np.nanquantile(vals[finite], 0.20)
    vmax = np.nanquantile(vals[finite], 0.99)
    cmap = "YlOrRd"

    fig, ax = plt.subplots(figsize=(3.4, 3.35), dpi=420)
    sca = ax.scatter(
        xy[order, 0],
        xy[order, 1],
        c=vals[order],
        s=0.22,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        linewidths=0,
        alpha=1.0,
        rasterized=True,
        zorder=2,
    )

    gland_xy = xy[gland]
    cluster_labels = DBSCAN(eps=0.55, min_samples=60).fit_predict(gland_xy)
    valid_clusters = pd.Series(cluster_labels[cluster_labels >= 0]).value_counts()
    if valid_clusters.empty:
        main_gland_xy = gland_xy
    else:
        main_gland_xy = gland_xy[cluster_labels == int(valid_clusters.idxmax())]
    label_x, label_y = add_density_contour(ax, main_gland_xy, color="#0b6f78")
    ax.annotate(
        "Gland epithelium",
        xy=(label_x, label_y),
        xytext=(label_x + 4.1, label_y + 1.0),
        textcoords="data",
        ha="left",
        va="center",
        fontsize=7.2,
        weight="bold",
        color="#0b5e66",
        arrowprops=dict(arrowstyle="-", color="#0b5e66", lw=0.75, shrinkA=1.5, shrinkB=2.0),
        path_effects=[patheffects.withStroke(linewidth=1.9, foreground="white", alpha=0.96)],
        zorder=7,
    )

    ax.set_title("Caries", fontsize=9.8, pad=3)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")

    cb = fig.colorbar(sca, ax=ax, fraction=0.028, pad=0.010, shrink=0.70, aspect=20)
    cb.set_label("Normalized scDRS score", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.5, length=1.2, width=0.35)
    cb.outline.set_linewidth(0.35)

    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    out = FIG / "Caries_all_cells_scDRS_umap_gland_epithelium_contour"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", transparent=True)
    fig.savefig(out.with_suffix(".png"), dpi=420, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(out.with_suffix(".pdf"))

if __name__ == "__main__":
    main()
