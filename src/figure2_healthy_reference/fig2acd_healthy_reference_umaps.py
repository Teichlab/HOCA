#!/usr/bin/env python
"""Fig. 2a, 2c and 2d: the healthy reference UMAP.

All three panels colour the same embedding -- by cell type (a), by how locally
enriched each tissue is (c), and by tissue of origin (d).
"""

import os
from pathlib import Path
import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize

HOCA_DATA = os.environ.get("HOCA_DATA", "data")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"
H5AD_PATH = Path(f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA.h5ad")
OUTDIR = Path(f"{HOCA_DATA}/Fig2/Fig2_plots/figures")
OUT_PREFIX = OUTDIR / "Fig2_healthy_celltype_level3_int_umap"
LEVEL3_COL = "celltype_level3"
LEVEL3_INT_COL = "celltype_level3_int"
UMAP_KEY = "X_umap"
POINT_SIZE = 1
CELLTYPE_LEVEL3_COLORS = {
    "Muscle": "#8c564b",
    "Neural": "#5e4a8a",
    "Schwann": "#b9a6cf",
    "Arterial endo": "#7f1d1d",
    "Venous endo": "#a33a3a",
    "Lymphatic endo": "#c75d5d",
    "Capillary endo": "#de8a8a",
    "Pericyte": "#525252",
    "VSMC": "#bdbdbd",
    "Ductal": "#1b7837",
    "Acinar": "#2f8f46",
    "Myoepithelial": "#4f9f5a",
    "Basal epi": "#79b96f",
    "Specialized epi": "#a0c96d",
    "Suprabasal epi": "#c5d982",
    "Junctional epi": "#e1e6a3",
    "Pulp stroma": "#7f7a34",
    "Stromal fib": "#c7bf63",
    "Macrophage": "#9c5a1a",
    "DC": "#c2742d",
    "Monocyte": "#dc944c",
    "Mast": "#e8b27a",
    "Granulocyte": "#f0cda5",
    "CD4 T": "#084081",
    "CD8 T": "#0868ac",
    "Follicular T": "#2b8cbe",
    "Innate-like T": "#74a9cf",
    "Treg": "#d0d1e6",
    "NK/ILC": "#c77dbb",
    "Memory B": "#1b6f73",
    "Naive B": "#4fa7aa",
    "GC B": "#9bd2d0",
    "Plasma": "#c7a6cf",
}
def _level3_int_label(celltype, index_map):
    return f"{index_map[celltype]:02d}_{celltype}"
def _format_umap_axis(ax, umap):
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="box")

    xmin, xmax = float(np.nanmin(umap[:, 0])), float(np.nanmax(umap[:, 0]))
    ymin, ymax = float(np.nanmin(umap[:, 1])), float(np.nanmax(umap[:, 1]))
    xmid, ymid = (xmin + xmax) / 2, (ymin + ymax) / 2
    span = max(xmax - xmin, ymax - ymin)
    pad = span * 0.025
    half = span / 2 + pad
    ax.set_xlim(xmid - half, xmid + half)
    ax.set_ylim(ymid - half, ymid + half)
def _plot_points(ax, umap, values, color_map):
    colors = [color_map[value] for value in values]
    ax.scatter(
        umap[:, 0],
        umap[:, 1],
        s=POINT_SIZE,
        c=colors,
        alpha=0.82,
        linewidths=0,
        rasterized=True,
    )
def _add_onplot_labels(ax, umap, values, ordered_labels):
    for label in ordered_labels:
        mask = values == label
        if not np.any(mask):
            continue
        coords = umap[mask]
        x, y = np.nanmedian(coords[:, 0]), np.nanmedian(coords[:, 1])
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=5,
            color="#111111",
            zorder=5,
            clip_on=True,
        )
def _add_bottom_legend(ax, ordered_labels, color_map):
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=4.2,
            markerfacecolor=color_map[label],
            markeredgecolor="none",
            label=label,
        )
        for label in ordered_labels
    ]
    return ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.018),
        ncol=4,
        frameon=False,
        fontsize=5,
        title=LEVEL3_INT_COL,
        title_fontsize=5,
        handletextpad=0.28,
        columnspacing=0.65,
        labelspacing=0.32,
        borderaxespad=0.0,
    )
def panel_a():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(H5AD_PATH, backed="r")
    try:
        if LEVEL3_COL not in adata.obs:
            raise ValueError(f"Missing obs column: {LEVEL3_COL}")
        if UMAP_KEY not in adata.obsm:
            raise ValueError(f"Missing obsm key: {UMAP_KEY}")

        # Cells with no Level 3 annotation have no cell type to colour, so they are not plotted.
        # The kept and dropped counts are printed below.
        level3 = adata.obs[LEVEL3_COL].astype("string")
        keep = level3.notna()
        n_cells_object = int(keep.size)
        n_cells_unannotated = int((~keep).sum())
        level3 = level3.loc[keep].astype(str)
        umap = np.asarray(adata.obsm[UMAP_KEY])[keep.to_numpy(), :]
    finally:
        adata.file.close()

    dictionary_order = list(CELLTYPE_LEVEL3_COLORS.keys())
    present = set(level3.unique())
    ordered_celltypes = [x for x in dictionary_order if x in present]
    extra_celltypes = sorted(present.difference(dictionary_order))
    if extra_celltypes:
        raise ValueError("Missing Level 3 colors for: " + ", ".join(extra_celltypes))

    index_map = {celltype: i + 1 for i, celltype in enumerate(dictionary_order)}
    label_map = {celltype: _level3_int_label(celltype, index_map) for celltype in ordered_celltypes}
    ordered_labels = [label_map[x] for x in ordered_celltypes]
    color_map = {label_map[x]: CELLTYPE_LEVEL3_COLORS[x] for x in ordered_celltypes}
    values = level3.map(label_map).astype(str).to_numpy()

    # UMAP with cell type labels drawn on the plot.
    fig1, ax1 = plt.subplots(figsize=(4.8, 4.8))
    ax1.set_facecolor("white")
    _plot_points(ax1, umap, values, color_map)
    _add_onplot_labels(ax1, umap, values, ordered_labels)
    _format_umap_axis(ax1, umap)
    fig1.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    pdf1 = OUT_PREFIX.with_name(OUT_PREFIX.name + "_onplot_labels.pdf")
    fig1.savefig(pdf1, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # UMAP with cell type legend.
    fig2, ax2 = plt.subplots(figsize=(4.8, 4.8))
    ax2.set_facecolor("white")
    _plot_points(ax2, umap, values, color_map)
    _format_umap_axis(ax2, umap)
    _add_bottom_legend(ax2, ordered_labels, color_map)
    fig2.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.31)
    pdf2 = OUT_PREFIX.with_name(OUT_PREFIX.name + "_bottom_legend.pdf")
    png2 = OUT_PREFIX.with_name(OUT_PREFIX.name + "_bottom_legend.png")
    fig2.savefig(pdf2, dpi=300, bbox_inches="tight")
    fig2.savefig(png2, dpi=260, bbox_inches="tight")
    plt.close(fig2)

    obs_table = pd.DataFrame({LEVEL3_COL: level3.to_numpy(), LEVEL3_INT_COL: values})
    counts = obs_table[LEVEL3_INT_COL].value_counts().reindex(ordered_labels, fill_value=0)
    counts.to_csv(OUT_PREFIX.with_name(OUT_PREFIX.name + "_counts.tsv"), sep="	", header=["n_cells"])
    pd.DataFrame(
        [
            {
                "order": index_map[celltype],
                LEVEL3_COL: celltype,
                LEVEL3_INT_COL: label_map[celltype],
                "color": CELLTYPE_LEVEL3_COLORS[celltype],
                "n_cells": int(counts.loc[label_map[celltype]]),
            }
            for celltype in ordered_celltypes
        ]
    ).to_csv(OUT_PREFIX.with_name(OUT_PREFIX.name + "_level3_int_color_map.tsv"), sep="	", index=False)

    print(f"wrote {pdf1}")
    print(f"wrote {pdf2}")
    print(f"wrote {png2}")
    print(f"n cells in object: {n_cells_object}")
    print(f"n cells without {LEVEL3_COL} annotation (excluded): {n_cells_unannotated}")
    print(f"n cells plotted: {len(values)}")
    print(f"n celltype_level3 categories: {len(ordered_labels)}")

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"
SCORE_PATH = Path(
    f"{HOCA_DATA}/h5ad/healthy_subset/figures/"
    "healthy_ref_local_metadata_association_tissue_study_adjusted_scores.tsv.gz"
)
OUTDIR_C = Path(f"{HOCA_DATA}/h5ad/healthy_subset/figures")
OUT_PREFIX_C = OUTDIR_C / "healthy_ref_tissue_association_umap"
TISSUE_COL = "tissue"
SCORE_COL = "local_tissue_jsd_norm"
def panel_c():
    OUTDIR_C.mkdir(parents=True, exist_ok=True)

    scores = pd.read_csv(SCORE_PATH, sep="\t", usecols=["obs_name", SCORE_COL])
    scores = scores.set_index("obs_name")

    adata = ad.read_h5ad(H5AD_PATH, backed="r")
    try:
        if TISSUE_COL not in adata.obs:
            raise ValueError(f"Missing obs column: {TISSUE_COL}")
        if UMAP_KEY not in adata.obsm:
            raise ValueError(f"Missing obsm key: {UMAP_KEY}")

        obs_names = pd.Index(adata.obs_names.astype(str))
        score_aligned = scores.reindex(obs_names)[SCORE_COL]
        keep = score_aligned.notna().to_numpy()
        umap = np.asarray(adata.obsm[UMAP_KEY])[keep, :]
        score = score_aligned.loc[keep].to_numpy(dtype=float)

        # Unscored cells should only be the excluded tissue plus cells with no tissue
        # label; anything else means the score table and the h5ad are out of sync.
        tissue_all = adata.obs[TISSUE_COL].astype("string")
        dropped_tissue = tissue_all.iloc[np.where(~keep)[0]]
        dropped_counts = dropped_tissue.value_counts(dropna=False)
        unexpected = [
            str(t)
            for t in dropped_counts.index
            if not pd.isna(t)
        ]
        if unexpected:
            raise ValueError(
                "Cells lack a tissue association score for reasons other than "
                f"missing tissue: {sorted(unexpected)}"
            )
    finally:
        adata.file.close()

    n_cells_total = int(len(obs_names))
    n_cells_dropped = int((~keep).sum())
    dropped_breakdown = "; ".join(
        f"{'unannotated tissue' if pd.isna(t) else t}={int(n)}"
        for t, n in dropped_counts.items()
    )

    cmap = LinearSegmentedColormap.from_list(
        "tissue_association_publication",
        ["#F3F3F3", "#E9EEF1", "#F7D88B", "#F08A4B", "#B2182B"],
    )
    vmax = np.nanpercentile(score, 99.5)
    vmin = np.nanpercentile(score, 1.0)
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)

    rng = np.random.default_rng(29)
    order = rng.permutation(len(score))

    fig, ax = plt.subplots(figsize=(13.6, 13.2))
    ax.scatter(
        umap[order, 0],
        umap[order, 1],
        s=1.9,
        c=score[order],
        cmap=cmap,
        norm=norm,
        alpha=0.92,
        linewidths=0,
        rasterized=True,
    )

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")

    cax = fig.add_axes([0.24, 0.065, 0.52, 0.018])
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(
        "Local tissue association score",
        fontsize=13.5,
        labelpad=7,
    )
    cbar.ax.tick_params(labelsize=11, length=3, pad=2)
    cbar.outline.set_linewidth(0.8)

    fig.text(
        0.24,
        0.036,
        "Low",
        ha="left",
        va="center",
        fontsize=11.5,
        color="#555555",
    )
    fig.text(
        0.76,
        0.036,
        "High",
        ha="right",
        va="center",
        fontsize=11.5,
        color="#555555",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.12)
    fig.savefig(OUT_PREFIX_C.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PREFIX_C.with_suffix(".png"), dpi=260, bbox_inches="tight")
    plt.close(fig)

    manifest = pd.DataFrame(
        [
            {
                "score_column": SCORE_COL,
                "score_definition": (
                    "per-cell Jensen-Shannon divergence between the tissue composition of the "
                    "weighted kNN neighbourhood and the global tissue composition, normalised by log(2)"
                ),
                "score_source": str(SCORE_PATH),
                "colormap": "#F3F3F3 -> #E9EEF1 -> #F7D88B -> #F08A4B -> #B2182B",
                "vmin": float(vmin),
                "vmax": float(vmax),
                "vmin_definition": "1st percentile of plotted score (display clipping only)",
                "vmax_definition": "99.5th percentile of plotted score (display clipping only)",
                "n_cells_in_h5ad": n_cells_total,
                "n_cells_plotted": int(len(score)),
                "n_cells_dropped": n_cells_dropped,
                "dropped_cells_by_tissue": dropped_breakdown,
            }
        ]
    )
    manifest.to_csv(OUT_PREFIX_C.with_name(OUT_PREFIX_C.name + "_manifest.tsv"), sep="\t", index=False)

    print(f"wrote {OUT_PREFIX_C.with_suffix('.pdf')}")
    print(f"wrote {OUT_PREFIX_C.with_suffix('.png')}")
    print(f"n_cells_plotted: {len(score)}")
    print(f"n_cells_dropped (no score): {n_cells_dropped} [{dropped_breakdown}]")
    print(f"vmin/vmax: {vmin:.4f}/{vmax:.4f}")

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"
OUTDIR_D = Path(f"{HOCA_DATA}/h5ad/healthy_subset/figures")
OUT_PREFIX_D = OUTDIR_D / "healthy_ref_tissue_umap_bottom_legend"
TISSUE_LABEL_MAP = {
    "Labial Minor Salivary Gland": "Labial minor SG",
    "Lingual Minor Salivary Gland": "Lingual minor SG",
    "Submandibular Gland": "Submandibular",
    "Gingival Mucosa": "Gingival mucosa",
    "Buccal Mucosa": "Buccal mucosa",
    "Labial Mucosa": "Labial mucosa",
}
TISSUE_COLORS = {
    "Tonsil": "#6A3D9A",
    "Buccal Mucosa": "#1F78B4",
    "Dental Pulp": "#33A02C",
    "Gingival Mucosa": "#E31A1C",
    "Parotid Gland": "#FF7F00",
    "Labial Minor Salivary Gland": "#17BECF",
    "Tongue": "#E377C2",
    "Oropharynx": "#8C6BB1",
    "Submandibular Gland": "#B15928",
    "Papillae": "#A6CEE3",
    "Apical Papilla": "#B2DF8A",
    "Lingual Minor Salivary Gland": "#1B9E77",
    "Hard Palate": "#FB9A99",
    "Hypopharynx": "#66A61E",
    "Dental Follicle": "#7570B3",
    "Periodontium": "#D95F02",
    "Labial Mucosa": "#A6761D",
    "Soft Palate": "#666666",
    "Oral Cavity": "#AAAAAA",
}
def panel_d():
    OUTDIR_D.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(H5AD_PATH, backed="r")
    try:
        if TISSUE_COL not in adata.obs:
            raise ValueError(f"Missing obs column: {TISSUE_COL}")
        if UMAP_KEY not in adata.obsm:
            raise ValueError(f"Missing obsm key: {UMAP_KEY}")

        tissue = adata.obs[TISSUE_COL].astype("string")
        n_cells_total = int(tissue.size)
        n_missing_tissue = int(tissue.isna().sum())
        keep = tissue.notna()
        tissue = tissue.loc[keep].astype(str)
        umap = np.asarray(adata.obsm[UMAP_KEY])[keep.to_numpy(), :]
    finally:
        adata.file.close()

    counts = tissue.value_counts()
    # Abundant tissues are drawn first and rare ones last, so a rare tissue is not hidden
    # under a more abundant one.
    categories = counts.index.tolist()
    missing_colors = [cat for cat in categories if cat not in TISSUE_COLORS]
    if missing_colors:
        raise ValueError("Missing tissue colors for: " + ", ".join(missing_colors))

    # Fixed-seed shuffle of point order within each tissue's scatter.
    POINT_ORDER_SEED = 11
    rng = np.random.default_rng(POINT_ORDER_SEED)
    order = rng.permutation(len(tissue))
    tissue_values = tissue.to_numpy()[order]
    umap_plot = umap[order]

    fig, ax = plt.subplots(figsize=(15.2, 15.2))
    ax.set_facecolor("white")

    for cat in categories:
        mask = tissue_values == cat
        ax.scatter(
            umap_plot[mask, 0],
            umap_plot[mask, 1],
            s=1.15,
            c=TISSUE_COLORS[cat],
            label=TISSUE_LABEL_MAP.get(cat, cat),
            alpha=0.82,
            linewidths=0,
            rasterized=True,
        )

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=9.8,
            markerfacecolor=TISSUE_COLORS[cat],
            markeredgecolor="white",
            markeredgewidth=1.0,
            label=TISSUE_LABEL_MAP.get(cat, cat),
        )
        for cat in categories
    ]
    leg = ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.018),
        ncol=5,
        frameon=False,
        fontsize=15.0,
        title="Tissue",
        title_fontsize=18.0,
        handletextpad=0.38,
        columnspacing=1.05,
        labelspacing=0.58,
        borderaxespad=0.0,
    )
    leg.get_title().set_fontweight("semibold")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.145)

    fig.savefig(OUT_PREFIX_D.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PREFIX_D.with_suffix(".png"), dpi=260, bbox_inches="tight")
    plt.close(fig)

    counts.to_csv(OUT_PREFIX_D.with_name(OUT_PREFIX_D.name + "_counts.tsv"), sep="\t", header=["n_cells"])

    manifest = pd.DataFrame(
        [
            {
                "h5ad": str(H5AD_PATH),
                "tissue_column": TISSUE_COL,
                "embedding_key": UMAP_KEY,
                "n_cells_total": n_cells_total,
                "n_cells_missing_tissue": n_missing_tissue,
                "n_cells_plotted": int(len(tissue)),
                "n_tissues_plotted": int(len(categories)),
                "draw_order": "tissues drawn in descending cell count; cells shuffled within the panel",
                "point_order_seed": int(POINT_ORDER_SEED),
            }
        ]
    )
    manifest.to_csv(OUT_PREFIX_D.with_name(OUT_PREFIX_D.name + "_manifest.tsv"), sep="\t", index=False)

    print(f"wrote {OUT_PREFIX_D.with_suffix('.pdf')}")
    print(f"wrote {OUT_PREFIX_D.with_suffix('.png')}")
    print(f"n cells total: {n_cells_total}")
    print(f"n cells dropped (missing tissue): {n_missing_tissue}")
    print(f"n cells plotted: {len(tissue)}")
    print(f"n tissues: {len(categories)}")

if __name__ == "__main__":
    panel_a()
    panel_c()
    panel_d()
