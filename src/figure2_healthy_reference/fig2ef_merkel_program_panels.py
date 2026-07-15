#!/usr/bin/env python3

"""Merkel cNMF program panels.

Panel e: usage of the Merkel-specific program across epithelial cell types.
Panel f: all detected genes ranked by their cNMF gene-spectra score in that
program, scored from the raw refit usages.

Both read the refit usages and the program QC table written by
compute/refit_cnmf_program_usage.py.
"""

from __future__ import annotations
import os
import json
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.cm import ScalarMappable
import anndata as ad
import matplotlib.patheffects as path_effects
import scipy.sparse as sp
from matplotlib.ticker import FuncFormatter


HOCA_DATA = os.environ.get("HOCA_DATA", "data")
matplotlib.use("Agg")
ROOT = Path(f"{HOCA_DATA}")
OUTDIR = ROOT / "merkel_all_gene_ranked_factor"
FIGDIR = OUTDIR / "figures"
TABLEDIR = OUTDIR / "results"
REPORTDIR = OUTDIR / "reports"
USAGE = TABLEDIR / "refit_usages/K12_refit_usage_fraction.tsv.gz"
META = OUTDIR / "inputs/clean_epi_balanced_metadata.csv.gz"
SUMMARY = TABLEDIR / "K12_refit_usage_summary_by_celltype.tsv"
PROGRAM = "K12_P11"
K = 12
FIGSIZE = (4.0, 5.0)
ACCENT = "#6F607D"
OTHER_VIOLIN = "#E1DFE8"
OTHER_EDGE = "#9A93A8"
GRID = "#E9E6EF"
CELLTYPE_ORDER = [
    "Merkel cell",
    "CCL20+ epi",
    "Ciliated cell",
    "Homeostatic basal cell",
    "KRT23+ Basal cell",
    "LGR4+ Basal cell",
    "CCL2+ basal cell",
    "MHCII+ basal cell",
    "KRT14+ basal junctional epithelium",
    "KRT14+ Parabasal cell",
    "KRT13+ Squamous cell",
    "KRT36+ Squamous cell",
    "TJP1+ Suprabasal cell",
    "IVL+ suprabasal cell",
    "SPRR+ Stratified squamous junctional epithelium",
    "KRT78+ Keratinized cell",
    "Cycling basal cell",
    "KRT14+ Cycling squamous cell",
]
SHORT_LABELS = {
    "Merkel cell": "Merkel",
    "CCL20+ epi": "CCL20+ epi",
    "Ciliated cell": "Ciliated",
    "Homeostatic basal cell": "Homeostatic basal",
    "KRT23+ Basal cell": "KRT23+ basal",
    "LGR4+ Basal cell": "LGR4+ basal",
    "CCL2+ basal cell": "CCL2+ basal",
    "MHCII+ basal cell": "MHCII+ basal",
    "KRT14+ basal junctional epithelium": "KRT14+ junctional",
    "KRT14+ Parabasal cell": "KRT14+ parabasal",
    "KRT13+ Squamous cell": "KRT13+ squamous",
    "KRT36+ Squamous cell": "KRT36+ squamous",
    "TJP1+ Suprabasal cell": "TJP1+ suprabasal",
    "IVL+ suprabasal cell": "IVL+ suprabasal",
    "SPRR+ Stratified squamous junctional epithelium": "SPRR+ junctional",
    "KRT78+ Keratinized cell": "KRT78+ keratinized",
    "Cycling basal cell": "Cycling basal",
    "KRT14+ Cycling squamous cell": "KRT14+ cycling",
}
def setup_style() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.7,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
        }
    )
def usage_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "usage_desaturated_lavender",
        [
            (0.00, "#FBFBFC"),
            (0.24, "#EEF2F4"),
            (0.50, "#D8DCE6"),
            (0.74, "#A9A0B8"),
            (1.00, "#6F607D"),
        ],
    )
def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    usage = pd.read_csv(USAGE, sep="\t", index_col=0)
    meta = pd.read_csv(META, index_col=0)
    common = meta.index.intersection(usage.index)
    usage = usage.loc[common].copy()
    meta = meta.loc[common].copy()
    meta["display_celltype"] = meta["celltype_state"].astype(str)
    summary = pd.read_csv(SUMMARY, sep="\t")
    return usage, meta, summary
def ordered_celltypes(meta: pd.DataFrame) -> list[str]:
    present = set(meta["display_celltype"].astype(str))
    ordered = [x for x in CELLTYPE_ORDER if x in present]
    extra = sorted(present - set(ordered))
    return ordered + extra
def plot_heatmap(summary: pd.DataFrame, celltypes: list[str]) -> None:
    programs = [f"K{K}_P{i:02d}" for i in range(1, K + 1)]
    mat = (
        summary.pivot(index="celltype", columns="program", values="mean_usage_fraction")
        .reindex(index=celltypes, columns=programs)
        .fillna(0.0)
    )
    mat.to_csv(TABLEDIR / "Merkel_K12_usage_fraction_heatmap_matrix_by_celltype.tsv", sep="\t")

    fig, ax = plt.subplots(figsize=FIGSIZE)
    vmax = 0.65
    norm = PowerNorm(gamma=1.55, vmin=0.0, vmax=vmax)
    cmap = usage_cmap()
    ax.imshow(mat.to_numpy(), aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)

    ax.set_xticks(np.arange(len(programs)))
    ax.set_xticklabels([p.replace(f"K{K}_", "") for p in programs], rotation=90)
    ax.set_yticks(np.arange(len(celltypes)))
    ax.set_yticklabels([SHORT_LABELS.get(x, x) for x in celltypes])

    for label in ax.get_yticklabels():
        if label.get_text() == "Merkel":
            label.set_color(ACCENT)
            label.set_fontweight("bold")
    for label, program in zip(ax.get_xticklabels(), programs):
        if program == PROGRAM:
            label.set_color(ACCENT)
            label.set_fontweight("bold")

    ax.set_xlabel("cNMF program")
    ax.set_ylabel("Cell type")
    ax.set_title(f"Epithelial cNMF program usage (K{K})", pad=5)
    ax.tick_params(length=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.set_xticks(np.arange(-0.5, len(programs), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(celltypes), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)

    cax = fig.add_axes([0.88, 0.24, 0.025, 0.45])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.outline.set_linewidth(0.45)
    cb.ax.tick_params(labelsize=5.7, width=0.45, length=2)
    cb.set_label("Mean usage", fontsize=6.1, labelpad=3)

    fig.subplots_adjust(left=0.36, right=0.84, bottom=0.18, top=0.90)
    for ext in ["pdf", "png"]:
        fig.savefig(FIGDIR / f"Merkel_K12_usage_fraction_heatmap.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
def plot_violin(usage: pd.DataFrame, meta: pd.DataFrame, celltypes: list[str]) -> None:
    vals = []
    counts = []
    for celltype in celltypes:
        v = usage.loc[meta["display_celltype"].eq(celltype), PROGRAM].to_numpy(dtype=float)
        vals.append(v)
        counts.append(v.size)

    violin_table = pd.DataFrame(
        {
            "celltype": celltypes,
            "n_cells": counts,
            "mean_usage_fraction": [float(np.mean(v)) if len(v) else np.nan for v in vals],
            "median_usage_fraction": [float(np.median(v)) if len(v) else np.nan for v in vals],
        }
    )
    violin_table.to_csv(TABLEDIR / "Merkel_K12_P11_usage_violin_summary_by_celltype.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    positions = np.arange(len(celltypes))
    parts = ax.violinplot(vals, positions=positions, vert=False, widths=0.78, showmeans=False, showmedians=False, showextrema=False)
    for body, celltype in zip(parts["bodies"], celltypes):
        body.set_facecolor(ACCENT if celltype == "Merkel cell" else OTHER_VIOLIN)
        body.set_edgecolor(ACCENT if celltype == "Merkel cell" else OTHER_EDGE)
        body.set_linewidth(0.65 if celltype == "Merkel cell" else 0.45)
        body.set_alpha(0.96 if celltype == "Merkel cell" else 0.72)

    for y, v, celltype in zip(positions, vals, celltypes):
        if len(v) == 0:
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        color = ACCENT if celltype == "Merkel cell" else "#6F6A65"
        ax.plot([q1, q3], [y, y], color=color, lw=0.85, solid_capstyle="round", zorder=4)
        ax.plot([med, med], [y - 0.22, y + 0.22], color=color, lw=0.9, zorder=4)

    ax.set_yticks(positions)
    ax.set_yticklabels([SHORT_LABELS.get(x, x) for x in celltypes])
    ax.invert_yaxis()
    for label in ax.get_yticklabels():
        if label.get_text() == "Merkel":
            label.set_color(ACCENT)
            label.set_fontweight("bold")

    ax.set_xlabel("cNMF usage")
    ax.set_ylabel("Cell type")
    ax.set_title("Merkel program usage (K12_P11)", pad=5)
    ax.set_xlim(-0.015, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.grid(True, color=GRID, linewidth=0.45)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.subplots_adjust(left=0.36, right=0.96, bottom=0.15, top=0.90)
    for ext in ["pdf", "png"]:
        fig.savefig(FIGDIR / f"Merkel_K12_P11_usage_violin_horizontal.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
def plot_combined_heatmap_violin(summary: pd.DataFrame, usage: pd.DataFrame, meta: pd.DataFrame, celltypes: list[str]) -> None:
    programs = [f"K{K}_P{i:02d}" for i in range(1, K + 1)]
    mat = (
        summary.pivot(index="program", columns="celltype", values="mean_usage_fraction")
        .reindex(index=programs, columns=celltypes)
        .fillna(0.0)
    )
    mat.to_csv(TABLEDIR / "Merkel_K12_program_by_celltype_usage_heatmap_matrix.tsv", sep="\t")

    vals = [usage.loc[meta["display_celltype"].eq(celltype), PROGRAM].to_numpy(dtype=float) for celltype in celltypes]
    positions = np.arange(len(celltypes))

    fig = plt.figure(figsize=(5.0, 6.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.15, 1.25], hspace=0.07)
    ax_h = fig.add_subplot(gs[0, 0])
    ax_v = fig.add_subplot(gs[1, 0], sharex=ax_h)

    cmap = usage_cmap()
    norm = PowerNorm(gamma=1.55, vmin=0.0, vmax=0.65)
    ax_h.imshow(mat.to_numpy(), aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)

    ax_h.set_yticks(np.arange(len(programs)))
    ax_h.set_yticklabels([p.replace(f"K{K}_", "") for p in programs])
    for label, program in zip(ax_h.get_yticklabels(), programs):
        if program == PROGRAM:
            label.set_color(ACCENT)
            label.set_fontweight("bold")
    ax_h.set_ylabel("cNMF program")
    ax_h.set_title(f"Epithelial cNMF program usage (K{K})", pad=4)
    ax_h.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_h.tick_params(axis="y", length=0)
    ax_h.set_xticks(np.arange(len(celltypes)))
    ax_h.set_xticks(np.arange(-0.5, len(celltypes), 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, len(programs), 1), minor=True)
    ax_h.grid(which="minor", color="white", linestyle="-", linewidth=0.35)
    ax_h.tick_params(which="minor", bottom=False, left=False)
    for spine in ["top", "right"]:
        ax_h.spines[spine].set_visible(False)

    cax = fig.add_axes([0.895, 0.55, 0.022, 0.23])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.outline.set_linewidth(0.45)
    cb.ax.tick_params(labelsize=5.7, width=0.45, length=2)
    cb.set_label("Mean usage", fontsize=6.1, labelpad=3)

    parts = ax_v.violinplot(vals, positions=positions, vert=True, widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for body, celltype in zip(parts["bodies"], celltypes):
        body.set_facecolor(ACCENT if celltype == "Merkel cell" else OTHER_VIOLIN)
        body.set_edgecolor(ACCENT if celltype == "Merkel cell" else OTHER_EDGE)
        body.set_linewidth(0.65 if celltype == "Merkel cell" else 0.45)
        body.set_alpha(0.96 if celltype == "Merkel cell" else 0.72)

    for x, v, celltype in zip(positions, vals, celltypes):
        if len(v) == 0:
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        color = ACCENT if celltype == "Merkel cell" else "#6F6A65"
        ax_v.plot([x, x], [q1, q3], color=color, lw=0.85, solid_capstyle="round", zorder=4)
        ax_v.plot([x - 0.19, x + 0.19], [med, med], color=color, lw=0.9, zorder=4)

    ax_v.set_xticks(positions)
    ax_v.set_xticklabels([SHORT_LABELS.get(x, x) for x in celltypes], rotation=45, ha="right", rotation_mode="anchor")
    for label in ax_v.get_xticklabels():
        if label.get_text() == "Merkel":
            label.set_color(ACCENT)
            label.set_fontweight("bold")
    ax_v.set_ylabel("cNMF usage")
    ax_v.set_xlabel("Cell type")
    ax_v.set_ylim(-0.025, 1.02)
    ax_v.set_yticks([0, 0.5, 1.0])
    ax_v.yaxis.grid(True, color=GRID, linewidth=0.45)
    ax_v.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax_v.spines[spine].set_visible(False)

    fig.subplots_adjust(left=0.14, right=0.88, bottom=0.35, top=0.91)
    for ext in ["pdf", "png"]:
        fig.savefig(
            FIGDIR / f"Merkel_K12_program_heatmap_P11_violin_combined.{ext}",
            dpi=300 if ext == "png" else None,
        )
    plt.close(fig)
def panel_e() -> None:
    setup_style()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    TABLEDIR.mkdir(parents=True, exist_ok=True)
    REPORTDIR.mkdir(parents=True, exist_ok=True)
    usage, meta, summary = load_inputs()
    celltypes = ordered_celltypes(meta)
    plot_heatmap(summary, celltypes)
    plot_violin(usage, meta, celltypes)
    plot_combined_heatmap_violin(summary, usage, meta, celltypes)

    manifest = {
        "purpose": "cNMF usage heatmap and selected-program usage violin for Merkel K12_P11.",
        "usage_matrix": str(USAGE),
        "metadata": str(META),
        "selected_program": PROGRAM,
        "celltype_column": "celltype_state",
        "heatmap_values": "Mean refit cNMF usage fraction by cell type.",
        "violin_values": "Per-cell refit cNMF usage fraction.",
        "outputs": {
            "heatmap_pdf": str(FIGDIR / "Merkel_K12_usage_fraction_heatmap.pdf"),
            "heatmap_png": str(FIGDIR / "Merkel_K12_usage_fraction_heatmap.png"),
            "violin_pdf": str(FIGDIR / "Merkel_K12_P11_usage_violin_horizontal.pdf"),
            "violin_png": str(FIGDIR / "Merkel_K12_P11_usage_violin_horizontal.png"),
            "combined_pdf": str(FIGDIR / "Merkel_K12_program_heatmap_P11_violin_combined.pdf"),
            "combined_png": str(FIGDIR / "Merkel_K12_program_heatmap_P11_violin_combined.png"),
        },
    }
    (REPORTDIR / "Merkel_usage_heatmap_violin_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[done]")
    for path in manifest["outputs"].values():
        print(path)

INPUT_H5AD = ROOT / "h5ad/healthy_subset/Healthy_non_gland_epithelium_well_annotated_clean.h5ad"
CHUNK_SIZE = 500
RIDGE = 1e-6
SCORE_NAME = "target_gene_spectra_score"
OUT_STEM = "Merkel_specific_all_detected_refit_ranked_factor_05k_raw_usage"
TABLE_STEM = "Merkel_specific_all_detected_refit_ranked_spectrum_05k_raw_usage"
HIGHLIGHT_COLOR = "#6F607D"
N_LABEL_GENES = 8
PLOT_LABEL_GENES = [
    "KRT20",
    "CHGA",
    "SCG3",
    "PCSK2",
    "PCSK1N",
    "SNAP25",
    "ISL1",
    "SCGN",
    "DACH1",
    "DACH2",
    "SYN2",
    "NPY",
]
def comma_tick(x: float, _pos: int) -> str:
    return f"{int(x):,}"
def top_left_label_y_positions(labels: pd.DataFrame, ranked: pd.DataFrame) -> np.ndarray:
    score_col = SCORE_NAME
    top = float(ranked[score_col].max())
    low = float(ranked[score_col].min())
    y_range = top - low
    if labels.shape[0] <= 1:
        return labels[score_col].to_numpy(dtype=float)
    y_start = top + 0.050 * y_range
    gap = 0.066 * y_range
    return y_start - np.arange(labels.shape[0], dtype=float) * gap
def get_counts_chunk(adata: ad.AnnData, obs_pos: np.ndarray, start: int, stop: int) -> sp.csr_matrix:
    x = adata.layers["counts"][obs_pos, start:stop] if "counts" in adata.layers else adata.X[obs_pos, start:stop]
    if not sp.issparse(x):
        x = sp.csr_matrix(x)
    return x.tocsr()
def compute_scores_with_raw_usage(raw_usage: pd.DataFrame, selected_program: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(META, index_col=0)
    common_cells = meta.index.intersection(raw_usage.index)
    usage = raw_usage.loc[common_cells].copy()
    u = usage.to_numpy(dtype=np.float64)
    program_cols = list(usage.columns)
    target_idx = program_cols.index(selected_program)

    xtx = u.T @ u
    xtx.flat[:: xtx.shape[0] + 1] += RIDGE
    u_sum = u.sum(axis=0).astype(np.float64)[:, None]

    adata = ad.read_h5ad(INPUT_H5AD, backed="r")
    obs_pos = adata.obs_names.get_indexer(common_cells)
    if np.any(obs_pos < 0):
        missing = common_cells[obs_pos < 0]
        raise ValueError(f"Missing selected cells in input h5ad, e.g. {list(missing[:5])}")

    totals = pd.to_numeric(adata.obs.loc[common_cells, "total_counts"], errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(totals)) or np.any(totals <= 0):
        totals = np.asarray(adata.layers["counts"][obs_pos, :].sum(axis=1)).ravel()
    scale = 10000.0 / np.clip(totals, 1.0, None)
    genes = pd.Index(adata.var_names.astype(str))

    rows = []
    all_score_parts = []
    for start in range(0, len(genes), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(genes))
        chunk_genes = genes[start:stop]
        counts = get_counts_chunk(adata, obs_pos, start, stop)
        cp10k = counts.multiply(scale[:, None]).tocsr()
        detected = np.asarray(counts.sum(axis=0)).ravel() > 0
        if not np.any(detected):
            continue

        mean = np.asarray(cp10k.mean(axis=0)).ravel().astype(np.float64)
        mean_sq = np.asarray(cp10k.power(2).mean(axis=0)).ravel().astype(np.float64)
        sd = np.sqrt(np.maximum(mean_sq - mean**2, 0.0))
        valid = detected & np.isfinite(sd) & (sd > 1e-12)
        if not np.any(valid):
            continue

        cp_valid = cp10k[:, valid]
        genes_v = chunk_genes[valid]
        mean_v = mean[valid]
        sd_v = sd[valid]

        ut_x = (cp_valid.T @ u).T.astype(np.float64)
        spectrum_coef = np.linalg.solve(xtx, ut_x)
        ut_z = (ut_x - u_sum * mean_v[None, :]) / sd_v[None, :]
        score_coef = np.linalg.solve(xtx, ut_z)
        all_score_parts.append(pd.DataFrame(score_coef.T, index=genes_v, columns=program_cols))

        target_unclipped = spectrum_coef[target_idx, :]
        target_weight = np.maximum(target_unclipped, 0.0)
        target_score = score_coef[target_idx, :]
        rows.extend(
            {
                "gene": str(gene),
                "target_refit_cp10k_spectrum_weight_unclipped": float(unclipped),
                "target_refit_cp10k_spectrum_weight": float(weight),
                "target_gene_spectra_score": float(score),
                "gene_cp10k_mean": float(mu),
                "gene_cp10k_std": float(sigma),
            }
            for gene, unclipped, weight, score, mu, sigma in zip(
                genes_v, target_unclipped, target_weight, target_score, mean_v, sd_v
            )
        )

    adata.file.close()
    ranked = pd.DataFrame(rows).sort_values(SCORE_NAME, ascending=False).reset_index(drop=True)
    ranked["rank_by_gene_spectra_score"] = np.arange(1, ranked.shape[0] + 1)
    ranked["rank_by_cp10k_spectrum_weight"] = (
        ranked["target_refit_cp10k_spectrum_weight"].rank(method="first", ascending=False).astype(int)
    )
    ranked = ranked[
        [
            "gene",
            "target_refit_cp10k_spectrum_weight_unclipped",
            "target_refit_cp10k_spectrum_weight",
            "target_gene_spectra_score",
            "gene_cp10k_mean",
            "gene_cp10k_std",
            "rank_by_gene_spectra_score",
            "rank_by_cp10k_spectrum_weight",
        ]
    ]
    all_scores = pd.concat(all_score_parts, axis=0)
    all_scores.index.name = "gene"
    return ranked, all_scores
def plot_ranked_factor(ranked: pd.DataFrame, highlight: pd.DataFrame, selected_program: str) -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.8,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.9,
            "axes.spines.top": True,
            "axes.spines.right": True,
        }
    )
    fig, ax = plt.subplots(figsize=(4.0, 4.8))
    ax.axhline(0, color="#909090", lw=0.55, zorder=0)
    ax.scatter(
        ranked["rank_by_gene_spectra_score"],
        ranked[SCORE_NAME],
        s=6.5,
        color="#d1d1d1",
        edgecolor="none",
        rasterized=True,
        zorder=1,
    )

    labels = highlight.sort_values("rank_by_gene_spectra_score").head(N_LABEL_GENES).copy()
    ax.scatter(
        labels["rank_by_gene_spectra_score"],
        labels[SCORE_NAME],
        s=28,
        color=HIGHLIGHT_COLOR,
        edgecolor=HIGHLIGHT_COLOR,
        linewidth=0.2,
        zorder=3,
    )

    plot_order = labels.sort_values(SCORE_NAME, ascending=False).copy()
    text_y = top_left_label_y_positions(plot_order, ranked)
    x_text = max(2200, int(0.070 * ranked.shape[0]))
    for (_, row), y_text in zip(plot_order.iterrows(), text_y):
        ax.plot(
            [row["rank_by_gene_spectra_score"], x_text - 230],
            [row[SCORE_NAME], y_text],
            color=HIGHLIGHT_COLOR,
            lw=0.72,
            zorder=3,
            solid_capstyle="round",
        )
        txt = ax.text(
            x_text,
            y_text,
            row["gene"],
            ha="left",
            va="center",
            fontsize=10.4,
            fontstyle="italic",
            color="#111111",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.06),
            zorder=5,
        )
        txt.set_path_effects([path_effects.withStroke(linewidth=1.55, foreground="white", alpha=0.98)])

    x_max_display = int(ranked["rank_by_gene_spectra_score"].max())
    ax.set_xticks([0, 10000, 20000, 30000])
    ax.xaxis.set_major_formatter(FuncFormatter(comma_tick))
    ax.set_xlim(-0.02 * x_max_display, x_max_display)
    ax.set_ylim(ranked[SCORE_NAME].min() * 1.45, max(ranked[SCORE_NAME].max() * 1.15, float(text_y.max()) * 1.04))
    ax.set_xlabel("Ranked genes in factor", labelpad=6)
    ax.set_ylabel("cNMF gene spectra score", labelpad=6)
    ax.set_title(f"Merkel-specific program {selected_program}", pad=4, fontsize=10.6)
    ax.tick_params(axis="x", length=3.5, width=0.8, pad=1)
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha("right")
        label.set_rotation_mode("anchor")
    ax.tick_params(axis="y", length=3.5, width=0.8)
    ax.grid(False)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.17, top=0.92)

    for ext in ["pdf", "png"]:
        fig.savefig(
            FIGDIR / f"{OUT_STEM}.{ext}",
            dpi=300 if ext == "png" else None,
        )
    plt.close(fig)
def panel_f() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    TABLEDIR.mkdir(parents=True, exist_ok=True)
    REPORTDIR.mkdir(parents=True, exist_ok=True)

    selected_program = PROGRAM
    raw_usage = pd.read_csv(TABLEDIR / "refit_usages/K12_refit_usage_raw.tsv.gz", sep="\t", index_col=0)
    ranked, all_scores = compute_scores_with_raw_usage(raw_usage, selected_program)

    ranked.to_csv(TABLEDIR / f"{TABLE_STEM}.tsv.gz", sep="\t", index=False, compression="gzip")
    all_scores.to_csv(
        TABLEDIR / "all_gene_cnmf_like_gene_spectra_scores_all_programs_raw_usage.tsv.gz",
        sep="\t",
        compression="gzip",
    )

    highlight = ranked.loc[ranked["gene"].isin(PLOT_LABEL_GENES)].copy()
    missing = sorted(set(PLOT_LABEL_GENES) - set(highlight["gene"]))
    highlight.to_csv(TABLEDIR / "Merkel_05k_raw_usage_highlighted_gene_ranks.tsv", sep="\t", index=False)
    plot_ranked_factor(ranked, highlight, selected_program)

    stats = {
        "input_h5ad": str(INPUT_H5AD),
        "selected_program": selected_program,
        "score_definition": (
            "cNMF-like gene_spectra_score computed as the least-squares coefficient from "
            "raw refit cNMF usage to per-gene Z-scored CP10K expression."
        ),
        "ridge": RIDGE,
        "n_genes_scored": int(ranked.shape[0]),
        "n_negative_score_genes": int((ranked[SCORE_NAME] < 0).sum()),
        "score_min": float(ranked[SCORE_NAME].min()),
        "score_median": float(ranked[SCORE_NAME].median()),
        "score_max": float(ranked[SCORE_NAME].max()),
        "plot_label_rule": f"Only the top {N_LABEL_GENES} highlighted marker genes by gene spectra score rank are labeled.",
        "highlight_color": HIGHLIGHT_COLOR,
        "missing_highlight_genes": missing,
        "output_figure_pdf": str(FIGDIR / f"{OUT_STEM}.pdf"),
        "output_figure_png": str(FIGDIR / f"{OUT_STEM}.png"),
        "output_ranked_table": str(TABLEDIR / f"{TABLE_STEM}.tsv.gz"),
    }
    (REPORTDIR / "Merkel_05k_raw_usage_manifest.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )

    print(f"[selected_program] {selected_program}")
    print(
        "[score_stats] "
        f"n={ranked.shape[0]} neg={(ranked[SCORE_NAME] < 0).sum()} "
        f"min={ranked[SCORE_NAME].min():.4g} median={ranked[SCORE_NAME].median():.4g} "
        f"max={ranked[SCORE_NAME].max():.4g}"
    )
    print("[highlight_genes]")
    print(highlight[["gene", "rank_by_gene_spectra_score", SCORE_NAME]].sort_values("rank_by_gene_spectra_score").to_string(index=False))
    if missing:
        print("[missing_highlight_genes] " + ", ".join(missing))
    print(f"[done] {FIGDIR / (OUT_STEM + '.pdf')}")


if __name__ == "__main__":
    panel_e()
    panel_f()
