#!/usr/bin/env python

"""Create DFSS-DEFB1 ductal mechanism figures.

This script does not rerun scDRS or gsMAP. It reuses:
  1. DFSS x Ductal scDRS/gsMAP gene concordance table.
  2. Warner salivary gland gsMAP spatial projection spot table.
  3. Warner processed spatial h5ad files for H&E, coordinates and expression.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize, TwoSlopeNorm
from scipy import sparse
from scipy.stats import mannwhitneyu

BASE = Path(
    f"{HOCA_DATA}/scDRS/"
    "analyses/figure5_gwas_integration"
)
WARNER = Path(
    f"{HOCA_DATA}/scDRS/"
    "analyses/gsmap_warner_salivary_dfss"
)
OUT = BASE / "downstream_gene_analysis/DFSS_locus_eqtl"
FIG = OUT / "figures"
TAB = OUT / "tables"

CONCORDANCE = BASE / "tables/dfss_ductal_scdrs_gsmap_gene_concordance.tsv"
GS_SPOT = WARNER / "results/summary/warner_dfss_spatial_projection_ductal_top_blocks_spot_table.tsv.gz"
GS_BLOCKS = WARNER / "results/summary/warner_dfss_spatial_projection_selected_ductal_blocks.tsv"
H5AD_DIR = WARNER / "inputs/processed_h5ad"

MAIN_GENE = "DEFB1"
MARKERS = [
    "DEFB1",
    "KRT7",
    "KRT19",
    "CA12",
    "SLC4A4",
    "SLC26A6",
    "AQP5",
    "MUC7",
    "MUC5B",
    "LTF",
    "WFDC2",
]
CELLTYPE_ORDER = [
    "Ductal Cells",
    "Ductal Progenitors",
    "Intermediate Epithelium",
    "Ionocytes",
    "Terminal Mucous Acini",
    "Transitioning Mucous Acini",
    "High ZG16B SMACs",
    "PRR4+CST3+WFDC2+ SMACs",
    "PRR4+CST3+WFDC2- SMACs",
    "PRR4+CST3-WFDC2- SMACs",
    "PRR4- Transitioning SMACs",
    "Myoepithelial cell",
    "Fibroblasts",
    "IgA Plasma Cells",
    "B Cells",
    "Dendritic Cells",
    "CD4+ T Cells",
    "CD8+ Exhausted T Cells",
]

def to_dense(x):
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)

def style_plain(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7)

def load_h5ad(sample: str) -> ad.AnnData:
    path = H5AD_DIR / f"{sample}.warner_gsmap_ready.h5ad"
    if not path.exists():
        raise FileNotFoundError(path)
    return ad.read_h5ad(path)

def load_hires_image(a: ad.AnnData) -> np.ndarray | None:
    for lib in a.uns.get("spatial", {}).values():
        if isinstance(lib, dict) and "images" in lib and "hires" in lib["images"]:
            return np.asarray(lib["images"]["hires"])
    return None

def extract_marker_expression(a: ad.AnnData, genes: list[str]) -> pd.DataFrame:
    present = [g for g in genes if g in a.var_names]
    if not present:
        raise ValueError("None of requested genes are present in the h5ad object")
    sub = a[:, present]
    matrix = to_dense(sub.layers["counts"] if "counts" in sub.layers else sub.X).astype(float)
    total = pd.to_numeric(a.obs.get("total_counts"), errors="coerce").to_numpy(dtype=float)
    if np.isnan(total).all():
        full = to_dense(a.layers["counts"] if "counts" in a.layers else a.X).astype(float)
        total = np.asarray(full.sum(axis=1), dtype=float).ravel()
    total = np.where(total <= 0, np.nan, total)
    norm = np.log1p(matrix / total[:, None] * 10000.0)
    out = pd.DataFrame(norm, columns=[f"{g}_log1p_cp10k" for g in present], index=a.obs_names.astype(str))
    for g in present:
        out[f"{g}_detected"] = matrix[:, present.index(g)] > 0
    out["spot"] = out.index.astype(str)
    return out.reset_index(drop=True)

def add_spatial_expression(spot: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for sample, sub in spot.groupby("sample_name", sort=False):
        a = load_h5ad(sample)
        expr = extract_marker_expression(a, [MAIN_GENE])
        frames.append(sub.merge(expr, on="spot", how="left"))
    return pd.concat(frames, ignore_index=True)

def classify_spots(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ductal_abundance"] = pd.to_numeric(out.get("Ductal Cells"), errors="coerce")
    out["gsmap_z"] = pd.to_numeric(out.get("z"), errors="coerce")
    out["gsmap_p"] = pd.to_numeric(out.get("p"), errors="coerce")
    out["defb1_expr"] = pd.to_numeric(out.get("DEFB1_log1p_cp10k"), errors="coerce")
    out["ductal_region"] = False
    out["dfss_high"] = False
    out["dfss_nominal_pos"] = (out["gsmap_p"] < 0.05) & (out["gsmap_z"] > 0)
    out["defb1_high"] = False
    for sample, idx in out.groupby("sample_name").groups.items():
        sub = out.loc[idx]
        ductal_thr = max(0.20, float(np.nanquantile(sub["ductal_abundance"], 0.75)))
        out.loc[idx, "ductal_region"] = (
            sub["author_top1_celltype"].astype(str).eq("Ductal Cells")
            | (sub["ductal_abundance"] >= ductal_thr)
        )
        out.loc[idx, "dfss_high"] = sub["gsmap_z"] >= np.nanquantile(sub["gsmap_z"], 0.85)
        out.loc[idx, "defb1_high"] = sub["defb1_expr"] >= np.nanquantile(sub["defb1_expr"], 0.75)
    out["triple_overlap"] = out["ductal_region"] & out["dfss_high"] & out["defb1_high"]
    return out

def summarize_overlap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, sub in df.groupby("sample_name", sort=False):
        high = sub["dfss_high"] & sub["ductal_region"]
        bg = ~high
        try:
            p = mannwhitneyu(
                sub.loc[high, "defb1_expr"].dropna(),
                sub.loc[bg, "defb1_expr"].dropna(),
                alternative="two-sided",
            ).pvalue
        except ValueError:
            p = np.nan
        rows.append(
            {
                "sample_name": sample,
                "n_spots": len(sub),
                "n_ductal_region": int(sub["ductal_region"].sum()),
                "n_dfss_high_top15pct": int(sub["dfss_high"].sum()),
                "n_defb1_high_top25pct": int(sub["defb1_high"].sum()),
                "n_dfss_high_ductal_region": int(high.sum()),
                "n_triple_overlap_dfss_high_ductal_defb1_high": int(sub["triple_overlap"].sum()),
                "mean_defb1_dfss_high_ductal": float(sub.loc[high, "defb1_expr"].mean()),
                "mean_defb1_other": float(sub.loc[bg, "defb1_expr"].mean()),
                "median_defb1_dfss_high_ductal": float(sub.loc[high, "defb1_expr"].median()),
                "median_defb1_other": float(sub.loc[bg, "defb1_expr"].median()),
                "mannwhitney_p_defb1_high_ductal_vs_other": p,
                "spearman_defb1_dfss_z": float(sub[["defb1_expr", "gsmap_z"]].corr(method="spearman").iloc[0, 1]),
                "spearman_defb1_ductal_abundance": float(
                    sub[["defb1_expr", "ductal_abundance"]].corr(method="spearman").iloc[0, 1]
                ),
            }
        )
    return pd.DataFrame(rows)

def plot_gene_evidence_panel_a_only(df: pd.DataFrame) -> None:
    """Plot the scDRS x gsMAP candidate-gene evidence scatter as a standalone panel."""
    df = df.copy()
    defb1 = df[df["gene_symbol"] == MAIN_GENE].iloc[0]
    df["evidence_alpha_score"] = (
        0.50 * df["scdrs_priority_percentile"].rank(pct=True)
        + 0.50 * df["gsmap_spatial_gene_support_percentile"].rank(pct=True)
    )
    df["evidence_alpha_score"] = df["evidence_alpha_score"].clip(0, 1)
    df["high_evidence"] = (
        (df["scdrs_priority_percentile"] >= 0.90)
        & (df["gsmap_spatial_gene_support_percentile"] >= 0.95)
    )
    top_labels = set(df.sort_values("rank_joint").head(4)["gene_symbol"]) | {MAIN_GENE}
    top_labels |= set(
        df[
            (df["scdrs_priority_percentile"] >= 0.985)
            & (df["gsmap_spatial_gene_support_percentile"] >= 0.985)
        ]["gene_symbol"]
    )

    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=280)
    norm = Normalize(0, 1)

    bins = np.linspace(0, 1, 6)
    for i in range(len(bins) - 1):
        sub = df[(df["evidence_alpha_score"] >= bins[i]) & (df["evidence_alpha_score"] < bins[i + 1])]
        if sub.empty:
            continue
        alpha = 0.22 + 0.11 * i
        ax.scatter(
            sub["scdrs_priority_percentile"],
            sub["gsmap_spatial_gene_support_percentile"],
            c=sub["c3_specificity_percentile_all_genes"],
            s=np.clip(sub["magma_neglog10p"], 0.2, 6) * 10,
            cmap="YlGnBu",
            norm=norm,
            edgecolor="#4c4c4c",
            linewidth=0.12,
            alpha=alpha,
            rasterized=True,
        )

    high = df[df["high_evidence"]]
    sc = ax.scatter(
        high["scdrs_priority_percentile"],
        high["gsmap_spatial_gene_support_percentile"],
        c=high["c3_specificity_percentile_all_genes"],
        s=np.clip(high["magma_neglog10p"], 0.2, 6) * 17,
        cmap="YlGnBu",
        norm=norm,
        edgecolor="#222222",
        linewidth=0.28,
        alpha=0.95,
        zorder=4,
    )
    ax.scatter(
        [defb1["scdrs_priority_percentile"]],
        [defb1["gsmap_spatial_gene_support_percentile"]],
        s=135,
        facecolor="#d43f2a",
        edgecolor="black",
        linewidth=0.65,
        zorder=6,
    )

    label_df = df[df["gene_symbol"].isin(top_labels)].sort_values("rank_joint").copy()
    label_offsets = {
        "DEFB1": (0.018, -0.040),
        "SH3PXD2B": (0.016, 0.018),
        "PPP1R12B": (-0.145, 0.018),
        "ARID1B": (0.018, -0.034),
        "CHCHD3": (-0.135, -0.038),
        "CRY1": (0.020, 0.034),
    }
    placed: list[dict[str, float]] = []
    for _, row in label_df.iterrows():
        dx, dy = label_offsets.get(row["gene_symbol"], (0.014, 0.016))
        x = float(row["scdrs_priority_percentile"] + dx)
        y = float(row["gsmap_spatial_gene_support_percentile"] + dy)
        text = str(row["gene_symbol"])
        width = max(0.050, 0.0150 * len(text))
        height = 0.050
        for _ in range(140):
            moved = False
            for other in placed:
                if abs(x - other["x"]) < (width + other["w"]) / 2 and abs(y - other["y"]) < (height + other["h"]) / 2:
                    direction = 1 if y >= other["y"] else -1
                    y += direction * 0.024
                    x += 0.012 if x >= other["x"] else -0.012
                    moved = True
            x = min(max(x, -0.18), 1.23)
            y = min(max(y, -0.13), 1.20)
            if not moved:
                break
        placed.append({"x": x, "y": y, "w": width, "h": height})
        ax.plot(
            [row["scdrs_priority_percentile"], x],
            [row["gsmap_spatial_gene_support_percentile"], y],
            color="#6d6d6d" if row["gene_symbol"] != MAIN_GENE else "#7a1f18",
            lw=0.35,
            alpha=0.55,
            zorder=5,
        )
        ax.text(
            x,
            y,
            text,
            fontsize=6.2 if row["gene_symbol"] != MAIN_GENE else 7.5,
            color="#7a1f18" if row["gene_symbol"] == MAIN_GENE else "#2d2d2d",
            weight="bold" if row["gene_symbol"] == MAIN_GENE else "normal",
            zorder=7,
            ha="left",
            va="center",
        )

    ax.axvline(0.90, color="#555555", lw=0.65, ls="--", alpha=0.85)
    ax.axhline(0.95, color="#555555", lw=0.65, ls="--", alpha=0.85)
    ax.set_xlim(-0.18, 1.23)
    ax.set_ylim(-0.13, 1.20)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("scDRS-aligned celltype_level3 gene priority percentile")
    ax.set_ylabel("gsMAP spatial support percentile")
    ax.set_title("DFSS x Ductal candidate genes", fontsize=10)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.025)
    cb.set_label("Ductal specificity percentile", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    style_plain(ax)
    fig.subplots_adjust(left=0.16, right=0.88, bottom=0.14, top=0.92)
    fig.savefig(FIG / "scdrs_gsmap_ductal_mechanism_evidence.pdf")
    fig.savefig(FIG / "scdrs_gsmap_ductal_mechanism_evidence.png", dpi=300)
    plt.close(fig)

def he_axis(ax, sub: pd.DataFrame, pad: float = 70) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_xlim(sub["spatial_x_hires"].min() - pad, sub["spatial_x_hires"].max() + pad)
    ax.set_ylim(sub["spatial_y_hires"].max() + pad, sub["spatial_y_hires"].min() - pad)
    for spine in ax.spines.values():
        spine.set_visible(False)

def plot_selected_block_spatial(
    df: pd.DataFrame,
    blocks: pd.DataFrame,
    output_prefix: str = "warner_spatial_dfss_ductal_expression_selected_blocks",
) -> None:
    samples = blocks["sample_name"].tolist()
    z_abs = max(1.5, min(3.0, float(np.nanpercentile(np.abs(df["gsmap_z"]), 98))))
    z_norm = TwoSlopeNorm(vmin=-z_abs, vcenter=0, vmax=z_abs)
    expr_vmax = float(np.nanpercentile(df["defb1_expr"], 98))
    expr_norm = Normalize(vmin=0, vmax=max(expr_vmax, 1.0))

    fig, axes = plt.subplots(
        len(samples),
        4,
        figsize=(9.2, 2.18 * len(samples)),
        dpi=260,
        constrained_layout=True,
    )
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, sample in enumerate(samples):
        sub = df[df["sample_name"] == sample].copy()
        meta = blocks[blocks["sample_name"] == sample].iloc[0]
        a = load_h5ad(sample)
        img = load_hires_image(a)
        title_prefix = f"{sample} | ductal gsMAP p={float(meta['p_cauchy']):.3g}"

        ax = axes[i, 0]
        if img is not None:
            ax.imshow(img, origin="upper", alpha=0.92)
        ax.scatter(
            sub["spatial_x_hires"],
            sub["spatial_y_hires"],
            c=sub["defb1_expr"],
            cmap="Reds",
            norm=expr_norm,
            s=15,
            linewidths=0,
            alpha=0.94,
        )
        ax.set_title(f"{title_prefix}\nDEFB1 expression", fontsize=7.5)
        he_axis(ax, sub)

        ax = axes[i, 1]
        sc_z = ax.scatter(
            sub["spatial_x"],
            sub["spatial_y"],
            c=sub["gsmap_z"],
            cmap="RdBu_r",
            norm=z_norm,
            s=13,
            linewidths=0,
            alpha=0.95,
        )
        ax.set_title("DFSS gsMAP z", fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.invert_yaxis()
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax = axes[i, 2]
        sc_d = ax.scatter(
            sub["spatial_x"],
            sub["spatial_y"],
            c=sub["ductal_abundance"],
            cmap="viridis",
            s=13,
            linewidths=0,
            alpha=0.95,
        )
        ax.set_title("Ductal abundance", fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.invert_yaxis()
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax = axes[i, 3]
        if img is not None:
            ax.imshow(img, origin="upper", alpha=0.90)
        ax.scatter(
            sub.loc[~sub["dfss_high"], "spatial_x_hires"],
            sub.loc[~sub["dfss_high"], "spatial_y_hires"],
            c="#404040",
            s=9,
            linewidths=0,
            alpha=0.25,
        )
        ax.scatter(
            sub.loc[sub["ductal_region"], "spatial_x_hires"],
            sub.loc[sub["ductal_region"], "spatial_y_hires"],
            c="#139997",
            s=13,
            linewidths=0,
            alpha=0.70,
            label="ductal-rich",
        )
        ax.scatter(
            sub.loc[sub["dfss_high"], "spatial_x_hires"],
            sub.loc[sub["dfss_high"], "spatial_y_hires"],
            facecolors="none",
            edgecolors="#cf2e1f",
            s=29,
            linewidths=0.75,
            alpha=0.95,
            label="top 15% DFSS z",
        )
        ax.scatter(
            sub.loc[sub["triple_overlap"], "spatial_x_hires"],
            sub.loc[sub["triple_overlap"], "spatial_y_hires"],
            c="#9a1111",
            s=18,
            linewidths=0,
            alpha=0.98,
            label="DFSS+ductal+DEFB1",
        )
        ax.set_title("Spatial overlap", fontsize=7.5)
        he_axis(ax, sub)
        if i == 0:
            ax.legend(
                frameon=True,
                fontsize=5.8,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.06),
                ncol=1,
                borderpad=0.25,
                handletextpad=0.35,
            )

    cbar1 = fig.colorbar(mpl.cm.ScalarMappable(norm=expr_norm, cmap="Reds"), ax=axes[:, 0], fraction=0.025, pad=0.01)
    cbar1.set_label("DEFB1 log1p(CP10K)", fontsize=6.5)
    cbar1.ax.tick_params(labelsize=6)
    cbar2 = fig.colorbar(sc_z, ax=axes[:, 1], fraction=0.025, pad=0.01)
    cbar2.set_label("DFSS z", fontsize=6.5)
    cbar2.ax.tick_params(labelsize=6)
    cbar3 = fig.colorbar(sc_d, ax=axes[:, 2], fraction=0.025, pad=0.01)
    cbar3.set_label("Ductal abundance", fontsize=6.5)
    cbar3.ax.tick_params(labelsize=6)
    fig.suptitle("DFSS ductal mechanism in Warner salivary gland spatial transcriptomics", fontsize=10.5)
    fig.savefig(FIG / f"{output_prefix}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{output_prefix}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

def plot_best_block_detail(df: pd.DataFrame, blocks: pd.DataFrame) -> None:
    sample = blocks.sort_values("p_cauchy").iloc[0]["sample_name"]
    sub = df[df["sample_name"] == sample].copy()
    a = load_h5ad(sample)
    img = load_hires_image(a)
    z_norm = TwoSlopeNorm(
        vmin=max(-2.5, float(np.nanpercentile(sub["gsmap_z"], 2))),
        vcenter=0,
        vmax=min(2.8, float(np.nanpercentile(sub["gsmap_z"], 98))),
    )
    expr_norm = Normalize(0, max(1.0, float(np.nanpercentile(sub["defb1_expr"], 98))))

    fig = plt.figure(figsize=(8.2, 5.2), dpi=260)
    gs = fig.add_gridspec(2, 3, wspace=0.26, hspace=0.32)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]

    ax = axes[0]
    if img is not None:
        ax.imshow(img, origin="upper")
    ax.set_title(f"{sample} H&E", fontsize=8)
    he_axis(ax, sub)

    ax = axes[1]
    if img is not None:
        ax.imshow(img, origin="upper", alpha=0.90)
    sc = ax.scatter(sub["spatial_x_hires"], sub["spatial_y_hires"], c=sub["defb1_expr"], cmap="Reds", norm=expr_norm, s=16, linewidths=0)
    ax.set_title("DEFB1 expression", fontsize=8)
    he_axis(ax, sub)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.01)
    cb.ax.tick_params(labelsize=6)

    ax = axes[2]
    sc = ax.scatter(sub["spatial_x"], sub["spatial_y"], c=sub["gsmap_z"], cmap="RdBu_r", norm=z_norm, s=14, linewidths=0)
    ax.set_title("DFSS gsMAP z", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.01)
    cb.ax.tick_params(labelsize=6)

    ax = axes[3]
    sc = ax.scatter(sub["spatial_x"], sub["spatial_y"], c=sub["ductal_abundance"], cmap="viridis", s=14, linewidths=0)
    ax.set_title("Ductal abundance", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.01)
    cb.ax.tick_params(labelsize=6)

    ax = axes[4]
    sns.scatterplot(
        data=sub,
        x="ductal_abundance",
        y="defb1_expr",
        hue="dfss_high",
        palette={False: "#8e8e8e", True: "#c7352b"},
        s=19,
        linewidth=0,
        ax=ax,
        legend=False,
    )
    rho = sub[["ductal_abundance", "defb1_expr"]].corr(method="spearman").iloc[0, 1]
    ax.set_title(f"DEFB1 vs ductal abundance\nSpearman rho={rho:.2f}", fontsize=8)
    ax.set_xlabel("Ductal abundance")
    ax.set_ylabel("DEFB1 log1p(CP10K)")
    style_plain(ax)

    ax = axes[5]
    sns.scatterplot(
        data=sub,
        x="gsmap_z",
        y="defb1_expr",
        hue="ductal_region",
        palette={False: "#909090", True: "#139997"},
        s=19,
        linewidth=0,
        ax=ax,
        legend=True,
    )
    rho = sub[["gsmap_z", "defb1_expr"]].corr(method="spearman").iloc[0, 1]
    ax.axvline(0, color="#555555", lw=0.6)
    ax.set_title(f"DEFB1 vs DFSS z\nSpearman rho={rho:.2f}", fontsize=8)
    ax.set_xlabel("DFSS gsMAP z")
    ax.set_ylabel("DEFB1 log1p(CP10K)")
    ax.legend(title="Ductal-rich", frameon=False, fontsize=6, title_fontsize=6)
    style_plain(ax)

    fig.suptitle("Detailed spatial mechanism view: DFSS, ductal abundance and DEFB1", fontsize=10.5)
    fig.savefig(FIG / "warner_best_block_spatial_mechanism_detail.pdf", bbox_inches="tight")
    fig.savefig(FIG / "warner_best_block_spatial_mechanism_detail.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

def extract_marker_dotplot_data() -> pd.DataFrame:
    rows = []
    h5ads = sorted(H5AD_DIR.glob("block_*.warner_gsmap_ready.h5ad"))
    for path in h5ads:
        a = ad.read_h5ad(path)
        genes = [g for g in MARKERS if g in a.var_names]
        expr = extract_marker_expression(a, genes)
        obs = a.obs[["author_top1_celltype", "disease", "donor_id"]].copy()
        obs["spot"] = obs.index.astype(str)
        long = obs.merge(expr, on="spot", how="left")
        for gene in genes:
            rows.append(
                long[["spot", "author_top1_celltype", "disease", "donor_id", f"{gene}_log1p_cp10k", f"{gene}_detected"]]
                .rename(columns={f"{gene}_log1p_cp10k": "expr", f"{gene}_detected": "detected"})
                .assign(gene=gene, sample_name=path.name.split(".")[0])
            )
    data = pd.concat(rows, ignore_index=True)
    summary = (
        data.groupby(["gene", "author_top1_celltype"], dropna=False)
        .agg(
            mean_expr=("expr", "mean"),
            pct_detected=("detected", lambda x: 100 * float(np.mean(x))),
            n_spots=("expr", "size"),
            n_blocks=("sample_name", "nunique"),
            n_donors=("donor_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"author_top1_celltype": "cell_type"})
    )
    return summary

def plot_marker_dotplot(summary: pd.DataFrame) -> None:
    data = summary[summary["cell_type"].isin(CELLTYPE_ORDER)].copy()
    data["cell_type"] = pd.Categorical(data["cell_type"], categories=CELLTYPE_ORDER[::-1], ordered=True)
    data["gene"] = pd.Categorical(data["gene"], categories=MARKERS, ordered=True)
    data = data.sort_values(["cell_type", "gene"])

    fig, ax = plt.subplots(figsize=(7.1, 5.6), dpi=260)
    sc = ax.scatter(
        data["gene"].cat.codes,
        data["cell_type"].cat.codes,
        s=np.clip(data["pct_detected"], 0, 100) * 2.0 + 8,
        c=data["mean_expr"],
        cmap="YlOrRd",
        edgecolors="#303030",
        linewidths=0.25,
    )
    ax.set_xticks(range(len(MARKERS)))
    ax.set_xticklabels(MARKERS, rotation=35, ha="right")
    ax.set_yticks(range(len(CELLTYPE_ORDER)))
    ax.set_yticklabels(CELLTYPE_ORDER[::-1])
    ax.set_title("Warner salivary gland expression context for DEFB1 and glandular markers", fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(labelsize=7.2)
    ax.grid(axis="x", color="#e5e5e5", lw=0.45)
    cb = fig.colorbar(sc, ax=ax, fraction=0.040, pad=0.02)
    cb.set_label("Mean log1p(CP10K)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    for pct in [10, 30, 60]:
        ax.scatter([], [], s=pct * 2.0 + 8, c="white", edgecolors="#303030", linewidths=0.25, label=f"{pct}%")
    ax.legend(title="Detected spots", frameon=False, fontsize=6.5, title_fontsize=6.5, loc="lower right")
    sns.despine(ax=ax, left=False, bottom=False)
    fig.tight_layout()
    fig.savefig(FIG / "warner_salivary_marker_expression_dotplot.pdf")
    fig.savefig(FIG / "warner_salivary_marker_expression_dotplot.png", dpi=300)
    plt.close(fig)

def plot_overlap_summary(summary: pd.DataFrame, blocks: pd.DataFrame) -> None:
    data = summary.merge(blocks[["sample_name", "p_cauchy"]], on="sample_name", how="left")
    data = data.sort_values("p_cauchy")

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.7), dpi=260, constrained_layout=True)

    ax = axes[0]
    x = np.arange(len(data))
    ax.bar(x - 0.18, data["mean_defb1_dfss_high_ductal"], width=0.36, color="#c7352b", label="DFSS-high ductal")
    ax.bar(x + 0.18, data["mean_defb1_other"], width=0.36, color="#b9b9b9", label="Other spots")
    ax.set_xticks(x)
    ax.set_xticklabels(data["sample_name"], rotation=35, ha="right")
    ax.set_ylabel("Mean DEFB1 log1p(CP10K)")
    ax.set_title("DEFB1 expression in risk-enriched ductal spots")
    ax.legend(frameon=False, fontsize=6.5)
    style_plain(ax)

    ax = axes[1]
    ax.bar(
        x,
        data["n_triple_overlap_dfss_high_ductal_defb1_high"],
        color="#8f1d1d",
        label="DFSS-high + ductal + DEFB1-high",
    )
    ax.bar(
        x,
        data["n_dfss_high_ductal_region"] - data["n_triple_overlap_dfss_high_ductal_defb1_high"],
        bottom=data["n_triple_overlap_dfss_high_ductal_defb1_high"],
        color="#e7b2a8",
        label="DFSS-high + ductal only",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(data["sample_name"], rotation=35, ha="right")
    ax.set_ylabel("Number of spots")
    ax.set_title("Spatial overlap counts")
    ax.legend(frameon=False, fontsize=6.2)
    style_plain(ax)

    ax = axes[2]
    ax.scatter(
        data["spearman_defb1_ductal_abundance"],
        data["spearman_defb1_dfss_z"],
        s=75,
        c=-np.log10(data["p_cauchy"]),
        cmap="Reds",
        edgecolor="#333333",
        linewidth=0.35,
    )
    for _, row in data.iterrows():
        ax.text(row["spearman_defb1_ductal_abundance"] + 0.01, row["spearman_defb1_dfss_z"] + 0.005, row["sample_name"], fontsize=6.5)
    ax.axhline(0, color="#555555", lw=0.55)
    ax.axvline(0, color="#555555", lw=0.55)
    ax.set_xlabel("Spearman DEFB1 vs ductal abundance")
    ax.set_ylabel("Spearman DEFB1 vs DFSS z")
    ax.set_title("Block-level spatial correlations")
    style_plain(ax)

    fig.suptitle("DEFB1, DFSS gsMAP signal and ductal spatial overlap", fontsize=10.5)
    fig.savefig(FIG / "warner_spatial_overlap_summary.pdf", bbox_inches="tight")
    fig.savefig(FIG / "warner_spatial_overlap_summary.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="DejaVu Sans")

    concordance = pd.read_csv(CONCORDANCE, sep="\t")
    plot_gene_evidence_panel_a_only(concordance)

    blocks = pd.read_csv(GS_BLOCKS, sep="\t")
    spot = pd.read_csv(GS_SPOT, sep="\t")
    spot = add_spatial_expression(spot)
    spot = classify_spots(spot)
    spot.to_csv(TAB / "warner_spatial_dfss_ductal_spot_table.tsv.gz", sep="\t", index=False, compression="gzip")

    summary = summarize_overlap(spot)
    summary.to_csv(TAB / "warner_spatial_overlap_expression_summary.tsv", sep="\t", index=False)

    marker_summary = extract_marker_dotplot_data()
    marker_summary.to_csv(TAB / "warner_salivary_marker_expression_by_celltype.tsv", sep="\t", index=False)

    plot_selected_block_spatial(spot, blocks)
    plot_best_block_detail(spot, blocks)
    plot_marker_dotplot(marker_summary)
    plot_overlap_summary(summary, blocks)

    print("Generated DEFB1/DFSS ductal mechanism figures:")
    for path in sorted(FIG.glob("*")):
        if path.suffix in {".pdf", ".png"}:
            print(path)
    print("Summary:")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
