#!/usr/bin/env python

"""Summarise salivary-gland expression for DFSS locus genes in Warner Visium data.

The Warner data are Visium spots with author-provided top1 cell-type labels.
This script therefore estimates spot-level cell-type enrichment rather than
single-cell expression specificity.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

BASE = Path(
    f"{HOCA_DATA}/scDRS/"
    "analyses/figure5_gwas_integration"
)
WARNER_H5AD_DIR = Path(
    f"{HOCA_DATA}/scDRS/"
    "analyses/gsmap_warner_salivary_dfss/inputs/processed_h5ad"
)
OUT_DIR = BASE / "downstream_gene_analysis/DFSS_locus_eqtl"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

GENES = ["CA12", "RAB8B", "APH1B", "DEFB1"]
ANNOT_COLS = ["author_top1_celltype", "author_coarse_celltype", "cell_type"]

def _to_dense(x):
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)

def extract_expression() -> pd.DataFrame:
    rows = []
    h5ads = sorted(WARNER_H5AD_DIR.glob("block_*.warner_gsmap_ready.h5ad"))
    if not h5ads:
        raise FileNotFoundError(f"No processed Warner h5ad files found in {WARNER_H5AD_DIR}")

    for path in h5ads:
        adata = ad.read_h5ad(path, backed="r")
        present = [gene for gene in GENES if gene in adata.var_names]
        missing = sorted(set(GENES) - set(present))
        if missing:
            print(f"[WARN] {path.name}: missing genes {missing}")
        if not present:
            continue

        sub = adata[:, present]
        if "counts" in adata.layers:
            matrix = _to_dense(sub.layers["counts"])
        else:
            matrix = _to_dense(sub.X)

        if "total_counts" in adata.obs:
            total_counts = pd.to_numeric(adata.obs["total_counts"], errors="coerce").to_numpy(dtype=float)
        else:
            total_counts = np.full(adata.n_obs, np.nan)
        if np.isnan(total_counts).all():
            full = adata[:, :]
            if "counts" in adata.layers:
                full_matrix = _to_dense(full.layers["counts"])
            else:
                full_matrix = _to_dense(full.X)
            total_counts = np.asarray(full_matrix.sum(axis=1), dtype=float).ravel()
        total_counts = np.where(total_counts <= 0, np.nan, total_counts)

        norm = np.log1p(matrix / total_counts[:, None] * 10000.0)
        detected = matrix > 0

        obs = adata.obs.copy()
        block = str(obs["Block"].iloc[0]) if "Block" in obs else path.stem.split(".")[0]
        obs_cols = {
            "block": block,
            "disease": obs["disease"].astype(str).to_numpy() if "disease" in obs else "unknown",
            "donor_id": obs["donor_id"].astype(str).to_numpy() if "donor_id" in obs else "unknown",
        }
        for col in ANNOT_COLS:
            obs_cols[col] = obs[col].astype(str).to_numpy() if col in obs else "unknown"

        for j, gene in enumerate(present):
            df_gene = pd.DataFrame(
                {
                    **obs_cols,
                    "gene": gene,
                    "expr_log1p_cp10k": norm[:, j],
                    "detected": detected[:, j],
                }
            )
            rows.append(df_gene)

    return pd.concat(rows, ignore_index=True)

def summarise(expr: pd.DataFrame) -> pd.DataFrame:
    summaries = []
    for annot_col in ANNOT_COLS:
        for disease_mode, data in [("all", expr), *expr.groupby("disease")]:
            group = (
                data.groupby(["gene", annot_col], dropna=False)
                .agg(
                    n_spots=("expr_log1p_cp10k", "size"),
                    mean_log1p_cp10k=("expr_log1p_cp10k", "mean"),
                    median_log1p_cp10k=("expr_log1p_cp10k", "median"),
                    pct_detected=("detected", lambda x: 100.0 * float(np.mean(x))),
                    n_blocks=("block", "nunique"),
                    n_donors=("donor_id", "nunique"),
                )
                .reset_index()
                .rename(columns={annot_col: "annotation"})
            )
            group["annotation_level"] = annot_col
            group["disease_group"] = disease_mode
            group["mean_rank_within_gene"] = group.groupby("gene")["mean_log1p_cp10k"].rank(
                ascending=False, method="min"
            )
            denom = group.groupby("gene")["mean_log1p_cp10k"].transform("sum")
            group["specificity_fraction_of_means"] = np.where(
                denom > 0, group["mean_log1p_cp10k"] / denom, np.nan
            )
            summaries.append(group)

    out = pd.concat(summaries, ignore_index=True)
    return out[
        [
            "annotation_level",
            "disease_group",
            "gene",
            "annotation",
            "mean_rank_within_gene",
            "specificity_fraction_of_means",
            "mean_log1p_cp10k",
            "median_log1p_cp10k",
            "pct_detected",
            "n_spots",
            "n_blocks",
            "n_donors",
        ]
    ].sort_values(["annotation_level", "disease_group", "gene", "mean_rank_within_gene"])

def build_top_tables(summary: pd.DataFrame) -> pd.DataFrame:
    top = summary[
        (summary["annotation_level"].isin(["author_top1_celltype", "author_coarse_celltype"]))
        & (summary["disease_group"] == "all")
        & (summary["mean_rank_within_gene"] <= 8)
    ].copy()
    return top.sort_values(["annotation_level", "gene", "mean_rank_within_gene"])

def plot_dotplot(summary: pd.DataFrame) -> None:
    data = summary[
        (summary["annotation_level"] == "author_top1_celltype")
        & (summary["disease_group"] == "all")
    ].copy()

    keep_annotations = [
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
        "PRR4-CST3-WFDC2- SMACs",
        "Myoepithelial cell",
        "Fibroblasts",
        "IgA Plasma Cells",
        "B Cells",
        "CD4+ T Cells",
        "CD8+ Effector T Cells",
    ]
    data = data[data["annotation"].isin(keep_annotations)].copy()
    data["annotation"] = pd.Categorical(data["annotation"], categories=keep_annotations[::-1], ordered=True)
    data["gene"] = pd.Categorical(data["gene"], categories=GENES, ordered=True)
    data = data.sort_values(["annotation", "gene"])

    fig, ax = plt.subplots(figsize=(5.4, 5.9), dpi=260)
    x = data["gene"].cat.codes.to_numpy()
    y = data["annotation"].cat.codes.to_numpy()
    sizes = np.clip(data["pct_detected"].to_numpy(), 0, 100) * 2.3 + 8
    sc = ax.scatter(
        x,
        y,
        s=sizes,
        c=data["mean_log1p_cp10k"],
        cmap="YlOrRd",
        edgecolor="#333333",
        linewidth=0.25,
    )
    ax.set_xticks(range(len(GENES)))
    ax.set_xticklabels(GENES, rotation=35, ha="right")
    ax.set_yticks(range(len(keep_annotations)))
    ax.set_yticklabels(keep_annotations[::-1])
    ax.set_xlabel("")
    ax.set_ylabel("Warner salivary gland top1 annotation")
    ax.set_title("DFSS locus genes in salivary gland spatial spots", fontsize=10)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.5)
    ax.tick_params(labelsize=7.5)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("Mean log1p(CP10K)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    for pct in [10, 30, 60]:
        ax.scatter([], [], s=pct * 2.3 + 8, c="white", edgecolor="#333333", linewidth=0.25, label=f"{pct}%")
    ax.legend(
        title="Detected spots",
        bbox_to_anchor=(1.02, 0.10),
        loc="lower left",
        frameon=False,
        fontsize=7,
        title_fontsize=7,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dfss_locus_genes_warner_salivary_expression_dotplot.pdf")
    fig.savefig(FIG_DIR / "dfss_locus_genes_warner_salivary_expression_dotplot.png")
    plt.close(fig)

def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    expr = extract_expression()
    expr.to_csv(TABLE_DIR / "dfss_locus_genes_warner_salivary_spot_expression_long.tsv", sep="\t", index=False)

    summary = summarise(expr)
    summary.to_csv(TABLE_DIR / "dfss_locus_genes_warner_salivary_expression_by_celltype.tsv", sep="\t", index=False)

    top = build_top_tables(summary)
    top.to_csv(TABLE_DIR / "dfss_locus_genes_warner_salivary_expression_top_celltypes.tsv", sep="\t", index=False)

    plot_dotplot(summary)
    print(top.to_string(index=False))

if __name__ == "__main__":
    main()
