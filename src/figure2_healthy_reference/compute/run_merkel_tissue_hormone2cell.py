from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import json
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse

import hormone2cell
from hormone2cell import data as h2c_data

INPUT_H5AD = Path(
    f"{HOCA_DATA}/h5ad/healthy_subset/"
    "Healthy_non_gland_epithelium_well_annotated.h5ad"
)
OUTDIR = Path(f"{HOCA_DATA}/Hormone2cell/merkel_hormone2cell")

CELLTYPE_COL = "celltype_level4"
TISSUE_CANDIDATES = ["Tissue", "tissue"]
COUNTS_LAYER = "counts"
MERKEL_LABEL = "Merkel cell"
TARGET_TISSUES = ["Hard Palate", "Gingival Mucosa"]
MIN_TISSUE_CELLS = 5

H2C_INCLUDE_COLS_PROD = [
    "hpc_include1",
    "hpc_include2",
    "hpc_include3",
    "hpc_include4",
    "hpc_include5",
    "hpc_include6",
    "hpc_include7",
    "hpc_include8",
]
H2C_EXCLUDE_COLS_PROD = ["hpc_exclude1", "hpc_exclude2"]

PANEL_HORMONES = [
    "cgrp_beta",
    "prokineticin_2",
    "cnp",
    "natriuretic_peptides_all",
    "vip",
    "follistatin",
    "adm",
    "bdnf",
    "cck_sulfated",
    "pacap",
]
HORMONE_LABELS = {
    "cgrp_beta": "cgrp_beta",
    "prokineticin_2": "prokineticin_2",
    "cnp": "cnp",
    "natriuretic_peptides_all": "NPs",
    "vip": "vip",
    "follistatin": "follistatin",
    "adm": "adm",
    "bdnf": "bdnf",
    "cck_sulfated": "cck_sulfated",
    "pacap": "pacap",
}

def setup() -> None:
    for d in [OUTDIR, OUTDIR / "tables", OUTDIR / "figures"]:
        d.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

def first_existing_column(columns: list[str], candidates: list[str]) -> str:
    for col in candidates:
        if col in columns:
            return col
    raise KeyError(f"None of these columns are present: {candidates}")

def hormone_annotation() -> pd.DataFrame:
    ann = h2c_data.load_hormone_producing_file().copy()
    cols = ["hormone_short", "hormone_display", "hormone_figures", "Tier", "hormone_type_broad", "hormone_type_fine"]
    ann = ann[[c for c in cols if c in ann.columns]].drop_duplicates("hormone_short")
    return ann

def load_merkel_hormone_subset(target_only: bool) -> ad.AnnData:
    backed = ad.read_h5ad(INPUT_H5AD, backed="r")
    tissue_col = first_existing_column(list(backed.obs.columns), TISSUE_CANDIDATES)
    hormone_genes = set(h2c_data.load_hormone_file()["Gene"].dropna().astype(str))
    genes = [g for g in backed.var_names.astype(str) if g in hormone_genes]
    if not genes:
        raise ValueError("No Hormone2cell genes overlap with adata.var_names.")

    obs = backed.obs
    keep = obs[CELLTYPE_COL].astype(str).eq(MERKEL_LABEL)
    if target_only:
        keep = keep & obs[tissue_col].astype(str).isin(TARGET_TISSUES)

    sub = backed[keep.to_numpy(), genes].to_memory()
    backed.file.close()
    if COUNTS_LAYER not in sub.layers:
        raise KeyError(f"Expected raw counts in layers['{COUNTS_LAYER}'].")

    counts = sub.layers[COUNTS_LAYER].copy()
    sub.layers.clear()
    sub.X = counts.tocsr() if sparse.issparse(counts) else sparse.csr_matrix(counts)
    sub.var_names_make_unique()

    sub.obs["Tissue"] = sub.obs[tissue_col].astype(str)
    sub.obs["Celltype"] = MERKEL_LABEL
    sub.uns["input_tissue_column"] = tissue_col
    if "suspension_type" in sub.obs.columns:
        susp = sub.obs["suspension_type"].astype(str).str.lower()
        sub.obs["suspension_h2c"] = np.where(susp.str.contains("nucleus|sn", regex=True), "nucleus", "cell")
    else:
        sub.obs["suspension_h2c"] = "cell"
    return sub

def metadata_summary(adata: ad.AnnData, stem: str) -> pd.DataFrame:
    obs = adata.obs.copy()
    donor_col = "donor_id" if "donor_id" in obs.columns else None
    sample_col = "sample_id_raw" if "sample_id_raw" in obs.columns else None
    grouped = obs.groupby("Tissue", observed=True)
    summary = grouped.size().reset_index(name="n_cells")
    if donor_col:
        summary = summary.merge(grouped[donor_col].nunique().reset_index(name="n_donors"), on="Tissue", how="left")
    if sample_col:
        summary = summary.merge(grouped[sample_col].nunique().reset_index(name="n_samples"), on="Tissue", how="left")
    summary = summary.sort_values("n_cells", ascending=False)
    summary.to_csv(OUTDIR / "tables" / f"{stem}_metadata_summary.csv", index=False)

    donor_cols = [c for c in ["Tissue", "donor_id", "sample_id_raw", "dataset_name", "suspension_type"] if c in obs.columns]
    if donor_cols:
        obs[donor_cols].drop_duplicates().sort_values(donor_cols).to_csv(
            OUTDIR / "tables" / f"{stem}_metadata_donor_sample_records.csv", index=False
        )
    return summary

def filter_min_cells(adata: ad.AnnData) -> ad.AnnData:
    counts = adata.obs.groupby("Tissue", observed=True).size()
    keep_tissues = counts[counts >= MIN_TISSUE_CELLS].index.astype(str)
    keep = adata.obs["Tissue"].astype(str).isin(keep_tissues).to_numpy()
    return adata[keep].copy()

def compute_average_expression(adata: ad.AnnData, stem: str) -> pd.DataFrame:
    adata = filter_min_cells(adata)
    ave = hormone2cell.compute_aveExp_by_category(
        adata,
        sc_sn_col="suspension_h2c",
        celltype_col="Celltype",
        tissue_col="Tissue",
    )
    ave.to_csv(OUTDIR / "tables" / f"{stem}_ave_expression.csv.gz", index=False)
    return ave

def run_producer_strength(ave: pd.DataFrame, stem: str, adjustment: bool = True) -> pd.DataFrame:
    ave_cell = ave.loc[ave["suspension_h2c"].astype(str).eq("cell")].copy()
    definition = h2c_data.load_hormone_producing_file()
    old_cwd = os.getcwd()
    os.chdir(OUTDIR / "tables")
    try:
        res = hormone2cell.hormone_strength(
            ave_all=ave_cell,
            geneset_definition=definition,
            celltype_column="Celltype_tissue",
            tissue_col="Tissue",
            adjustment=adjustment,
            assay="cell",
            include_cols=H2C_INCLUDE_COLS_PROD,
            exclude_cols=H2C_EXCLUDE_COLS_PROD,
            use_precomputed="cell",
            max_expression_file=f"{stem}_max_expression_producer.csv",
        )
    finally:
        os.chdir(old_cwd)

    parts = res["Celltype_tissue"].astype(str).str.split("____", n=1, expand=True)
    res["Tissue"] = parts[0]
    res["Celltype"] = parts[1] if parts.shape[1] > 1 else ""
    res = res.merge(hormone_annotation(), left_on="Hormone", right_on="hormone_short", how="left", suffixes=("", "_ann"))
    res["Strength"] = pd.to_numeric(res["Strength"], errors="coerce").fillna(0)
    res = res.sort_values(["Tissue", "Strength"], ascending=[True, False])
    res.to_csv(OUTDIR / "tables" / f"{stem}_producer_strength_{'adjusted' if adjustment else 'unadjusted'}.csv", index=False)
    return res

def strength_matrix(prod: pd.DataFrame, hormones: list[str], tissues: list[str]) -> pd.DataFrame:
    mat = prod.pivot_table(index="Tissue", columns="Hormone", values="Strength", aggfunc="max", fill_value=0)
    mat = mat.reindex(index=tissues, columns=hormones, fill_value=0)
    return mat

def plot_hormone_heatmap(prod: pd.DataFrame) -> pd.DataFrame:
    mat = strength_matrix(prod, PANEL_HORMONES, TARGET_TISSUES)
    mat.to_csv(OUTDIR / "tables" / "merkel_hard_palate_gingiva_hormone_matrix.csv")

    cmap = LinearSegmentedColormap.from_list("h2c_pink", ["#FFFFFF", "#E7CFCD", "#B27B78"])
    fig, ax = plt.subplots(figsize=(4.6, 2.45))
    sns.heatmap(
        mat,
        ax=ax,
        cmap=cmap,
        vmin=0,
        vmax=max(6, float(mat.to_numpy().max()) if mat.size else 6),
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"label": "Strength", "shrink": 0.55, "ticks": [0, 2, 4, 6]},
    )
    ax.set_title("Hormone production in Merkel cells", pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([HORMONE_LABELS.get(x.get_text(), x.get_text()) for x in ax.get_xticklabels()], rotation=90)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(OUTDIR / "figures" / "merkel_hard_palate_gingiva_hormone2cell.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "figures" / "merkel_hard_palate_gingiva_hormone2cell.png", dpi=450, bbox_inches="tight")
    plt.close(fig)
    return mat

def plot_top_target_heatmap(prod: pd.DataFrame) -> pd.DataFrame:
    target = prod.loc[prod["Tissue"].isin(TARGET_TISSUES)].copy()
    hormone_order = (
        target.groupby("Hormone", observed=True)["Strength"]
        .max()
        .sort_values(ascending=False)
        .head(30)
        .index.tolist()
    )
    mat = strength_matrix(target, hormone_order, TARGET_TISSUES)
    mat = mat.loc[:, mat.max(axis=0).sort_values(ascending=False).index]
    mat.to_csv(OUTDIR / "tables" / "merkel_hard_palate_gingiva_top_hormone_matrix.csv")

    fig_w = max(6.4, 0.28 * mat.shape[1] + 1.7)
    fig, ax = plt.subplots(figsize=(fig_w, 2.35))
    sns.heatmap(mat, ax=ax, cmap="mako_r", linewidths=0.7, linecolor="white", cbar_kws={"label": "Strength", "shrink": 0.58})
    ax.set_title("Top Hormone2cell producer scores in Merkel cells", pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([HORMONE_LABELS.get(x.get_text(), x.get_text()) for x in ax.get_xticklabels()], rotation=90)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(OUTDIR / "figures" / "merkel_hard_palate_gingiva_top_producer_scores.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "figures" / "merkel_hard_palate_gingiva_top_producer_scores.png", dpi=450, bbox_inches="tight")
    plt.close(fig)
    return mat

def plot_all_tissue_overview(prod: pd.DataFrame) -> None:
    hormone_order = (
        prod.groupby("Hormone", observed=True)["Strength"]
        .max()
        .sort_values(ascending=False)
        .head(35)
        .index.tolist()
    )
    if not hormone_order:
        return
    tissues = prod.groupby("Tissue", observed=True)["Strength"].max().sort_values(ascending=False).index.tolist()
    mat = strength_matrix(prod, hormone_order, tissues)
    mat = mat.loc[mat.max(axis=1).sort_values(ascending=False).index, mat.max(axis=0).sort_values(ascending=False).index]
    mat.to_csv(OUTDIR / "tables" / "merkel_all_tissues_top_hormone_matrix.csv")
    fig, ax = plt.subplots(figsize=(max(7.0, 0.28 * mat.shape[1] + 2.0), max(3.2, 0.35 * mat.shape[0] + 1.2)))
    sns.heatmap(mat, ax=ax, cmap="mako_r", linewidths=0.45, linecolor="white", cbar_kws={"label": "Strength", "shrink": 0.68})
    ax.set_title("Hormone2cell producer scores in Merkel cells across available tissues", pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([HORMONE_LABELS.get(x.get_text(), x.get_text()) for x in ax.get_xticklabels()], rotation=90)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(OUTDIR / "figures" / "merkel_all_tissues_top_producer_scores.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "figures" / "merkel_all_tissues_top_producer_scores.png", dpi=450, bbox_inches="tight")
    plt.close(fig)

def producer_gene_support(ave: pd.DataFrame, prod: pd.DataFrame, hormones: list[str], stem: str) -> pd.DataFrame:
    definition = h2c_data.load_hormone_producing_file()
    rows = []
    for hormone in hormones:
        sub = definition.loc[definition["hormone_short"].eq(hormone)]
        genes = []
        for col in H2C_INCLUDE_COLS_PROD:
            if col in sub.columns:
                genes.extend(sub[col].dropna().astype(str).tolist())
        for gene in sorted(set(genes)):
            rows.append({"Hormone": hormone, "Gene": gene})
    gene_df = pd.DataFrame(rows).drop_duplicates()
    if gene_df.empty:
        return gene_df
    expr = ave.loc[ave["Tissue"].isin(TARGET_TISSUES)].merge(gene_df, on="Gene", how="inner")
    display = prod.drop_duplicates("Hormone").set_index("Hormone")["hormone_display"].to_dict()
    expr["hormone_display"] = expr["Hormone"].map(display).fillna(expr["Hormone"])
    expr.to_csv(OUTDIR / "tables" / f"{stem}_producer_gene_expression_support.csv", index=False)
    return expr

def write_delta_table(mat: pd.DataFrame, prod: pd.DataFrame) -> pd.DataFrame:
    delta = mat.T.reset_index().rename(columns={"index": "Hormone"})
    for tissue in TARGET_TISSUES:
        if tissue not in delta.columns:
            delta[tissue] = 0.0
    delta["hard_palate_minus_gingival"] = delta["Hard Palate"] - delta["Gingival Mucosa"]
    annot = prod.drop_duplicates("Hormone")[["Hormone", "hormone_display", "hormone_figures", "Tier"]]
    delta = delta.merge(annot, on="Hormone", how="left")
    delta = delta.sort_values(["hard_palate_minus_gingival", "Hard Palate"], ascending=False)
    delta.to_csv(OUTDIR / "tables" / "merkel_hard_palate_vs_gingiva_delta.csv", index=False)
    return delta

def main() -> None:
    setup()

    target = load_merkel_hormone_subset(target_only=True)
    all_merkel = load_merkel_hormone_subset(target_only=False)
    target_meta = metadata_summary(target, "target_hard_palate_gingiva_merkel")
    all_meta = metadata_summary(all_merkel, "all_tissue_merkel")

    target_ave = compute_average_expression(target, "target_hard_palate_gingiva_merkel")
    target_prod_adj = run_producer_strength(target_ave, "target_hard_palate_gingiva_merkel", adjustment=True)
    target_prod_unadj = run_producer_strength(target_ave, "target_hard_palate_gingiva_merkel", adjustment=False)

    all_ave = compute_average_expression(all_merkel, "all_tissue_merkel")
    all_prod_adj = run_producer_strength(all_ave, "all_tissue_merkel", adjustment=True)

    hormone_mat = plot_hormone_heatmap(target_prod_adj)
    top_mat = plot_top_target_heatmap(target_prod_adj)
    plot_all_tissue_overview(all_prod_adj)
    delta = write_delta_table(hormone_mat, target_prod_adj)
    producer_gene_support(target_ave, target_prod_adj, top_mat.columns.tolist(), "target_hard_palate_gingiva_merkel_top")

    summary = {
        "input_h5ad": str(INPUT_H5AD),
        "celltype_col": CELLTYPE_COL,
        "merkel_label": MERKEL_LABEL,
        "input_tissue_column_used": target.uns.get("input_tissue_column", "unknown"),
        "hormone2cell_tissue_column": "Tissue",
        "target_tissues": TARGET_TISSUES,
        "target_metadata": target_meta.to_dict(orient="records"),
        "all_tissue_metadata": all_meta.to_dict(orient="records"),
        "n_target_adjusted_producer_hits": int(target_prod_adj.shape[0]),
        "n_target_unadjusted_producer_hits": int(target_prod_unadj.shape[0]),
        "n_all_tissue_adjusted_producer_hits": int(all_prod_adj.shape[0]),
        "top_hard_palate_enriched_hormones": delta.head(10).to_dict(orient="records"),
        "output_dir": str(OUTDIR),
    }
    (OUTDIR / "tables" / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
