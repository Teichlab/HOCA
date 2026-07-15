#!/usr/bin/env python

"""Plot DEFB1 expression in single-cell salivary gland epithelium.

Input is the HOCA gland epithelium re-integrated healthy reference. The output
focuses on salivary gland tissues only and uses the available UMAP and
annotation columns already stored in the h5ad.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
import textwrap

import anndata as ad
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse

BASE = Path(
    f"{HOCA_DATA}/scDRS/"
    "analyses/figure5_gwas_integration"
)
H5AD = Path(
    f"{HOCA_DATA}/h5ad/healthy_subset/"
    "Healthy_gland_epithelium_well_annotated_clean.h5ad"
)
OUT = BASE / "downstream_gene_analysis/DFSS_locus_eqtl"
FIG = OUT / "figures"
TAB = OUT / "tables"

SOURCE_TAG = "annotated"
SALIVARY_TISSUES = ["Labial Minor Salivary Gland", "Submandibular Gland", "Parotid Gland"]
GENES = [
    "DEFB1",
    "KRT19",
    "KRT14",
    "FOXI1",
    "AQP5",
    "MUC7",
    "ACTA2",
    "CA12",
]
C3_COL = "celltype_level3"
C4_COL = "celltype_level4"
DETAILED_COL = "celltype_state"
LINEAGE_COL = "celltype_lineage"

def to_dense(x):
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)

def clean_label(x) -> str:
    text = str(x).strip()
    if pd.isna(x) or text.lower() in {"", "nan", "na", "none"}:
        return "Unassigned"
    return text

def extract_data() -> pd.DataFrame:
    if not H5AD.exists():
        raise FileNotFoundError(H5AD)
    a = ad.read_h5ad(H5AD, backed="r")
    missing = [g for g in GENES if g not in a.var_names]
    genes = [g for g in GENES if g in a.var_names]
    if "DEFB1" not in genes:
        raise ValueError("DEFB1 is not present in the selected h5ad")
    if missing:
        print(f"[WARN] Missing genes skipped: {missing}")

    obs = a.obs.copy()
    mask = obs["tissue"].astype(str).isin(SALIVARY_TISSUES)
    mask &= obs["disease"].astype(str).str.lower().eq("normal")
    if "sampled_site_condition" in obs:
        mask &= obs["sampled_site_condition"].astype(str).str.lower().eq("healthy")
    if C3_COL in obs:
        mask &= ~obs[C3_COL].astype(str).str.lower().isin(["nan", "unassigned"])
    mask = mask.to_numpy()

    coords = np.asarray(a.obsm["X_umap"])[mask, :]
    sub = a[mask, genes]
    layer = "lognorm" if "lognorm" in a.layers else None
    matrix = to_dense(sub.layers[layer] if layer else sub.X).astype(float)

    meta_cols = [
        "tissue",
        "disease",
        "donor_id",
        "study_donor_id",
        "sample_id_raw",
        C3_COL,
        C4_COL,
        DETAILED_COL,
        LINEAGE_COL,
        "cluster_leiden_res0.2_label",
    ]
    meta_cols = [c for c in meta_cols if c in obs.columns]
    out = obs.loc[mask, meta_cols].copy()
    out["cell_id"] = obs.index[mask].astype(str)
    out["UMAP1"] = coords[:, 0]
    out["UMAP2"] = coords[:, 1]
    for col in [C3_COL, C4_COL, DETAILED_COL, LINEAGE_COL]:
        if col in out:
            out[col] = out[col].map(clean_label)
    for idx, gene in enumerate(genes):
        out[f"{gene}_expr"] = matrix[:, idx]
        out[f"{gene}_detected"] = matrix[:, idx] > 0
    return out

def summarize_expression(df: pd.DataFrame, annotation: str, min_cells: int = 30) -> pd.DataFrame:
    expr_cols = [c for c in df.columns if c.endswith("_expr")]
    rows = []
    for gene_expr in expr_cols:
        gene = gene_expr.removesuffix("_expr")
        det_col = f"{gene}_detected"
        sub = (
            df.groupby(annotation, dropna=False)
            .agg(
                n_cells=(gene_expr, "size"),
                mean_expr=(gene_expr, "mean"),
                median_expr=(gene_expr, "median"),
                pct_detected=(det_col, lambda x: 100 * float(np.mean(x))),
                n_donors=("donor_id", "nunique"),
            )
            .reset_index()
            .rename(columns={annotation: "annotation"})
        )
        sub["gene"] = gene
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    out = out[out["n_cells"] >= min_cells].copy()
    return out

def order_by_defb1(summary: pd.DataFrame) -> list[str]:
    d = summary[summary["gene"] == "DEFB1"].copy()
    drop = {"Unassigned", "Low quality", "LowQ", "Doub"}
    d = d[~d["annotation"].isin(drop)].copy()
    d = d.sort_values(["mean_expr", "pct_detected"], ascending=False)
    return d["annotation"].tolist()

def plot_dotplot(summary: pd.DataFrame, annotation_name: str, outfile_prefix: str, max_groups: int = 26) -> None:
    order = order_by_defb1(summary)[:max_groups]
    genes = [g for g in GENES if g in set(summary["gene"])]
    data = summary[summary["annotation"].isin(order)].copy()
    data["annotation"] = pd.Categorical(data["annotation"], categories=order[::-1], ordered=True)
    data["gene"] = pd.Categorical(data["gene"], categories=genes, ordered=True)
    data = data.sort_values(["annotation", "gene"])

    fig_h = max(4.5, 0.28 * len(order) + 1.3)
    fig_w = max(5.8, 0.36 * len(genes) + 3.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=260)
    sc = ax.scatter(
        data["gene"].cat.codes,
        data["annotation"].cat.codes,
        s=np.clip(data["pct_detected"], 0, 100) * 2.0 + 8,
        c=data["mean_expr"],
        cmap="YlOrRd",
        edgecolors="#333333",
        linewidths=0.22,
    )
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=40, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order[::-1])
    ax.set_xlabel("")
    ax.set_ylabel(annotation_name)
    ax.set_title(f"Single-cell salivary gland epithelium: DEFB1 and marker expression by {annotation_name}", fontsize=9)
    ax.grid(axis="x", color="#e6e6e6", lw=0.45)
    ax.tick_params(labelsize=7)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.040, pad=0.018)
    cbar.set_label("Mean log-normalized expression", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    for pct in [10, 30, 60]:
        ax.scatter([], [], s=pct * 2.0 + 8, c="white", edgecolors="#333333", linewidths=0.22, label=f"{pct}%")
    ax.legend(title="Detected cells", frameon=False, fontsize=6.5, title_fontsize=6.5, loc="lower right")
    sns.despine(ax=ax, left=False, bottom=False)
    fig.tight_layout()
    fig.savefig(FIG / f"{outfile_prefix}.pdf")
    fig.savefig(FIG / f"{outfile_prefix}.png", dpi=300)
    plt.close(fig)

def _format_ondata_label(label: str) -> str:
    return textwrap.fill(str(label), width=18)

def _prepare_umap_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, tuple[float, float, float]]]:
    rng = np.random.default_rng(13)
    plot_df = df.copy()
    plot_df = plot_df.iloc[rng.permutation(len(plot_df))].copy()

    c4_counts = plot_df[DETAILED_COL].value_counts()
    top_c4 = c4_counts[c4_counts >= 150].index.tolist()
    top_c4 = [x for x in top_c4 if x != "Unassigned"]
    palette = sns.color_palette("tab20", n_colors=max(20, len(top_c4)))
    color_map = {lab: palette[i % len(palette)] for i, lab in enumerate(top_c4)}
    plot_df["plot_c4"] = np.where(plot_df[DETAILED_COL].isin(top_c4), plot_df[DETAILED_COL], "Other/rare")
    color_map["Other/rare"] = (0.78, 0.78, 0.78)
    return plot_df, top_c4, color_map

def _repelled_label_positions(
    ax,
    plot_df: pd.DataFrame,
    labels: list[str],
    max_labels: int = 16,
) -> list[dict[str, float | str]]:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xr = x1 - x0
    yr = y1 - y0

    items: list[dict[str, float | str]] = []
    for lab in labels[:max_labels]:
        sub = plot_df[plot_df["plot_c4"] == lab]
        if sub.empty:
            continue
        x = float(np.nanmedian(sub["UMAP1"]))
        y = float(np.nanmedian(sub["UMAP2"]))
        label_text = _format_ondata_label(lab)
        longest = max(len(line) for line in label_text.split("\n"))
        items.append(
            {
                "label": lab,
                "text": label_text,
                "anchor_x": x,
                "anchor_y": y,
                "x": x,
                "y": y,
                "w": max(0.105 * xr, 0.0105 * xr * longest),
                "h": max(0.065 * yr, 0.042 * yr * len(label_text.split("\n"))),
            }
        )

    for _ in range(240):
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
                if abs(dx) < 1e-9:
                    dx = 1e-9
                if abs(dy) < 1e-9:
                    dy = 1e-9
                sx = np.sign(dx) * overlap_x * 0.11
                sy = np.sign(dy) * overlap_y * 0.11
                a["x"] = float(a["x"]) + sx
                b["x"] = float(b["x"]) - sx
                a["y"] = float(a["y"]) + sy
                b["y"] = float(b["y"]) - sy
                moved = True

        for item in items:
            item["x"] = float(item["x"]) * 0.985 + float(item["anchor_x"]) * 0.015
            item["y"] = float(item["y"]) * 0.985 + float(item["anchor_y"]) * 0.015
            item["x"] = min(max(float(item["x"]), x0 + 0.035 * xr), x1 - 0.035 * xr)
            item["y"] = min(max(float(item["y"]), y0 + 0.035 * yr), y1 - 0.035 * yr)
        if not moved:
            break

    return items

def _finish_umap_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_visible(False)

def plot_umap(df: pd.DataFrame) -> None:
    plot_df, top_c4, color_map = _prepare_umap_dataframe(df)

    expr = plot_df["DEFB1_expr"].to_numpy()
    vmax = max(float(np.nanpercentile(expr, 99.5)), 0.5)
    detected = plot_df["DEFB1_expr"] > 0
    high = plot_df["DEFB1_expr"] >= np.nanquantile(plot_df["DEFB1_expr"], 0.90)

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=300)
    colors = plot_df["plot_c4"].map(color_map)
    ax.scatter(plot_df["UMAP1"], plot_df["UMAP2"], c=list(colors), s=2.2, linewidths=0, alpha=0.76)
    ax.set_title("Gland epithelial subtypes", fontsize=12)
    _finish_umap_axis(ax)
    label_items = _repelled_label_positions(ax, plot_df, top_c4, max_labels=16)
    for item in label_items:
        if abs(float(item["x"]) - float(item["anchor_x"])) > 0.18 or abs(float(item["y"]) - float(item["anchor_y"])) > 0.18:
            ax.plot(
                [float(item["anchor_x"]), float(item["x"])],
                [float(item["anchor_y"]), float(item["y"])],
                color="#444444",
                lw=0.35,
                alpha=0.55,
                zorder=5,
            )
        txt = ax.text(
            float(item["x"]),
            float(item["y"]),
            str(item["text"]),
            fontsize=6.6,
            weight="bold",
            color="#1f1f1f",
            ha="center",
            va="center",
            zorder=6,
        )
        txt.set_path_effects([path_effects.withStroke(linewidth=2.2, foreground="white", alpha=0.88)])
    fig.tight_layout()
    fig.savefig(FIG / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_umap_subtypes.pdf")
    fig.savefig(FIG / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_umap_subtypes.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=300)
    sc = ax.scatter(
        plot_df["UMAP1"],
        plot_df["UMAP2"],
        c=np.clip(plot_df["DEFB1_expr"], 0, vmax),
        cmap="Reds",
        s=2.1,
        linewidths=0,
        alpha=0.82,
        vmin=0,
        vmax=vmax,
    )
    ax.set_title("DEFB1 expression", fontsize=12)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.012)
    cb.set_label("log-normalized expression", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    _finish_umap_axis(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_umap_DEFB1_expression_square.pdf")
    fig.savefig(FIG / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_umap_DEFB1_expression_square.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=300)
    ax.scatter(plot_df.loc[~detected, "UMAP1"], plot_df.loc[~detected, "UMAP2"], c="#d0d0d0", s=1.8, linewidths=0, alpha=0.32)
    ax.scatter(plot_df.loc[detected, "UMAP1"], plot_df.loc[detected, "UMAP2"], c="#e48b77", s=2.2, linewidths=0, alpha=0.62, label="DEFB1 detected")
    ax.scatter(plot_df.loc[high, "UMAP1"], plot_df.loc[high, "UMAP2"], c="#9f1717", s=3.0, linewidths=0, alpha=0.9, label="Top 10% DEFB1")
    ax.set_title("DEFB1-positive cells", fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _finish_umap_axis(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_umap_DEFB1_highlight_square.pdf")
    fig.savefig(FIG / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_umap_DEFB1_highlight_square.png", dpi=300)
    plt.close(fig)

def plot_defb1_bar(summary: pd.DataFrame, outfile_prefix: str, title: str) -> None:
    d = summary[summary["gene"] == "DEFB1"].copy()
    d = d[d["annotation"].isin(order_by_defb1(summary))].copy()
    d = d.sort_values("mean_expr", ascending=False).head(22)
    fig, ax = plt.subplots(figsize=(4.4, max(3.2, 0.22 * len(d) + 1.0)), dpi=260)
    ax.barh(d["annotation"][::-1], d["mean_expr"][::-1], color="#b51d1a", height=0.72)
    ax.set_xlabel("Mean DEFB1 log-normalized expression")
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(FIG / f"{outfile_prefix}.pdf")
    fig.savefig(FIG / f"{outfile_prefix}.png", dpi=300)
    plt.close(fig)

def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="DejaVu Sans")

    df = extract_data()
    df.to_csv(TAB / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_expression.tsv.gz", sep="\t", index=False, compression="gzip")

    c3_summary = summarize_expression(df, C3_COL, min_cells=50)
    c4_summary = summarize_expression(df, C4_COL, min_cells=50)
    detailed_summary = summarize_expression(df, DETAILED_COL, min_cells=50)
    lineage_summary = summarize_expression(df, LINEAGE_COL, min_cells=50)
    c3_summary.to_csv(TAB / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_by_celltype_level3.tsv", sep="\t", index=False)
    c4_summary.to_csv(TAB / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_by_celltype_level4.tsv", sep="\t", index=False)
    detailed_summary.to_csv(TAB / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_by_celltype_state.tsv", sep="\t", index=False)
    lineage_summary.to_csv(TAB / f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_by_celltype_lineage.tsv", sep="\t", index=False)

    plot_umap(df)
    plot_dotplot(c3_summary, "Cell type level 3", f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_dotplot_celltype_level3", max_groups=18)
    plot_dotplot(c4_summary, "Cell type level 4", f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_dotplot_celltype_level4", max_groups=24)
    plot_dotplot(detailed_summary, "Annotated r2 subtype", f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_dotplot_celltype_state", max_groups=22)
    plot_dotplot(lineage_summary, "Annotated r1 subtype", f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_dotplot_celltype_lineage", max_groups=22)
    plot_defb1_bar(c3_summary, f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_DEFB1_bar_celltype_level3", "DEFB1 by Cell type level 3")
    plot_defb1_bar(c4_summary, f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_DEFB1_bar_celltype_level4", "DEFB1 by Cell type level 4")
    plot_defb1_bar(detailed_summary, f"defb1_singlecell_salivary_epithelium_{SOURCE_TAG}_DEFB1_bar_celltype_state", "DEFB1 by Annotated r2")

    print("Cells used:", len(df))
    print("Tissues:", df["tissue"].value_counts().to_dict())
    print("Top DEFB1 celltype_level3:")
    print(c3_summary[c3_summary["gene"] == "DEFB1"].sort_values("mean_expr", ascending=False).head(12).to_string(index=False))
    print("Top DEFB1 celltype_level4:")
    print(c4_summary[c4_summary["gene"] == "DEFB1"].sort_values("mean_expr", ascending=False).head(12).to_string(index=False))
    print("Top DEFB1 celltype_state:")
    print(detailed_summary[detailed_summary["gene"] == "DEFB1"].sort_values("mean_expr", ascending=False).head(12).to_string(index=False))
    print("Wrote figures to", FIG)

if __name__ == "__main__":
    main()
