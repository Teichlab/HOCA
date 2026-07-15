#!/usr/bin/env python3
"""Summarize prominent level3 abundance shifts.

Inputs are the tissue-matched abundance outputs generated in
disease_abundance. The main ranking uses the
equal-contrast weighted signed mean delta_pp, while auxiliary tables retain
mean absolute and maximum absolute disease-level changes.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

BASE = Path(f"{HOCA_DATA}/disease_abundance")
RESULTS = BASE / "results"
FIGURES = BASE / "figures"

SUMMARY = RESULTS / "celltype_level3_all_disease_tissue_matched_summary_equal_contrast_weight.tsv"
EFFECTS = RESULTS / "celltype_level3_all_disease_tissue_matched_contrast_effects.tsv"

OUT_PREFIX = "level3_tissueMatched_deltaPP_prominent"

TOP_N_DIRECTION = 12
TOP_N_DISEASE_CELL = 80

DISEASE_ORDER = [
    "OSCC",
    "Leukoplakia",
    "OLP",
    "OSF",
    "Pemphigoid",
    "Pemphigus",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
    "OPSCC",
    "Tonsillitis",
    "Sjogren's Disease",
    "Sicca",
    "Chronic Sialadenitis",
    "Pleomorphic Adenoma",
    "ACC",
    "Caries",
    "Pulpitis",
]

DISEASE_COLORS = [
    "#4E79A7",
    "#F28E2B",
    "#59A14F",
    "#E15759",
    "#76B7B2",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
    "#BAB0AC",
    "#86BCB6",
    "#1F77B4",
    "#FF7F0E",
    "#2CA02C",
    "#D62728",
    "#9467BD",
    "#8C564B",
    "#E377C2",
    "#7F7F7F",
]

UP_COLOR = "#B55A3C"
DOWN_COLOR = "#356AA0"

def setup() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.8,
        }
    )

def clean_cell_label(x: str) -> str:
    return (
        str(x)
        .replace("Capillary endo", "Cap. endo")
        .replace("Lymphatic endo", "Lymph. endo")
        .replace("Arterial endo", "Art. endo")
        .replace("Stromal fib", "Stromal fibroblast")
        .replace("Myoepithelial", "Myoepi")
        .replace("Suprabasal epi", "Suprabasal epith.")
        .replace("Junctional epi", "Junctional epith.")
        .replace("Specialized epi", "Specialized epith.")
    )

def sig_class(fdr: float, pvalue: float) -> str:
    if np.isfinite(fdr) and fdr < 0.05:
        return "FDR < 0.05"
    if np.isfinite(pvalue) and pvalue < 0.05:
        return "P < 0.05"
    return "ns"

def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(SUMMARY, sep="\t")
    effects = pd.read_csv(EFFECTS, sep="\t")

    summary = summary[
        ~summary["celltype"].str.contains(
            r"tumou?r|malignan|carcinoma|neoplastic|LowQ", case=False, regex=True, na=False
        )
    ].copy()
    effects = effects[
        ~effects["celltype"].str.contains(
            r"tumou?r|malignan|carcinoma|neoplastic|LowQ", case=False, regex=True, na=False
        )
    ].copy()

    summary["rank_signed_abs"] = summary["abs_mean_delta_pp"].rank(ascending=False, method="min").astype(int)
    summary["rank_mean_abs"] = summary["mean_abs_delta_pp"].rank(ascending=False, method="min").astype(int)
    summary["rank_max_abs"] = summary["max_abs_delta_pp"].rank(ascending=False, method="min").astype(int)
    summary = summary.sort_values(["rank_signed_abs", "celltype"])

    agg = (
        effects.groupby(["display_label", "panel", "celltype"], observed=True)
        .agg(
            disease_mean_pct=("disease_mean_pct", "mean"),
            healthy_mean_pct=("healthy_mean_pct", "mean"),
            delta_pp=("delta_pp", "mean"),
            abs_delta_pp=("abs_delta_pp", "mean"),
            log2fc_prop=("log2fc_prop", "mean"),
            min_pvalue=("welch_pvalue", "min"),
            min_fdr=("welch_fdr_bh", "min"),
            n_site_contrasts=("contrast_disease_label", "nunique"),
            disease_contrasts=("contrast_disease_label", lambda x: ";".join(dict.fromkeys(map(str, x)))),
        )
        .reset_index()
    )
    agg["sig_class"] = [sig_class(f, p) for f, p in zip(agg["min_fdr"], agg["min_pvalue"])]
    agg["direction"] = np.where(agg["delta_pp"].ge(0), "Increased", "Decreased")
    agg["rank_abs_delta_pp"] = agg["abs_delta_pp"].rank(ascending=False, method="min").astype(int)
    top_pairs = agg.sort_values(["abs_delta_pp", "display_label", "celltype"], ascending=[False, True, True]).head(
        TOP_N_DISEASE_CELL
    )

    up = summary[summary["mean_delta_pp"].gt(0)].nlargest(TOP_N_DIRECTION, "mean_delta_pp")
    down = summary[summary["mean_delta_pp"].lt(0)].nsmallest(TOP_N_DIRECTION, "mean_delta_pp")
    selected = pd.concat([up, down], ignore_index=True)

    summary.to_csv(RESULTS / f"{OUT_PREFIX}_summary_ranked.tsv", sep="\t", index=False)
    top_pairs.to_csv(RESULTS / f"{OUT_PREFIX}_top_disease_cell_pairs.tsv", sep="\t", index=False)
    selected.to_csv(RESULTS / f"{OUT_PREFIX}_selected_top{TOP_N_DIRECTION}up{TOP_N_DIRECTION}down.tsv", sep="\t", index=False)
    return summary, agg, selected

def plot_lollipop(selected: pd.DataFrame, agg: pd.DataFrame) -> None:
    plot_cells = selected.copy()
    plot_cells["direction_facet"] = np.where(plot_cells["mean_delta_pp"].ge(0), "Increased", "Decreased")
    plot_cells = plot_cells.sort_values(["direction_facet", "mean_delta_pp"], ascending=[True, True]).reset_index(
        drop=True
    )
    y_labels = [clean_cell_label(x) for x in plot_cells["celltype"]]
    y_pos = np.arange(len(plot_cells))
    y_map = dict(zip(plot_cells["celltype"], y_pos))

    disease_levels = [d for d in DISEASE_ORDER if d in set(agg["display_label"])]
    disease_levels.extend([d for d in agg["display_label"].dropna().unique() if d not in disease_levels])
    disease_color = {d: DISEASE_COLORS[i % len(DISEASE_COLORS)] for i, d in enumerate(disease_levels)}

    dot = agg[agg["celltype"].isin(plot_cells["celltype"])].copy()
    dot["y"] = dot["celltype"].map(y_map)
    dot = dot[dot["delta_pp"].abs() >= 0.25].copy()

    xmax = max(abs(plot_cells["mean_delta_pp"]).max(), dot["delta_pp"].abs().max() if len(dot) else 0)
    xlim = (-xmax * 1.16, xmax * 1.16)

    fig_h = max(5.4, 0.31 * len(plot_cells) + 1.25)
    fig, ax = plt.subplots(figsize=(7.4, fig_h))

    ax.axvline(0, color="#606060", lw=0.75, zorder=0)
    for i, row in plot_cells.iterrows():
        color = UP_COLOR if row["mean_delta_pp"] > 0 else DOWN_COLOR
        ax.hlines(i, 0, row["mean_delta_pp"], color=color, lw=2.25, alpha=0.82, zorder=2)
        ax.scatter(row["mean_delta_pp"], i, s=75, color=color, edgecolor="#222222", lw=0.7, zorder=4)

    for _, row in dot.iterrows():
        edge = "black" if row["sig_class"] == "FDR < 0.05" else ("#666666" if row["sig_class"] == "P < 0.05" else "white")
        size = 30 if row["sig_class"] == "FDR < 0.05" else (24 if row["sig_class"] == "P < 0.05" else 17)
        ax.scatter(
            row["delta_pp"],
            row["y"],
            s=size,
            color=disease_color.get(row["display_label"], "#777777"),
            edgecolor=edge,
            lw=0.45,
            alpha=0.90,
            zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.5)
    for tick, row in zip(ax.get_yticklabels(), plot_cells.itertuples(index=False)):
        tick.set_color(UP_COLOR if row.mean_delta_pp > 0 else DOWN_COLOR)
        tick.set_fontweight("bold")

    ax.set_xlim(*xlim)
    ax.set_xlabel("Level3 abundance change vs tissue-matched healthy (delta percentage points)", fontsize=9)
    ax.set_title("Level3 abundance shifts", loc="left", fontsize=10.5, weight="bold")
    ax.grid(axis="x", color="#E5E5E5", lw=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)

    disease_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=disease_color[d],
            markeredgecolor="#333333",
            markersize=4.6,
            label=d,
        )
        for d in disease_levels
    ]
    sig_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="black", markersize=4.8, label="FDR < 0.05"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#666666", markersize=4.4, label="P < 0.05"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#BBBBBB", markeredgecolor="white", markersize=4.0, label="ns"),
    ]
    leg1 = ax.legend(
        handles=disease_handles,
        title="Disease",
        frameon=False,
        fontsize=6.4,
        title_fontsize=7,
        loc="center left",
        bbox_to_anchor=(1.01, 0.55),
        borderaxespad=0,
        handletextpad=0.35,
        labelspacing=0.25,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=sig_handles,
        title="Significance",
        frameon=False,
        fontsize=6.4,
        title_fontsize=7,
        loc="lower left",
        bbox_to_anchor=(1.01, 0.02),
        borderaxespad=0,
        handletextpad=0.35,
        labelspacing=0.35,
    )

    fig.savefig(FIGURES / f"{OUT_PREFIX}_lollipop.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{OUT_PREFIX}_lollipop.png", dpi=420, bbox_inches="tight")
    plt.close(fig)

def write_markdown(summary: pd.DataFrame) -> None:
    top = summary.sort_values("rank_signed_abs").head(20).copy()
    top["mean_delta_pp"] = top["mean_delta_pp"].round(3)
    top["mean_abs_delta_pp"] = top["mean_abs_delta_pp"].round(3)
    top["max_abs_delta_pp"] = top["max_abs_delta_pp"].round(3)
    cols = [
        "celltype",
        "direction",
        "mean_delta_pp",
        "mean_abs_delta_pp",
        "max_abs_delta_pp",
        "n_increased_contrasts",
        "n_decreased_contrasts",
        "top_disease_contributors",
        "top_panel_contributors",
    ]
    def df_to_md(df: pd.DataFrame) -> str:
        table = df.fillna("").astype(str)
        header = "| " + " | ".join(table.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(table.columns)) + " |"
        rows = ["| " + " | ".join(row) + " |" for row in table.to_numpy()]
        return "\n".join([header, sep, *rows])

    md = [
        "# Level3 abundance shifts",
        "",
        "Metric: disease mean percentage minus tissue-matched healthy mean percentage (delta_pp), then equal-weighted across disease contrasts. OSCC/OPSCC site-specific contrasts are averaged into their display disease labels downstream.",
        "",
        "The signed mean ranking highlights coherent shifts across diseases. The mean_abs_delta_pp and max_abs_delta_pp columns flag cell types with strong disease-specific changes even when the signed mean is partly cancelled by opposite directions across diseases.",
        "",
        df_to_md(top[cols]),
        "",
    ]
    (RESULTS / f"{OUT_PREFIX}_summary.md").write_text("\n".join(md))

def main() -> None:
    setup()
    summary, agg, selected = build_tables()
    plot_lollipop(selected, agg)
    write_markdown(summary)
    print(FIGURES / f"{OUT_PREFIX}_lollipop.pdf")
    print(RESULTS / f"{OUT_PREFIX}_summary_ranked.tsv")
    print(RESULTS / f"{OUT_PREFIX}_top_disease_cell_pairs.tsv")

if __name__ == "__main__":
    main()
