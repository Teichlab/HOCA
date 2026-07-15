#!/usr/bin/env python3
"""Top-10 Level3 abundance lollipop with broken x-axis.

Uses the tissue-matched Level3 abundance outputs and
keeps the ten cell types with the largest absolute equal-contrast weighted mean
delta_pp. Disease-specific points are shown alongside the across-disease mean.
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

SUMMARY = RESULTS / "level3_tissueMatched_deltaPP_prominent_summary_ranked.tsv"
EFFECTS = RESULTS / "celltype_level3_all_disease_tissue_matched_contrast_effects.tsv"

OUT_PREFIX = "level3_tissueMatched_deltaPP_top10_abs"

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

CELL_COLOR_CYCLE = [
    "#3B6EA8",
    "#A95C2D",
    "#4E8F44",
    "#B84D4B",
    "#7661A8",
    "#2E8C8C",
    "#8A6238",
    "#B65E9A",
    "#5F6D7A",
    "#9A7A12",
]
LEAD_EDGE_COLOR = "#7B3FB2"

def clean_cell_label(x: str) -> str:
    return (
        str(x)
        .replace("Venous endo", "Ven endo")
        .replace("Arterial endo", "Art endo")
    )

def sig_class(fdr: float, pvalue: float) -> str:
    if np.isfinite(fdr) and fdr < 0.05:
        return "FDR < 0.05"
    if np.isfinite(pvalue) and pvalue < 0.05:
        return "P < 0.05"
    return "ns"

def setup() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.85,
        }
    )

def add_break_marks(ax_left: plt.Axes, ax_right: plt.Axes) -> None:
    """Draw lower diagonal break marks between adjacent axes."""
    d = 0.013
    kwargs = dict(transform=ax_left.transAxes, color="#333333", clip_on=False, lw=0.9)
    ax_left.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    kwargs = dict(transform=ax_right.transAxes, color="#333333", clip_on=False, lw=0.9)
    ax_right.plot((-d, +d), (-d, +d), **kwargs)

def add_axis_arrows(ax_left: plt.Axes, ax_right: plt.Axes) -> None:
    """Add small outward arrows at both ends of the broken x-axis."""
    arrowprops = dict(arrowstyle="-|>", color="#333333", lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8.5)
    ax_left.annotate(
        "",
        xy=(-0.045, 0.0),
        xytext=(0.105, 0.0),
        xycoords=ax_left.transAxes,
        textcoords=ax_left.transAxes,
        arrowprops=arrowprops,
        clip_on=False,
    )
    ax_right.annotate(
        "",
        xy=(1.045, 0.0),
        xytext=(0.895, 0.0),
        xycoords=ax_right.transAxes,
        textcoords=ax_right.transAxes,
        arrowprops=arrowprops,
        clip_on=False,
    )

def plot() -> None:
    setup()

    summary = pd.read_csv(SUMMARY, sep="\t")
    effects = pd.read_csv(EFFECTS, sep="\t")

    summary = summary[
        ~summary["celltype"].str.contains(
            r"tumou?r|malignan|carcinoma|neoplastic|LowQ", case=False, regex=True, na=False
        )
    ].copy()

    selected = (
        summary.sort_values(["abs_mean_delta_pp", "celltype"], ascending=[False, True])
        .head(10)
        .reset_index(drop=True)
    )
    selected = selected.sort_values("mean_delta_pp", ascending=True).reset_index(drop=True)
    cell_color = {
        cell: CELL_COLOR_CYCLE[i % len(CELL_COLOR_CYCLE)]
        for i, cell in enumerate(selected["celltype"])
    }
    selected.to_csv(RESULTS / f"{OUT_PREFIX}_selected_cells.tsv", sep="\t", index=False)

    effects = effects[
        effects["celltype"].isin(selected["celltype"])
        & ~effects["celltype"].str.contains(
            r"tumou?r|malignan|carcinoma|neoplastic|LowQ", case=False, regex=True, na=False
        )
    ].copy()

    disease_dot = (
        effects.groupby(["display_label", "panel", "celltype"], observed=True)
        .agg(
            delta_pp=("delta_pp", "mean"),
            abs_delta_pp=("abs_delta_pp", "mean"),
            min_pvalue=("welch_pvalue", "min"),
            min_fdr=("welch_fdr_bh", "min"),
            n_site_contrasts=("contrast_disease_label", "nunique"),
        )
        .reset_index()
    )
    disease_dot["sig_class"] = [
        sig_class(f, p) for f, p in zip(disease_dot["min_fdr"], disease_dot["min_pvalue"])
    ]
    contributor_rows = []
    for row in selected.itertuples(index=False):
        contributors = [
            x.strip()
            for x in str(row.top_disease_contributors).split("/")
            if x.strip() and x.strip().lower() != "nan"
        ]
        for rank, disease in enumerate(contributors, start=1):
            contributor_rows.append(
                {
                    "celltype": row.celltype,
                    "display_label": disease,
                    "contributor_rank": rank,
                    "is_lead_contributor": rank == 1,
                }
            )
    contributor_df = pd.DataFrame(contributor_rows)
    if len(contributor_df):
        disease_dot = disease_dot.merge(
            contributor_df,
            on=["celltype", "display_label"],
            how="left",
        )
    else:
        disease_dot["contributor_rank"] = np.nan
        disease_dot["is_lead_contributor"] = False
    disease_dot["is_significant_contributor"] = disease_dot["contributor_rank"].notna()
    disease_dot["is_lead_contributor"] = disease_dot["is_lead_contributor"].eq(True)
    disease_dot["point_type"] = np.where(
        disease_dot["is_significant_contributor"],
        "Significant contributor",
        "Other disease",
    )
    disease_dot.to_csv(RESULTS / f"{OUT_PREFIX}_disease_cell_points.tsv", sep="\t", index=False)

    y_pos = np.arange(len(selected))
    y_map = dict(zip(selected["celltype"], y_pos))
    disease_dot["y"] = disease_dot["celltype"].map(y_map)

    disease_levels = [d for d in DISEASE_ORDER if d in set(disease_dot["display_label"])]
    disease_levels.extend([d for d in disease_dot["display_label"].dropna().unique() if d not in disease_levels])
    disease_color = {d: DISEASE_COLORS[i % len(DISEASE_COLORS)] for i, d in enumerate(disease_levels)}

    left_xlim = (-35.5, -27.0)
    center_xlim = (-22.0, 22.0)
    right_xlim = (29.0, 52.5)
    xlims = [left_xlim, center_xlim, right_xlim]

    fig, axes = plt.subplots(
        1,
        3,
        sharey=True,
        figsize=(7.0, 6.25),
        gridspec_kw={"width_ratios": [0.85, 4.35, 1.10], "wspace": 0.03},
    )
    ax_left, ax_mid, ax_right = axes

    for ax, xlim in zip(axes, xlims):
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.75, len(selected) - 0.25)
        ax.grid(axis="x", color="#E6E6E6", lw=0.55)
        ax.tick_params(axis="x", labelsize=8.5, length=3.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    ax_mid.axvline(0, color="#5A5A5A", lw=0.8, zorder=0)
    ax_mid.spines["left"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_mid.spines["right"].set_visible(False)
    ax_right.spines["left"].set_visible(False)

    for i, row in selected.iterrows():
        color = cell_color[row["celltype"]]
        ax_mid.hlines(i, 0, row["mean_delta_pp"], color=color, lw=2.6, alpha=0.90, zorder=2)
        ax_mid.scatter(
            row["mean_delta_pp"],
            i,
            s=104,
            marker="D",
            color=color,
            edgecolor="#222222",
            lw=0.75,
            alpha=0.62,
            zorder=4,
        )

    dot = disease_dot[disease_dot["abs_delta_pp"] >= 1.0].copy()
    for _, row in dot.iterrows():
        x = float(row["delta_pp"])
        target_ax = None
        for ax, (lo, hi) in zip(axes, xlims):
            if lo <= x <= hi:
                target_ax = ax
                break
        if target_ax is None:
            target_ax, (lo, hi) = min(
                zip(axes, xlims),
                key=lambda a: min(abs(x - a[1][0]), abs(x - a[1][1])),
            )
            x = min(max(x, lo), hi)
        is_sig_contrib = bool(row["is_significant_contributor"])
        is_lead = bool(row["is_lead_contributor"])
        size = 46 if is_sig_contrib else 22
        edge = LEAD_EDGE_COLOR if is_lead else ("#222222" if is_sig_contrib else "white")
        linewidth = 1.55 if is_lead else (0.62 if is_sig_contrib else 0.38)
        target_ax.scatter(
            x,
            row["y"],
            s=size,
            color=disease_color.get(row["display_label"], "#777777"),
            edgecolor=edge,
            lw=linewidth,
            alpha=0.92,
            zorder=5,
        )

    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels([clean_cell_label(x) for x in selected["celltype"]], fontsize=11.5)
    for tick, row in zip(ax_left.get_yticklabels(), selected.itertuples(index=False)):
        tick.set_color(cell_color[row.celltype])
        tick.set_fontweight("semibold")
    ax_mid.tick_params(axis="y", labelleft=False)
    ax_right.tick_params(axis="y", labelleft=False)

    ax_left.set_xticks([-35, -30])
    ax_mid.set_xticks([-20, -10, 0, 10, 20])
    ax_right.set_xticks([35, 50])

    add_break_marks(ax_left, ax_mid)
    add_break_marks(ax_mid, ax_right)
    add_axis_arrows(ax_left, ax_right)

    ax_mid.set_xlabel(
        "Delta abundance change",
        labelpad=2,
        fontsize=10.5,
    )

    disease_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=disease_color[d],
            markeredgecolor="#333333",
            markersize=5.9,
            label=d,
        )
        for d in disease_levels
    ]
    point_type_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#BDBDBD",
            markeredgecolor="white",
            markersize=5.2,
            label="Other disease",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#BDBDBD",
            markeredgecolor="#222222",
            markersize=7.4,
            label="Significant contributor",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#BDBDBD",
            markeredgecolor=LEAD_EDGE_COLOR,
            markeredgewidth=1.7,
            markersize=7.9,
            label="Lead contributor",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="#BDBDBD",
            markeredgecolor="#222222",
            alpha=0.62,
            markersize=8.5,
            label="Mean across diseases",
        ),
    ]

    leg1 = ax_right.legend(
        handles=disease_handles,
        title="Disease",
        frameon=False,
        fontsize=10.2,
        title_fontsize=11.0,
        loc="center left",
        bbox_to_anchor=(0.98, 0.56),
        borderaxespad=0,
        handletextpad=0.30,
        labelspacing=0.05,
        ncol=1,
    )
    ax_right.add_artist(leg1)
    ax_right.legend(
        handles=point_type_handles,
        title="Point type",
        frameon=False,
        fontsize=10.2,
        title_fontsize=11.0,
        loc="lower left",
        bbox_to_anchor=(0.98, 0.025),
        borderaxespad=0,
        handletextpad=0.28,
        labelspacing=0.10,
    )

    fig.subplots_adjust(left=0.205, right=0.705, bottom=0.105, top=0.985)

    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"{OUT_PREFIX}_lollipop.{ext}", dpi=450, transparent=True)
    plt.close(fig)

if __name__ == "__main__":
    plot()
