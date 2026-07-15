#!/usr/bin/env python3

"""GO BP enrichment dotplot for the TNFRSF11B+ C1 top-200 program (WNT and differentiation terms)."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "fibroblast_program_screen"
)
ORA = (
    PROJECT
    / "Healthy_clean_all_fibroblast_CD_NMF"
    / "tables"
    / "TNFRSF11B_C1_top200_detected_background_GO_BP_ORA.csv"
)
FIG3 = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "Figure3_fibroblast_panels"
)
OUT_FIG = FIG3 / "main_program"
OUT_TABLE = FIG3 / "source_tables"
OUT_STEM = "TNFRSF11B_C1_top200_GO_BP_dotplot"

TERMS = [
    "Negative Regulation Of Wnt Signaling Pathway",
    "Negative Regulation Of Canonical Wnt Signaling Pathway",
    "Non-Canonical Wnt Signaling Pathway",
    "Wnt Signaling Pathway",
    "Positive Regulation Of Cell Differentiation",
]

def wrap_label(label: str) -> str:
    return "\n".join(textwrap.wrap(label, width=45, break_long_words=False))

def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ORA)
    df = df[df["term_clean"].isin(TERMS)].copy()
    df["minus_log10_fdr"] = -np.log10(df["fdr"].clip(lower=np.finfo(float).tiny))
    df["feature"] = np.where(df["term_clean"].str.contains("Wnt", case=False), "WNT", "Differentiation")
    df = df.sort_values(["minus_log10_fdr", "enrichment_ratio"], ascending=[True, True])
    df["wrapped_term"] = df["term_clean"].map(wrap_label)
    df.to_csv(OUT_TABLE / f"{OUT_STEM}.csv", index=False)

    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )
    palette = {"WNT": "#2C7FB8", "Differentiation": "#666666"}

    fig, ax = plt.subplots(figsize=(5.35, 2.5))
    y = np.arange(len(df))
    for feature, sub in df.groupby("feature", sort=False):
        yy = [df.index.get_loc(i) for i in sub.index]
        ax.scatter(
            sub["minus_log10_fdr"],
            yy,
            s=32 + sub["overlap"] * 18,
            color=palette[feature],
            edgecolor="#222222",
            linewidth=0.35,
            alpha=0.95,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["wrapped_term"])
    ax.set_xlabel("-log10(FDR)")
    ax.set_ylabel("")
    ax.set_xlim(0, max(df["minus_log10_fdr"]) * 1.12)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.45, alpha=0.65)
    ax.axvline(-np.log10(0.05), color="#888888", linewidth=0.55, linestyle="--", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    size_handles = []
    size_labels = []
    for value in [5, 10, 13]:
        size_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markersize=np.sqrt(32 + value * 18) / 1.45,
                markerfacecolor="#D0D0D0",
                markeredgecolor="#222222",
                markeredgewidth=0.35,
            )
        )
        size_labels.append(str(value))
    ax.legend(
        size_handles,
        size_labels,
        title="Overlap genes",
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.03, 0.02),
        fontsize=7,
        title_fontsize=7,
    )

    fig.tight_layout()
    fig.savefig(OUT_FIG / f"{OUT_STEM}.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIG / f"{OUT_STEM}.png", dpi=350, bbox_inches="tight")
    plt.close(fig)

    print(OUT_FIG / f"{OUT_STEM}.pdf")
    print(df[["term_clean", "fdr", "minus_log10_fdr", "overlap", "enrichment_ratio", "overlap_genes"]].sort_values("fdr").to_string(index=False))

if __name__ == "__main__":
    main()
