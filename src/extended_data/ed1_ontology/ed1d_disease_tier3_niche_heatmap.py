#!/usr/bin/env python3

"""Plot expected and actually used tier3 niches for disease comparisons."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".mplconfig")))

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
EXPECTED_TSV = HERE / "disease_expected_tier3.tsv"
ACTUAL_TSV = HERE / "disease_actual_tier3.tsv"
OUT_PREFIX = HERE / "disease_tier3_expected_actual_niche_heatmap"
OUTPUT_DPI = 600

def main() -> None:
    expected = pd.read_csv(EXPECTED_TSV, sep="\t")
    actual = pd.read_csv(ACTUAL_TSV, sep="\t")

    expected_pairs = set(zip(expected["disease"], expected["tier_3"], strict=False))
    actual_pairs = set(zip(actual["disease"], actual["tier_3"], strict=False))

    disease_order = actual["disease"].drop_duplicates().tolist()
    tier3_order = sorted({tier3 for _, tier3 in expected_pairs | actual_pairs})

    status_rows = []
    plot_matrix = pd.DataFrame(0, index=tier3_order, columns=disease_order, dtype=int)
    for disease in disease_order:
        for tier3 in tier3_order:
            expected_flag = (disease, tier3) in expected_pairs
            actual_flag = (disease, tier3) in actual_pairs
            if expected_flag and actual_flag:
                status = "expected_and_actual"
                plot_value = 1
            elif expected_flag:
                status = "expected_only"
                plot_value = 1
            elif actual_flag:
                status = "actual_only"
                plot_value = 2
            else:
                status = "none"
                plot_value = 0
            plot_matrix.loc[tier3, disease] = plot_value
            status_rows.append(
                {
                    "disease": disease,
                    "tier3": tier3,
                    "expected": expected_flag,
                    "actual": actual_flag,
                    "status": status,
                }
            )

    status_df = pd.DataFrame(status_rows)
    status_df.to_csv(f"{OUT_PREFIX}_matrix_status.tsv", sep="\t", index=False)
    plot_matrix.to_csv(f"{OUT_PREFIX}_plot_values.tsv", sep="\t")

    sns.set_theme(style="white", font="DejaVu Sans", font_scale=1.35)
    fig_width = max(10, 0.48 * len(disease_order) + 2.8)
    fig_height = max(8, 0.48 * len(tier3_order) + 3.6)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    cmap = ListedColormap(["#eeeeee", "#b9d8f2", "#f7b267"])
    sns.heatmap(
        plot_matrix,
        ax=ax,
        cmap=cmap,
        vmin=0,
        vmax=2,
        cbar=False,
        linewidths=0.6,
        linecolor="#ffffff",
        square=True,
    )

    for y, tier3 in enumerate(plot_matrix.index):
        for x, disease in enumerate(plot_matrix.columns):
            expected_flag = (disease, tier3) in expected_pairs
            actual_flag = (disease, tier3) in actual_pairs
            if expected_flag and actual_flag:
                ax.text(
                    x + 0.5,
                    y + 0.5,
                    "●",
                    ha="center",
                    va="center",
                    color="#1b4f72",
                    fontsize=10,
                )
            elif actual_flag:
                ax.text(
                    x + 0.5,
                    y + 0.5,
                    "×",
                    ha="center",
                    va="center",
                    color="#8a3a00",
                    fontsize=11,
                    fontweight="bold",
                )

    ax.set_xlabel("Disease", fontsize=20)
    ax.set_ylabel("Tier3 niche", fontsize=20)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.tick_params(axis="y", labelright=True, labelleft=False, right=True, left=False)
    ax.set_title("Expected disease-tier3 niches with actually used references marked", fontsize=20, pad=18)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha="center", va="top", fontsize=16)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=16)

    legend_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#b9d8f2", markersize=10, label="Expected niche"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b4f72", markersize=6, label="Actually used and expected"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#f7b267", markersize=10, label="Actually used only"),
        Line2D([0], [0], marker="x", color="#8a3a00", markersize=7, label="Actually used only mark"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
        fontsize=15,
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{OUT_PREFIX}.pdf", dpi=OUTPUT_DPI, bbox_inches="tight", transparent=True)
    fig.savefig(f"{OUT_PREFIX}.png", dpi=OUTPUT_DPI, bbox_inches="tight", transparent=True)
    print(f"Wrote {OUT_PREFIX}.pdf")
    print(f"Wrote {OUT_PREFIX}.png")
    print(f"Wrote {OUT_PREFIX}_matrix_status.tsv")
    print(f"Wrote {OUT_PREFIX}_plot_values.tsv")

if __name__ == "__main__":
    main()
