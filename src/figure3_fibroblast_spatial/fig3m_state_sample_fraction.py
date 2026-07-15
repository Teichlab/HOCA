#!/usr/bin/env python3

"""Sample-level TNFRSF11B+ fibroblast fraction violin: Normal vs Periodontitis."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CURATED = Path(f"{HOCA_DATA}/fibroblast_analysis/Figure3_fibroblast_panels")
TABLE = CURATED / "source_tables" / "TNFRSF11B_fib_sample_fraction.csv"
STATS = CURATED / "source_tables" / "TNFRSF11B_fib_sample_fraction_stats.csv"
OUT = CURATED / "main_program"

def main() -> None:
    df = pd.read_csv(TABLE)
    stats = pd.read_csv(STATS).iloc[0].to_dict()
    df = df[df["Disease_level4"].isin(["Normal", "Periodontitis"])].copy()
    df["Disease_level4"] = pd.Categorical(
        df["Disease_level4"], ["Normal", "Periodontitis"], ordered=True
    )
    df["fraction_percent"] = df["fraction_fib"] * 100.0

    y_max = max(27, float(df["fraction_percent"].max()) * 1.25)
    ns = df.groupby("Disease_level4", observed=True)["sample_id_raw"].nunique()
    p = float(stats["mannwhitney_p"])
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

    groups = ["Normal", "Periodontitis"]
    positions = [0.0, 0.62]
    colors = ["#4C78A8", "#B85C5C"]
    values = [
        df.loc[df["Disease_level4"].eq(group), "fraction_percent"].dropna().to_numpy()
        for group in groups
    ]

    fig, ax = plt.subplots(figsize=(2.35, 4.23))
    parts = ax.violinplot(
        values,
        positions=positions,
        widths=0.34,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_linewidth(0.7)
        body.set_alpha(0.70)

    rng = np.random.default_rng(18)
    for x, vals in zip(positions, values):
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        vmin, vmax = np.min(vals), np.max(vals)
        ax.plot([x, x], [q1, q3], color="black", lw=2.0, solid_capstyle="round", zorder=4)
        ax.plot([x - 0.060, x + 0.060], [med, med], color="white", lw=1.0, zorder=5)
        ax.plot([x, x], [vmin, q1], color="black", lw=0.75, alpha=0.85, zorder=3)
        ax.plot([x, x], [q3, vmax], color="black", lw=0.75, alpha=0.85, zorder=3)
        jitter = rng.normal(0, 0.026, size=vals.size)
        ax.scatter(
            np.full(vals.size, x) + jitter,
            vals,
            s=12,
            color="black",
            alpha=0.80,
            linewidths=0,
            zorder=6,
        )

    ax.set_ylim(0, y_max)
    ax.set_xlim(-0.30, 0.92)
    ax.set_xlabel("")
    ax.set_ylabel("TNFRSF11B+ fib\n(% of fibroblasts)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"Normal\nn={ns.get('Normal', 0)}", f"PD\nn={ns.get('Periodontitis', 0)}"])
    ax.tick_params(axis="x", labelsize=8.6, length=0, pad=4)
    ax.tick_params(axis="y", labelsize=8.4, length=3, width=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.4, alpha=0.42)
    ax.set_axisbelow(True)

    y = y_max * 0.88
    h = y_max * 0.025
    ax.plot([positions[0], positions[0], positions[1], positions[1]], [y, y + h, y + h, y], color="black", linewidth=0.8)
    ax.text(np.mean(positions), y + h + y_max * 0.012, stars, ha="center", va="bottom", fontsize=11)

    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / f"TNFRSF11B_fib_sample_fraction_Normal_vs_Periodontitis_violin.{ext}",
            dpi=300,
        )
    plt.close(fig)

if __name__ == "__main__":
    main()
