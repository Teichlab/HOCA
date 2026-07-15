#!/usr/bin/env python3

"""Plot TNFRSF11B target cNMF program activity violins across healthy fibroblast states."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "fibroblast_program_screen"
)

NMF_DIRS = [
    PROJECT / "Healthy_clean_all_fibroblast_CD_NMF",
]

STATE_ORDER = [
    "TNFRSF11B+ fib",
    "CXCL6+ fib",
    "PRSS35+ fib",
    "ASIP+ fib",
    "Peri-epithelial fib",
    "Universal fib",
    "Perivascular fib",
    "Stress-responsive fib",
    "Inflammatory fib",
    "WNT16+ fib",
    "Perineural fib",
    "CCL21+ FRC-like fib",
    "Antigen-presenting fib",
]

STATE_COLORS = {
    "TNFRSF11B+ fib": "#7B4EA3",
    "CXCL6+ fib": "#B56C5E",
    "PRSS35+ fib": "#4EA7B7",
    "ASIP+ fib": "#D49A2A",
    "Peri-epithelial fib": "#4AAE79",
    "Universal fib": "#8EA4B6",
    "Perivascular fib": "#9E7BB5",
    "Stress-responsive fib": "#E39C37",
    "Inflammatory fib": "#C43C39",
    "WNT16+ fib": "#8F2D2E",
    "Perineural fib": "#8A9466",
    "CCL21+ FRC-like fib": "#2F8F83",
    "Antigen-presenting fib": "#4F6FAE",
}

def main() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    for nmf_dir in NMF_DIRS:
        table = nmf_dir / "tables" / "TNFRSF11B_target_program_weighted_activity_by_cell.csv"
        figures = nmf_dir / "figures"
        if not table.exists():
            print(f"skip missing table: {table}")
            continue
        activity = pd.read_csv(table)
        activity = activity.loc[activity["fib_state_final"].isin(STATE_ORDER)].copy()
        activity["fib_state_final"] = pd.Categorical(
            activity["fib_state_final"], categories=STATE_ORDER, ordered=True
        )

        fig, ax = plt.subplots(figsize=(12.5, 5.3), constrained_layout=True)
        palette = {state: STATE_COLORS[state] for state in STATE_ORDER}
        sns.violinplot(
            data=activity,
            x="fib_state_final",
            y="TNFRSF11B_target_program_weighted_activity_z",
            hue="fib_state_final",
            order=STATE_ORDER,
            palette=palette,
            inner=None,
            linewidth=0.35,
            cut=0,
            density_norm="width",
            dodge=False,
            legend=False,
            ax=ax,
        )
        sns.boxplot(
            data=activity,
            x="fib_state_final",
            y="TNFRSF11B_target_program_weighted_activity_z",
            order=STATE_ORDER,
            width=0.16,
            showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": "0.25", "linewidth": 0.65},
            medianprops={"color": "0.15", "linewidth": 1.0},
            whiskerprops={"color": "0.25", "linewidth": 0.55},
            capprops={"color": "0.25", "linewidth": 0.55},
            ax=ax,
        )
        ax.axhline(0, color="0.25", linestyle="--", linewidth=0.8)
        ax.set_xlabel("")
        ax.set_ylabel("Target cNMF weighted activity (z-score)")
        ax.set_title("All healthy fibroblast states: TNFRSF11B+ target cNMF program activity")
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")
        for ext in ["pdf", "png"]:
            fig.savefig(
                figures / f"figure_all_healthy_TNFRSF11B_target_program_activity_violin_by_state.{ext}",
                dpi=300 if ext == "png" else None,
            )
        plt.close(fig)
        print(f"wrote: {figures}")

if __name__ == "__main__":
    main()
