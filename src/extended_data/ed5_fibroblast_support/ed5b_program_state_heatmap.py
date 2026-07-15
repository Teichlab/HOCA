#!/usr/bin/env python3

"""All-program fibroblast-state association heatmap.

Reads the row-scaled mean cNMF usage matrix and plots fibroblast states
(rows) against the cNMF programs (columns).
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors

BASE = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "fibroblast_program_screen/"
    "all_fibroblast_state_programs"
)
TABLES = BASE / "tables"
FIGURES = BASE / "figures"

INPUT = TABLES / "all_program_state_row_scaled_usage_matrix.csv"
OUT_STEM = "figure_all_program_state_association_heatmap"

STATE_ORDER = [
    "TNFRSF11B+ fib",
    "ASIP+ fib",
    "Antigen-presenting fib",
    "WNT16+ fib",
    "Inflammatory fib",
    "PRSS35+ fib",
    "CXCL6+ fib",
    "CCL21+ FRC-like fib",
    "Stress-responsive fib",
    "Peri-epithelial fib",
    "Perineural fib",
    "Universal fib",
    "Perivascular fib",
]

DISPLAY_LABEL = {
    "TNFRSF11B+ fib": "TNFRSF11B+ fib",
    "ASIP+ fib": "ASIP+ fib",
    "Antigen-presenting fib": "Antigen-pres. fib",
    "WNT16+ fib": "WNT16+ fib",
    "Inflammatory fib": "Inflammatory fib",
    "PRSS35+ fib": "PRSS35+ fib",
    "CXCL6+ fib": "CXCL6+ fib",
    "CCL21+ FRC-like fib": "CCL21+ FRC-like fib",
    "Stress-responsive fib": "Stress-resp. fib",
    "Peri-epithelial fib": "Peri-epi fib",
    "Perineural fib": "Perineural fib",
    "Universal fib": "Universal fib",
    "Perivascular fib": "Perivascular fib",
}

CMAP = mcolors.LinearSegmentedColormap.from_list(
    "CNSrosePurple", ["#FCF8F6", "#E8C7C0", "#C76F78", "#7B4EA3"]
)
GRID = "#4A4A4A"
TEXT = "#111111"

def program_id(label: str) -> str:
    return str(label).split("|", 1)[0].strip()

def program_sort_key(label: str) -> int:
    pid = program_id(label)
    try:
        value = int(pid.replace("C", ""))
    except ValueError:
        return 999
    return value

def main() -> None:
    mat = pd.read_csv(INPUT, index_col=0)

    mat = mat.T.groupby(level=0).mean().T
    available_states = [s for s in STATE_ORDER if s in mat.columns]
    mat = mat[available_states]

    program_order = sorted(mat.index.tolist(), key=program_sort_key)
    mat = mat.loc[program_order]

    plot_mat = mat.T.reindex(STATE_ORDER).dropna(how="all")
    plot_mat = plot_mat.fillna(0)
    plot_mat.index = [DISPLAY_LABEL.get(s, s) for s in plot_mat.index]
    plot_mat.columns = [program_id(c) for c in plot_mat.columns]
    plot_mat.to_csv(TABLES / f"{OUT_STEM}_plot_matrix.csv")

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
        }
    )

    fig = plt.figure(figsize=(12.4, 7.1))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0.135, 0.175, 0.760, 0.720])
    ax.set_facecolor("none")

    values = plot_mat.to_numpy()
    mesh = ax.pcolormesh(
        np.arange(plot_mat.shape[1] + 1),
        np.arange(plot_mat.shape[0] + 1),
        values[::-1, :],
        cmap=CMAP,
        vmin=0,
        vmax=1,
        edgecolors=GRID,
        linewidth=0.32,
        antialiased=True,
    )

    ax.set_xlim(0, plot_mat.shape[1])
    ax.set_ylim(0, plot_mat.shape[0])
    ax.set_xticks(np.arange(plot_mat.shape[1]) + 0.5)
    ax.set_xticklabels(plot_mat.columns.tolist(), rotation=45, ha="right", fontsize=12.5)
    ax.set_yticks(np.arange(plot_mat.shape[0]) + 0.5)
    ax.set_yticklabels(plot_mat.index.tolist()[::-1], fontsize=13.6)
    ax.tick_params(axis="both", length=3.0, width=0.9, pad=1.5)
    ax.set_xlabel("cNMF program", fontsize=14.5, labelpad=9)
    ax.set_ylabel("Fibroblast state", fontsize=14.5, labelpad=10)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
        spine.set_color("#2A2A2A")

    cax = fig.add_axes([0.915, 0.315, 0.020, 0.450])
    cb = fig.colorbar(mesh, cax=cax, orientation="vertical")
    cb.set_ticks([0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=12.5, length=3, width=0.8, pad=1.0)
    cb.outline.set_linewidth(0.9)
    cb.set_label("Relative mean cNMF usage", fontsize=13.2, labelpad=8)

    for ext in ["pdf", "png"]:
        fig.savefig(
            FIGURES / f"{OUT_STEM}.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.02,
            transparent=True,
        )
    plt.close(fig)
    print(FIGURES / f"{OUT_STEM}.pdf")

if __name__ == "__main__":
    main()
