#!/usr/bin/env python3

"""Stacked fibroblast-state barplot with a TNFRSF11B+ transition link."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.ticker import PercentFormatter

FIG3_DIR = Path(f"{HOCA_DATA}/fibroblast_analysis/Figure3_fibroblast_panels")
TABLE_DIR = FIG3_DIR / "source_tables"
FIG_DIR = FIG3_DIR / "main_program"
INPUT = TABLE_DIR / "12_fib_state_fraction_Normal_vs_Periodontitis_stacked_bar_transparent_plot_data.csv"
OUT_STEM = "fib_state_fraction_Normal_vs_Periodontitis_stacked_bar"

TARGET = "TNFRSF11B+ fib"
FONT_PATH = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")

STATE_SPECS = [
    ("TNFRSF11B+ fib", "#7B4EA3"),
    ("ASIP+ fib", "#D49A2A"),
    ("Antigen-presenting fib", "#4F6FAE"),
    ("WNT16+ fib", "#8F2D2E"),
    ("Inflammatory fib", "#C43C39"),
    ("PRSS35+ fib", "#4EA7B7"),
    ("CXCL6+ fib", "#B56C5E"),
    ("CCL21+ FRC-like fib", "#2F8F83"),
    ("Stress-responsive fib", "#E39C37"),
    ("Peri-epithelial fib", "#4AAE79"),
    ("Perineural fib", "#8A9466"),
    ("Universal fib", "#8EA4B6"),
    ("Perivascular fib", "#9E7BB5"),
    ("CTHRC1+ myofib", "#7A4A2E"),
]

def segment_bounds(plot: pd.DataFrame, state: str) -> dict[str, tuple[float, float]]:
    """Return stacked y-bounds for a state."""
    bounds: dict[str, tuple[float, float]] = {}
    bottoms = pd.Series(0.0, index=plot.index)
    for col in reversed(plot.columns):
        vals = plot[col].astype(float)
        low = bottoms.copy()
        high = bottoms + vals
        if col == state:
            for idx in plot.index:
                bounds[str(idx)] = (float(low.loc[idx]), float(high.loc[idx]))
            break
        bottoms = high
    return bounds

def main() -> None:
    plot = pd.read_csv(INPUT, index_col=0)
    plot.index = ["Healthy" if str(x) in {"Healthy", "Normal"} else str(x) for x in plot.index]
    if "Periodontitis" not in plot.index:
        raise ValueError("Periodontitis row not found in input plot data")
    if "Healthy" not in plot.index:
        raise ValueError("Healthy/Normal row not found in input plot data")

    ordered_cols = [state for state, _ in STATE_SPECS if state in plot.columns]
    plot = plot.loc[["Healthy", "Periodontitis"], ordered_cols].astype(float)
    plot.to_csv(TABLE_DIR / f"{OUT_STEM}_plot_data.csv")

    color_map = dict(STATE_SPECS)
    if FONT_PATH.exists():
        font_manager.fontManager.addfont(str(FONT_PATH))

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "Liberation Sans",
            "font.size": 11.0,
            "axes.edgecolor": "#1E1E1E",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
        }
    )

    fig, ax = plt.subplots(figsize=(4.25, 5.15))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor((1, 1, 1, 0))

    x_positions = [0.0, 1.0]
    bar_width = 0.64
    left_x = x_positions[0] + bar_width / 2.0
    right_x = x_positions[1] - bar_width / 2.0

    bounds = segment_bounds(plot, TARGET)
    if TARGET in plot.columns:
        h_low, h_high = bounds["Healthy"]
        p_low, p_high = bounds["Periodontitis"]
        target_color = color_map[TARGET]
        connector = Polygon(
            [
                (left_x, h_low),
                (right_x, p_low),
                (right_x, p_high),
                (left_x, h_high),
            ],
            closed=True,
            facecolor=target_color,
            edgecolor="none",
            alpha=0.23,
            zorder=1,
        )
        ax.add_patch(connector)

    bottoms = pd.Series(0.0, index=plot.index)
    for col in reversed(plot.columns):
        vals = plot[col].astype(float)
        is_target = col == TARGET
        ax.bar(
            x_positions,
            vals.to_numpy(),
            bottom=bottoms.to_numpy(),
            width=bar_width,
            color=color_map.get(col, "#D9D9D9"),
            edgecolor="#151515" if is_target else "#2A2A2A",
            linewidth=1.05 if is_target else 0.45,
            label=col,
            zorder=3 if is_target else 2,
        )
        bottoms += vals

    if TARGET in plot.columns:
        outline = Polygon(
            [
                (left_x, h_low),
                (right_x, p_low),
                (right_x, p_high),
                (left_x, h_high),
            ],
            closed=True,
            facecolor="none",
            edgecolor=mcolors.to_hex(mcolors.to_rgb(target_color)),
            linewidth=1.15,
            alpha=0.95,
            joinstyle="round",
            zorder=4,
        )
        ax.add_patch(outline)

    for xi, total in zip(x_positions, plot.sum(axis=1).to_numpy(dtype=float)):
        ax.add_patch(
            Rectangle(
                (xi - bar_width / 2, 0),
                bar_width,
                total,
                fill=False,
                edgecolor="#151515",
                linewidth=1.55,
                zorder=6,
                joinstyle="miter",
            )
        )

    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("Fibroblast proportion", fontsize=12.6)
    ax.set_xlabel("")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(plot.index.tolist(), fontsize=12.0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.tick_params(axis="y", labelsize=11.0, width=0.8, length=3)
    ax.tick_params(axis="x", width=0.8, length=0, pad=5)
    ax.grid(axis="y", color="#CFCFCF", linewidth=0.45, alpha=0.55)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    handles = []
    for label, color in STATE_SPECS:
        if label not in plot.columns:
            continue
        handles.append(
            Patch(
                facecolor=color,
                edgecolor="#151515" if label == TARGET else "#2A2A2A",
                linewidth=1.05 if label == TARGET else 0.45,
                label=label,
            )
        )
    ax.legend(
        handles=handles,
        title="Fibroblast state",
        bbox_to_anchor=(1.04, 0.5),
        loc="center left",
        frameon=False,
        fontsize=10.3,
        title_fontsize=11.2,
        handlelength=1.35,
        handleheight=1.12,
        borderaxespad=0.0,
        labelspacing=0.95,
    )

    manifest = pd.DataFrame(
        [
            {
                "input": str(INPUT),
                "target_state_linked": TARGET,
                "connector_color": color_map[TARGET],
                "connector_alpha": 0.23,
                "bar_width": bar_width,
                "outer_bar_linewidth": 1.55,
                "healthy_target_fraction": float(plot.loc["Healthy", TARGET]),
                "periodontitis_target_fraction": float(plot.loc["Periodontitis", TARGET]),
                "transparent_background": True,
                "font_family": "Liberation Sans (Arial-compatible)",
            }
        ]
    )
    manifest.to_csv(TABLE_DIR / f"{OUT_STEM}_manifest.tsv", sep="\t", index=False)

    fig.subplots_adjust(left=0.18, right=0.61, top=0.98, bottom=0.12)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            FIG_DIR / f"{OUT_STEM}.{ext}",
            dpi=600 if ext == "png" else None,
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    plt.close(fig)

    print(FIG_DIR / f"{OUT_STEM}.pdf")
    print(TABLE_DIR / f"{OUT_STEM}_plot_data.csv")

if __name__ == "__main__":
    main()
