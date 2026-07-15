#!/usr/bin/env python3

"""Probability-weighted distance-to-basement-membrane curves for HG masks 1, 4 and 6.

A probability-weighted cumulative distribution is calculated per mask and
epithelial group from the cell-state probabilities and the basement-membrane
distances, and the three mask-level curves are then averaged with equal weight
per mask.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HOCA_DATA = Path(os.environ.get("HOCA_DATA", "data"))
ANALYSIS_DIR = (
    HOCA_DATA
    / "bin2cell/Gingiva/current_analysis"
    / "Merkel_basal_layer_spatial_HG_masks1_4_6"
)
INPUT_NAME = "HG_masks1_4_6_Merkel_vs_3epi_groups_BM_distance_long.csv"
OUTPUT_STEM = "HG_masks1_4_6_Merkel_vs_3epi_groups_distance_to_BM_cumulative_curve"

GROUP_ORDER = ["Merkel cell", "Basal epi", "Suprabasal epi", "Keratinized epi"]
COLORS = {
    "Merkel cell": "#6F607D",
    "Basal epi": "#C86F6F",
    "Suprabasal epi": "#E6A15E",
    "Keratinized epi": "#8C9AAE",
}
DISPLAY_LABELS = {
    "Merkel cell": "Merkel",
    "Basal epi": "Basal",
    "Suprabasal epi": "Suprabasal",
    "Keratinized epi": "Keratinized",
}
EXPECTED_MASKS = {"HG_mask1", "HG_mask4", "HG_mask6"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-long",
        type=Path,
        default=ANALYSIS_DIR / "tables" / INPUT_NAME,
        help="Long table with mask, group, distance_to_BM_um and group_probability columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ANALYSIS_DIR / "figures" / "distance",
        help="Directory for the PDF and PNG outputs.",
    )
    parser.add_argument("--xmax", type=float, default=80.0)
    parser.add_argument("--ymax", type=float, default=0.8)
    return parser.parse_args()


def validate_input(long: pd.DataFrame, input_path: Path) -> None:
    required = {"mask", "group", "distance_to_BM_um", "group_probability"}
    missing = sorted(required.difference(long.columns))
    if missing:
        raise ValueError(f"{input_path} is missing required columns: {missing}")

    masks = set(long["mask"].dropna().astype(str))
    if masks != EXPECTED_MASKS:
        raise ValueError(
            f"Expected masks {sorted(EXPECTED_MASKS)}, found {sorted(masks)} in {input_path}"
        )

    groups = set(long["group"].dropna().astype(str))
    missing_groups = sorted(set(GROUP_ORDER).difference(groups))
    if missing_groups:
        raise ValueError(f"{input_path} is missing groups: {missing_groups}")


def weighted_cdf_by_mask(long: pd.DataFrame, xmax: float) -> pd.DataFrame:
    """Return probability-weighted CDFs at 0.25-um intervals for each mask/group."""
    grid = np.linspace(0, xmax, int(round(xmax * 4)) + 1)
    rows: list[dict[str, object]] = []

    for (mask, group), data in long.groupby(["mask", "group"], observed=True):
        distance = data["distance_to_BM_um"].to_numpy(float)
        weight = data["group_probability"].to_numpy(float)
        keep = np.isfinite(distance) & np.isfinite(weight) & (weight > 0)
        distance = distance[keep]
        weight = weight[keep]

        if weight.sum() <= 0:
            cdf = np.full_like(grid, np.nan, dtype=float)
        else:
            order = np.argsort(distance)
            sorted_distance = distance[order]
            cumulative_weight = np.cumsum(weight[order]) / weight.sum()
            positions = np.searchsorted(sorted_distance, grid, side="right")
            cdf = np.where(
                positions > 0,
                cumulative_weight[np.maximum(positions - 1, 0)],
                0.0,
            )

        rows.extend(
            {
                "mask": mask,
                "group": group,
                "distance_to_BM_um": threshold,
                "cumulative_probability_fraction": value,
            }
            for threshold, value in zip(grid, cdf)
        )

    return pd.DataFrame(rows)


def mean_curves(cdf: pd.DataFrame) -> pd.DataFrame:
    """Average mask-level CDFs with equal weight for the published curves."""
    return (
        cdf.groupby(["group", "distance_to_BM_um"], observed=True)[
            "cumulative_probability_fraction"
        ]
        .mean()
        .rename("mean_cumulative_probability_fraction")
        .reset_index()
    )


def plot_curves(curves: pd.DataFrame, output_dir: Path, xmax: float, ymax: float) -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )

    fig = plt.figure(figsize=(3.35, 3.35))
    ax = fig.add_axes([0.17, 0.16, 0.77, 0.74])
    for group in GROUP_ORDER:
        data = curves.loc[curves["group"].astype(str).eq(group)].sort_values(
            "distance_to_BM_um"
        )
        ax.plot(
            data["distance_to_BM_um"],
            data["mean_cumulative_probability_fraction"],
            color=COLORS[group],
            linewidth=2.25,
            solid_capstyle="round",
        )

    ax.axvline(20, color="#666666", linewidth=0.75, linestyle="--")
    ax.text(
        21.3,
        0.045 * ymax / 0.8,
        "20 um",
        rotation=90,
        va="bottom",
        ha="left",
        color="#555555",
        fontsize=7.2,
    )
    ax.set(xlim=(0, xmax), ylim=(0, ymax))
    ax.set_xlabel("Distance to nearest BM (um)", labelpad=3)
    ax.set_ylabel("Cumulative probability fraction", labelpad=3)
    ax.set_title("Merkel probability near BM", pad=6)
    ax.grid(axis="y", color="#E9E6EF", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    label_y = {
        "Merkel cell": 0.72 if ymax <= 0.82 else min(ymax - 0.055, 0.78),
        "Basal epi": 0.39 if ymax <= 0.82 else min(ymax - 0.17, 0.39),
        "Suprabasal epi": 0.27 if ymax <= 0.82 else min(ymax - 0.25, 0.27),
        "Keratinized epi": 0.055,
    }
    for group in GROUP_ORDER:
        ax.text(
            49,
            label_y[group],
            DISPLAY_LABELS[group],
            color=COLORS[group],
            fontsize=7.8,
            ha="left",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.7},
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / OUTPUT_STEM
    fig.savefig(output.with_suffix(".pdf"), dpi=500)
    fig.savefig(output.with_suffix(".png"), dpi=500)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.input_long.exists():
        raise FileNotFoundError(
            f"Input table not found: {args.input_long}. Set HOCA_DATA or pass --input-long."
        )

    long = pd.read_csv(args.input_long)
    validate_input(long, args.input_long)
    cdf = weighted_cdf_by_mask(long, args.xmax)
    curves = mean_curves(cdf)
    plot_curves(curves, args.output_dir, args.xmax, args.ymax)

    within_20 = curves.loc[np.isclose(curves["distance_to_BM_um"], 20)].copy()
    within_20 = within_20.set_index("group").reindex(GROUP_ORDER)
    print(f"Input: {args.input_long}")
    print(f"Masks: {', '.join(sorted(EXPECTED_MASKS))}")
    print("Mean cumulative probability fraction within 20 um:")
    print(within_20["mean_cumulative_probability_fraction"].to_string())
    print(f"Outputs: {args.output_dir / OUTPUT_STEM}.pdf/.png")


if __name__ == "__main__":
    main()
