#!/usr/bin/env python3

"""Plot the joint non-pulp fibroblast UMAP coloured by annotated fibroblast state."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib import colors as mcolors
from matplotlib import patheffects as pe

H5AD = Path(f"{HOCA_DATA}/h5ad/Joint_non_pulp_fib_annotated.h5ad")
OUT_DIR = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "Figure3_fibroblast_panels/main_program"
)
OUT_STEM = "Joint_non_pulp_fib_Annotated_umap"
FONT_FAMILY = "Liberation Sans"

GROUPBY = "Annotated"
UMAP_KEY = "X_umap"

BASE_POINT_SIZE = 2.15
BASE_ALPHA = 0.58
RARE_POINT_SIZE = 4.2
RARE_ALPHA = 0.90
RARE_CELL_THRESHOLD = 500


PALETTE = {
    "Universal fib": "#8EA4B6",
    "Peri-epithelial fib": "#4AAE79",
    "Perivascular fib": "#9E7BB5",
    "Stress-responsive fib": "#E39C37",
    "Inflammatory fib": "#C43C39",
    "CXCL6+ fib": "#B56C5E",
    "PRSS35+ fib": "#4EA7B7",
    "WNT16+ fib": "#8F2D2E",
    "TNFRSF11B+ fib": "#7B4EA3",
    "ASIP+ fib": "#D49A2A",
    "CCL21+ FRC-like fib": "#2F8F83",
    "Perineural fib": "#8A9466",
    "Antigen-presenting fib": "#4F6FAE",
    "CTHRC1+ myofib": "#7A4A2E",
}

STATE_ORDER = [
    "Universal fib",
    "Peri-epithelial fib",
    "Perivascular fib",
    "Stress-responsive fib",
    "Inflammatory fib",
    "CXCL6+ fib",
    "PRSS35+ fib",
    "WNT16+ fib",
    "TNFRSF11B+ fib",
    "ASIP+ fib",
    "CCL21+ FRC-like fib",
    "Perineural fib",
    "Antigen-presenting fib",
    "CTHRC1+ myofib",
]

FIRST_DRAW = ["Universal fib"]
LAST_DRAW = [
    "CTHRC1+ myofib",
    "CCL21+ FRC-like fib",
    "Antigen-presenting fib",
    "Perineural fib",
    "TNFRSF11B+ fib",
    "ASIP+ fib",
]
ALPHA_OVERRIDES = {"Universal fib": 0.30}

LABEL_NUDGE = {
    "Universal fib": (0.15, -0.30),
    "Peri-epithelial fib": (0.42, -0.02),
    "Perivascular fib": (-0.95, -0.30),
    "Stress-responsive fib": (0.24, -0.05),
    "Inflammatory fib": (0.24, -0.02),
    "CXCL6+ fib": (0.15, 0.20),
    "PRSS35+ fib": (0.05, 0.20),
    "WNT16+ fib": (0.42, 0.18),
    "TNFRSF11B+ fib": (0.10, 0.40),
    "ASIP+ fib": (0.02, 0.22),
    "CCL21+ FRC-like fib": (0.35, -0.02),
    "Perineural fib": (-0.05, -0.18),
    "Antigen-presenting fib": (-0.85, -0.16),
    "CTHRC1+ myofib": (0.38, 0.05),
}

for font_path in [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]:
    if Path(font_path).exists():
        font_manager.fontManager.addfont(font_path)

def darker_label_color(hex_color: str, factor: float = 0.62) -> str:
    rgb = np.asarray(mcolors.to_rgb(hex_color), dtype=float)
    return mcolors.to_hex(np.clip(rgb * factor, 0, 1))

def decode_values(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in {"S", "O"}:
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])
    return arr

def read_obs_col(obs_group: h5py.Group, col: str) -> np.ndarray:
    obj = obs_group[col]
    if isinstance(obj, h5py.Group) and {"codes", "categories"}.issubset(obj.keys()):
        codes = np.asarray(obj["codes"])
        cats = decode_values(obj["categories"])
        return np.array(["nan" if code < 0 else str(cats[int(code)]) for code in codes])
    if isinstance(obj, h5py.Dataset):
        return decode_values(obj)
    raise TypeError(f"Unsupported obs column encoding for {col}: {type(obj)}")

def load_data() -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(H5AD, "r") as h5:
        labels = read_obs_col(h5["obs"], GROUPBY)
        umap = np.asarray(h5["obsm"][UMAP_KEY], dtype=float)
    return umap, labels.astype(str)

def draw_order(groups: list[str]) -> list[str]:
    first = [g for g in FIRST_DRAW if g in groups]
    last = [g for g in LAST_DRAW if g in groups]
    middle = [g for g in groups if g not in set(first + last)]
    return first + middle + last

def robust_label_position(coords: np.ndarray) -> tuple[float, float]:
    """Use median of the densest central cells for stable label placement."""
    med = np.nanmedian(coords, axis=0)
    dist = np.linalg.norm(coords - med, axis=1)
    keep = dist <= np.nanpercentile(dist, 55)
    if keep.sum() >= 20:
        return tuple(np.nanmedian(coords[keep], axis=0))
    return tuple(med)

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    umap, labels = load_data()
    groups = [g for g in STATE_ORDER if g in set(labels)]
    keep = np.isin(labels, groups)
    umap = umap[keep]
    labels = labels[keep]

    counts = pd.Series(labels).value_counts().reindex(groups).fillna(0).astype(int)
    palette = pd.DataFrame(
        {
            "celltype_level4": groups,
            "color": [PALETTE[g] for g in groups],
            "display_label": [g for g in groups],
        }
    )
    counts_df = counts.rename_axis("celltype_level4").reset_index(name="n_cells")
    counts_df["display_label"] = counts_df["celltype_level4"]
    palette.to_csv(OUT_DIR / f"{OUT_STEM}_palette.tsv", sep="\t", index=False)
    counts_df.to_csv(OUT_DIR / f"{OUT_STEM}_cell_counts.tsv", sep="\t", index=False)

    label_rows = []
    for group in groups:
        coords = umap[labels == group]
        if coords.shape[0] == 0:
            continue
        display = group
        x, y = robust_label_position(coords)
        dx, dy = LABEL_NUDGE.get(display, (0.0, 0.0))
        label_rows.append(
            {
                "celltype_level4": group,
                "display_label": display,
                "final_x": x + dx,
                "final_y": y + dy,
                "n_cells": int(coords.shape[0]),
            }
        )
    label_pos = pd.DataFrame(label_rows)
    label_pos.to_csv(OUT_DIR / f"{OUT_STEM}_label_positions.tsv", sep="\t", index=False)

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": FONT_FAMILY,
            "font.sans-serif": [FONT_FAMILY, "Arial", "DejaVu Sans"],
            "font.size": 11,
        }
    )

    fig, ax = plt.subplots(figsize=(641.664 / 72, 570.384 / 72))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    count_map = counts.to_dict()
    for group in draw_order(groups):
        mask = labels == group
        if not np.any(mask):
            continue
        n = int(count_map.get(group, int(mask.sum())))
        point_size = RARE_POINT_SIZE if n < RARE_CELL_THRESHOLD else BASE_POINT_SIZE
        alpha = ALPHA_OVERRIDES.get(group, RARE_ALPHA if n < RARE_CELL_THRESHOLD else BASE_ALPHA)
        ax.scatter(
            umap[mask, 0],
            umap[mask, 1],
            s=point_size,
            c=PALETTE.get(group, "#BDBDBD"),
            alpha=alpha,
            linewidths=0,
            rasterized=True,
        )

    for row in label_pos.itertuples(index=False):
        label_color = darker_label_color(PALETTE.get(str(row.celltype_level4), "#2A2A2A"))
        ax.text(
            float(row.final_x),
            float(row.final_y),
            str(row.display_label),
            fontsize=12.5,
            fontweight="bold",
            color=label_color,
            ha="center",
            va="center",
            path_effects=[pe.withStroke(linewidth=2.05, foreground="white", alpha=0.86)],
            zorder=10,
        )

    ax.set_aspect("equal", adjustable="box")
    xmin, xmax = np.nanpercentile(umap[:, 0], [0.10, 99.90])
    ymin, ymax = np.nanpercentile(umap[:, 1], [0.10, 99.90])
    xpad = (xmax - xmin) * 0.055
    ypad = (ymax - ymin) * 0.060
    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)
    ax.axis("off")

    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            OUT_DIR / f"{OUT_STEM}.{ext}",
            dpi=1200,
            bbox_inches="tight",
            pad_inches=0.02,
            transparent=True,
        )
    plt.close(fig)

    print(OUT_DIR / f"{OUT_STEM}.pdf")

if __name__ == "__main__":
    main()
