#!/usr/bin/env python3

"""Plot the healthy non-pulp mesenchyme fibroblast UMAP for Fig. 3."""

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
from matplotlib import colors as mcolors
from matplotlib import patheffects as pe

H5AD = Path(f"{HOCA_DATA}/h5ad/Lineage_h5ad_recomputed/Healthy_non_pulp_mesenchyme_fibroblast_umap.h5ad")
SOURCE_FIG_DIR = Path(f"{HOCA_DATA}/h5ad/Lineage_h5ad_recomputed/figures")
SOURCE_STEM = (
    "Healthy_non_pulp_mesenchyme_fibroblast_umap"
)
OUT_DIR = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "Figure3_fibroblast_panels/main_program"
)
OUT_STEM = "Healthy_non_pulp_mesenchyme_celltype_level4_umap"

GROUPBY = "celltype_level4"
UMAP_KEY = "X_umap"

BASE_POINT_SIZE = 2.45
BASE_ALPHA = 0.60
RARE_POINT_SIZE = 4.20
RARE_ALPHA = 0.90
RARE_CELL_THRESHOLD = 500


LABEL_NUDGE = {
    "TNFRSF11B+ fib": (0.08, 0.08),
    "ASIP+ fib": (0.02, 0.15),
    "PRSS35+ fib": (0.02, 0.18),
    "WNT16+ fib": (-0.18, -0.02),
    "Stress-responsive fib": (0.38, 0.05),
    "CCL21+ FRC-like fib": (0.35, -0.05),
    "Antigen-presenting fib": (-0.75, 0.15),
}

FIRST_DRAW = ["Universal fib"]
LAST_DRAW = ["CCL21+ FRC-like fib", "Antigen-presenting fib", "Perineural fib"]
ALPHA_OVERRIDES = {"Universal fib": 0.34}

def darker_label_color(hex_color: str, factor: float = 0.62) -> str:
    """Use a darker shade of the cluster color for readable label text."""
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

def load_palette() -> pd.DataFrame:
    palette = pd.read_csv(SOURCE_FIG_DIR / f"{SOURCE_STEM}_palette.tsv", sep="\t")
    return palette

def load_label_positions() -> pd.DataFrame:
    pos = pd.read_csv(SOURCE_FIG_DIR / f"{SOURCE_STEM}_label_positions.tsv", sep="\t")
    for idx, row in pos.iterrows():
        dx, dy = LABEL_NUDGE.get(row["display_label"], (0.0, 0.0))
        pos.loc[idx, "final_x"] = float(row["final_x"]) + dx
        pos.loc[idx, "final_y"] = float(row["final_y"]) + dy
    return pos

def draw_order(groups: list[str]) -> list[str]:
    first_raw = [g for g in FIRST_DRAW if g in groups]
    last_raw = [g for g in LAST_DRAW if g in groups]
    middle = [g for g in groups if g not in set(first_raw + last_raw)]
    return first_raw + middle + last_raw

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    umap, labels = load_data()
    palette = load_palette()
    label_pos = load_label_positions()

    color_map = dict(zip(palette["celltype_level4"], palette["color"]))
    display_map = dict(zip(palette["celltype_level4"], palette["display_label"]))
    counts = pd.Series(labels).value_counts().rename_axis("celltype_level4").reset_index(name="n_cells")
    counts["display_label"] = counts["celltype_level4"].map(display_map).fillna(counts["celltype_level4"])
    counts.to_csv(OUT_DIR / f"{OUT_STEM}_cell_counts.tsv", sep="\t", index=False)
    palette.to_csv(OUT_DIR / f"{OUT_STEM}_palette.tsv", sep="\t", index=False)
    label_pos.to_csv(OUT_DIR / f"{OUT_STEM}_label_positions.tsv", sep="\t", index=False)

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 11,
        }
    )

    fig, ax = plt.subplots(figsize=(641.664 / 72, 570.384 / 72))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    groups = palette["celltype_level4"].tolist()
    count_map = dict(zip(counts["celltype_level4"], counts["n_cells"]))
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
            c=color_map.get(group, "#BDBDBD"),
            alpha=alpha,
            linewidths=0,
            rasterized=True,
        )

    for row in label_pos.itertuples(index=False):
        label = str(row.display_label)
        label_color = darker_label_color(color_map.get(str(row.celltype_level4), "#2A2A2A"))
        ax.text(
            float(row.final_x),
            float(row.final_y),
            label,
            fontsize=12.5,
            fontweight="bold",
            color=label_color,
            ha="center",
            va="center",
            path_effects=[pe.withStroke(linewidth=3.2, foreground="white", alpha=0.88)],
            zorder=10,
        )

    ax.set_aspect("equal", adjustable="box")
    xmin, xmax = np.nanpercentile(umap[:, 0], [0.15, 99.85])
    ymin, ymax = np.nanpercentile(umap[:, 1], [0.15, 99.85])
    xpad = (xmax - xmin) * 0.045
    ypad = (ymax - ymin) * 0.050
    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)
    ax.axis("off")

    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT_DIR / f"{OUT_STEM}.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.02,
            transparent=True,
        )
    plt.close(fig)

    print(OUT_DIR / f"{OUT_STEM}.pdf")

if __name__ == "__main__":
    main()
