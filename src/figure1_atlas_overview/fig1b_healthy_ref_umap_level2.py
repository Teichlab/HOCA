#!/usr/bin/env python3

"""Plot healthy reference UMAP with celltype_level2 labels on data."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from adjustText import adjust_text

ROOT = Path(f"{HOCA_DATA}/h5ad")
HEALTHY_H5AD = ROOT / "healthy_subset" / "healthy_HOCA.h5ad"
OUT = ROOT / "Figure1_QC"
PDF = OUT / "HOCA_healthy_ref_umap_celltype_level2_ondata.pdf"
PNG = OUT / "HOCA_healthy_ref_umap_celltype_level2_ondata.png"
COLOR_TSV = OUT / "hoca_healthy_ref_umap_celltype_level2_colors.tsv"

LABEL_KEY = "celltype_level2"
UMAP_KEY = "X_umap"

PALETTE = {
    "B": "#5A78B8",
    "Endothelium": "#67A87A",
    "Epithelial": "#D36C74",
    "Fibro-stroma": "#9A6BAE",
    "Muscle": "#B46F4F",
    "Mural": "#6F7D9A",
    "Myeloid": "#C58A3B",
    "Neural": "#8C7A4D",
    "NK/ILC": "#4E9774",
    "Plasma": "#B94E7F",
    "T": "#2E8C99",
}
FALLBACK_COLORS = [
    "#A95C8C",
    "#55A4B2",
    "#D18B57",
    "#7E9B63",
    "#8174B8",
    "#C46D6D",
]

def setup_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 180,
            "savefig.dpi": 450,
            "axes.linewidth": 0.7,
        }
    )

def decode_categories(values: np.ndarray) -> list[str]:
    return [x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x) for x in values]

def read_categorical(handle: h5py.File, key: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    obj = handle["obs"][key]
    codes = obj["codes"][:]
    categories = decode_categories(obj["categories"][:])
    category_arr = np.asarray(categories, dtype=object)
    values = np.empty(len(codes), dtype=object)
    valid = codes >= 0
    values[valid] = category_arr[codes[valid]]
    values[~valid] = "Missing"
    return codes, categories, values

def darken(hex_color: str, factor: float = 0.50) -> str:
    rgb = np.array(mpl.colors.to_rgb(hex_color))
    return mpl.colors.to_hex(np.clip(rgb * factor, 0, 1))

def density_label_position(xy: np.ndarray, bins: int = 180) -> tuple[float, float]:
    if len(xy) == 0:
        return 0.0, 0.0
    if len(xy) < 100:
        return tuple(np.median(xy, axis=0))

    x = xy[:, 0]
    y = xy[:, 1]
    x_pad = max(1e-6, (x.max() - x.min()) * 0.02)
    y_pad = max(1e-6, (y.max() - y.min()) * 0.02)
    x_edges = np.linspace(x.min() - x_pad, x.max() + x_pad, bins + 1)
    y_edges = np.linspace(y.min() - y_pad, y.max() + y_pad, bins + 1)
    counts, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    i, j = np.unravel_index(np.argmax(counts), counts.shape)
    in_bin = (
        (x >= x_edges[i])
        & (x < x_edges[i + 1])
        & (y >= y_edges[j])
        & (y < y_edges[j + 1])
    )
    if in_bin.sum() < 10:
        return tuple(np.median(xy, axis=0))
    return tuple(np.median(xy[in_bin], axis=0))

def main() -> None:
    setup_matplotlib()
    OUT.mkdir(parents=True, exist_ok=True)

    with h5py.File(HEALTHY_H5AD, "r") as handle:
        umap = handle["obsm"][UMAP_KEY][:].astype(np.float32)
        _, categories, labels = read_categorical(handle, LABEL_KEY)

    counts = pd.Series(labels).value_counts()
    present = [cat for cat in categories if cat in counts.index]
    missing_colors = [cat for cat in present if cat not in PALETTE]
    color_map = PALETTE.copy()
    for cat, color in zip(missing_colors, FALLBACK_COLORS, strict=False):
        color_map[cat] = color

    label_color_map = {cat: darken(color_map[cat], 0.45) for cat in present}
    color_audit = pd.DataFrame(
        {
            "celltype_level2": present,
            "cells": [int(counts[cat]) for cat in present],
            "point_color": [color_map[cat] for cat in present],
            "label_color": [label_color_map[cat] for cat in present],
        }
    )
    color_audit.to_csv(COLOR_TSV, sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(8.2, 8.2), constrained_layout=False)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    # Draw larger populations first so smaller populations remain visible.
    draw_order = counts.loc[present].sort_values(ascending=False).index.tolist()
    for cat in draw_order:
        idx = np.flatnonzero(labels == cat)
        ax.scatter(
            umap[idx, 0],
            umap[idx, 1],
            s=0.32,
            c=color_map[cat],
            alpha=0.68,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )

    texts = []
    for cat in present:
        xy = umap[labels == cat]
        x, y = density_label_position(xy)
        text = ax.text(
            x,
            y,
            cat,
            color=label_color_map[cat],
            fontsize=13.4,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        text.set_path_effects(
            [
                path_effects.Stroke(linewidth=3.2, foreground="white", alpha=0.90),
                path_effects.Normal(),
            ]
        )
        texts.append(text)

    adjust_text(
        texts,
        ax=ax,
        expand=(1.10, 1.16),
        force_text=(0.18, 0.22),
        force_static=(0.08, 0.10),
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("")
    ax.set_ylabel("")

    x_min, x_max = np.percentile(umap[:, 0], [0.05, 99.95])
    y_min, y_max = np.percentile(umap[:, 1], [0.05, 99.95])
    x_pad = (x_max - x_min) * 0.045
    y_pad = (y_max - y_min) * 0.045
    x_mid = (x_min + x_max) / 2
    y_mid = (y_min + y_max) / 2
    span = max(x_max - x_min + 2 * x_pad, y_max - y_min + 2 * y_pad)
    ax.set_xlim(x_mid - span / 2, x_mid + span / 2)
    ax.set_ylim(y_mid - span / 2, y_mid + span / 2)

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    fig.savefig(PDF, transparent=True)
    fig.savefig(PNG, dpi=450, transparent=True)
    plt.close(fig)

    print(f"Wrote {PDF}")
    print(f"Wrote {PNG}")
    print(f"Wrote {COLOR_TSV}")
    print(f"Plotted {len(labels)} cells and {len(present)} {LABEL_KEY} labels")

if __name__ == "__main__":
    main()
