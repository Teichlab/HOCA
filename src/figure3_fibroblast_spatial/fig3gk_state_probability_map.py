#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import math
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(f"{HOCA_DATA}/bin2cell/Gingiva")

HEALTHY_SECTION, HEALTHY_ROI = "HG", 3
DISEASE_SECTION, DISEASE_ROI = "PG1", 4

TNFR_RUN = f"TNFRSF11B_FIB_{HEALTHY_SECTION}{HEALTHY_ROI}_{DISEASE_SECTION}_{DISEASE_ROI}_highres"
TNFR_OUT = ROOT / f"current_analysis/{TNFR_RUN}"
TNFR_TAB = TNFR_OUT / "tables"
DEST = TNFR_OUT / "figures"

PROB_COL = "TACCO_l4__TNFRSF11B+ fib"
DISPLAY_LABEL = "TNFRSF11B+ FIB"
WINDOW_PX = 3000

SIGNAL_RADIUS_PX = 20
BACKGROUND_RADIUS_PX = 5

INPUTS = {
    "healthy": {
        "region": f"{HEALTHY_SECTION}_mask{HEALTHY_ROI}",
        "h5ad": ROOT
        / f"current_analysis/tacco_gingiva/{HEALTHY_SECTION}/{HEALTHY_SECTION}_tissue_{HEALTHY_ROI}/{HEALTHY_SECTION}_tissue_{HEALTHY_ROI}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad",
        "he_jpg": ROOT / f"{HEALTHY_SECTION}/{HEALTHY_SECTION}_HE.jpg",
        "out_stem": "TNFRSF11B_FIB_probability_zoom_healthy",
    },
    "periodontitis": {
        "region": f"{DISEASE_SECTION}_mask{DISEASE_ROI}",
        "h5ad": ROOT
        / f"current_analysis/tacco_gingiva/{DISEASE_SECTION}/{DISEASE_SECTION}_tissue_{DISEASE_ROI}/{DISEASE_SECTION}_tissue_{DISEASE_ROI}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad",
        "he_jpg": ROOT / f"{DISEASE_SECTION}/{DISEASE_SECTION}_HE.jpg",
        "out_stem": "TNFRSF11B_FIB_probability_zoom_periodontitis",
    },
}

for font_path in [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf",
]:
    if Path(font_path).exists():
        font_manager.fontManager.addfont(font_path)

plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

def dim_image(img: Image.Image) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr = 255.0 - (255.0 - arr) * 0.68
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def probability_color(prob: float, vmax: float) -> tuple[float, float, float, float]:
    t = max(0.0, min(1.0, prob / max(vmax, 1e-9)))
    stops = np.array(
        [
            [255, 245, 240],
            [252, 187, 161],
            [251, 106, 74],
            [203, 24, 29],
            [103, 0, 13],
        ],
        dtype=float,
    )
    pos = t * (len(stops) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(stops) - 1)
    frac = pos - lo
    rgb = (stops[lo] * (1 - frac) + stops[hi] * frac) / 255.0
    alpha = (18 + 225 * (t**0.75)) / 255.0
    return float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)

def probability_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "TNFRSF11B_probability",
        ["#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"],
    )

def load_obs(path: Path) -> pd.DataFrame:
    a = ad.read_h5ad(path, backed="r")
    obs = a.obs[["x_fullres", "y_fullres", PROB_COL]].copy()
    try:
        a.file.close()
    except Exception:
        pass
    for col in ["x_fullres", "y_fullres", PROB_COL]:
        obs[col] = pd.to_numeric(obs[col], errors="coerce")
    obs[PROB_COL] = obs[PROB_COL].fillna(0)
    return obs.dropna(subset=["x_fullres", "y_fullres"]).copy()

def draw_tnfr_panel(condition: str, crop: tuple[int, int, int, int], vmax: float) -> None:
    info = INPUTS[condition]
    cells = load_obs(info["h5ad"])
    x0, y0, x1, y1 = crop

    full = Image.open(info["he_jpg"]).convert("RGB")
    bg = dim_image(full.crop((x0, y0, x1, y1)))

    sub = cells.loc[
        cells["x_fullres"].between(x0, x1)
        & cells["y_fullres"].between(y0, y1)
    ].copy()
    sub["plot_x"] = sub["x_fullres"] - x0
    sub["plot_y"] = sub["y_fullres"] - y0
    sig = sub.loc[sub[PROB_COL] > 0].sort_values(PROB_COL)

    fig = plt.figure(figsize=(6.0, 6.33), dpi=500)
    fig.patch.set_alpha(0)

    ax = fig.add_axes([0.0, 0.052, 1.0, 0.948])
    ax.set_facecolor("none")
    ax.imshow(bg)

    for _, row in sub.iterrows():
        ax.add_patch(
            Circle(
                (float(row["plot_x"]), float(row["plot_y"])),
                BACKGROUND_RADIUS_PX,
                facecolor=(0.27, 0.27, 0.27, 0.105),
                edgecolor="none",
                linewidth=0,
                zorder=2,
            )
        )

    for _, row in sig.iterrows():
        ax.add_patch(
            Circle(
                (float(row["plot_x"]), float(row["plot_y"])),
                SIGNAL_RADIUS_PX,
                facecolor=probability_color(float(row[PROB_COL]), vmax),
                edgecolor="none",
                linewidth=0,
                zorder=3,
            )
        )

    ax.set_xlim(0, WINDOW_PX)
    ax.set_ylim(WINDOW_PX, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    title_ax = fig.add_axes([0.0, 0.0, 1.0, 0.07])
    title_ax.set_facecolor("none")
    title_ax.axis("off")
    title_ax.text(
        0.5,
        0.76,
        f"{DISPLAY_LABEL} score",
        ha="center",
        va="center",
        color="#1F1F1F",
        fontsize=10.5,
        family="Liberation Sans",
    )

    bar_ax = fig.add_axes([0.23, 0.013, 0.54, 0.018])
    bar_ax.set_facecolor("none")
    grad = np.linspace(0, 1, 512).reshape(1, -1)
    bar_ax.imshow(grad, aspect="auto", cmap=probability_cmap(), extent=(0, 1, 0, 1))
    for spine in bar_ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#464646")
        spine.set_linewidth(0.65)
    bar_ax.set_xticks([])
    bar_ax.set_yticks([])

    title_ax.text(0.215, 0.30, "Low", ha="right", va="center", color="#282828", fontsize=9.5, family="Liberation Sans")
    title_ax.text(0.785, 0.30, "High", ha="left", va="center", color="#282828", fontsize=9.5, family="Liberation Sans")

    out_prefix = DEST / f"{info['out_stem']}"
    for ext, dpi in [("pdf", 300), ("svg", 300), ("png", 500)]:
        fig.savefig(
            out_prefix.with_suffix(f".{ext}"),
            dpi=dpi,
            transparent=True,
            facecolor="none",
            edgecolor="none",
            bbox_inches=None,
            pad_inches=0,
        )
    fig.savefig(
        out_prefix.with_suffix(".jpg"),
        dpi=500,
        facecolor="white",
        edgecolor="none",
        bbox_inches=None,
        pad_inches=0,
    )
    plt.close(fig)
    print("wrote", out_prefix.with_suffix(".pdf"), "cells", len(sub), "signal", len(sig))

def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(TNFR_TAB / f"{TNFR_RUN}_summary.csv")
    params = pd.read_csv(TNFR_TAB / f"{TNFR_RUN}_plot_parameters.csv")
    vmax = float(params.loc[0, "shared_vmax_probability"])

    for condition in ["healthy", "periodontitis"]:
        region = INPUTS[condition]["region"]
        row = summary.loc[(summary["mask"].eq(region)) & (summary["kind"].eq("auto_zoom"))].iloc[0]
        crop = tuple(int(row[c]) for c in ["crop_x0", "crop_y0", "crop_x1", "crop_y1"])
        draw_tnfr_panel(condition, crop, vmax)

if __name__ == "__main__":
    main()
