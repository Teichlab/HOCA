#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import json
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

HEALTHY_SECTION, HEALTHY_ROI = "HG", 2
DISEASE_SECTION, DISEASE_ROI = "PG1", 1

DEST = (
    ROOT
    / f"current_analysis/SPARCpos_activated_pericyte_{HEALTHY_SECTION}{HEALTHY_ROI}_{DISEASE_SECTION}_{DISEASE_ROI}"
    / "figures"
)
FIG4_DEST = Path(f"{HOCA_DATA}/figure_files/Figure4")

PROB_COL = "TACCO_l4__SPARC+ pericyte"
DISPLAY_LABEL = "SPARC+ pericyte"

PLOT_THRESHOLD = 0.01
PANEL_MAX_PX = 3000
CROP_MARGIN_FULLRES_PX = 900
SIGNAL_RADIUS_PX = 12
BACKGROUND_RADIUS_PX = 3
SHARED_RANGE_REFERENCE = "disease"
SHARED_RANGE_REFERENCE_MAX_FRACTION = 0.90
SCALE_BAR_UM = 500

INPUTS = {
    "healthy": {
        "h5ad": ROOT
        / f"current_analysis/tacco_gingiva/{HEALTHY_SECTION}/{HEALTHY_SECTION}_tissue_{HEALTHY_ROI}/"
        f"{HEALTHY_SECTION}_tissue_{HEALTHY_ROI}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad",
        "he_jpg": ROOT / f"{HEALTHY_SECTION}/{HEALTHY_SECTION}_HE.jpg",
        "scalefactors": ROOT
        / f"{HEALTHY_SECTION}/Spaceranger_result/binned_outputs/square_002um/spatial/scalefactors_json.json",
        "out_stem": "healthy_SPARCpos_activated_pericyte_probability_scaleBar500um",
        "fig4_stem": "healthy_SPARCpos_activated_pericyte_probability_scaleBar500um",
    },
    "disease": {
        "h5ad": ROOT
        / f"current_analysis/tacco_gingiva/{DISEASE_SECTION}/{DISEASE_SECTION}_tissue_{DISEASE_ROI}/"
        f"{DISEASE_SECTION}_tissue_{DISEASE_ROI}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad",
        "he_jpg": ROOT / f"{DISEASE_SECTION}/{DISEASE_SECTION}_HE.jpg",
        "scalefactors": ROOT
        / f"{DISEASE_SECTION}/Spaceranger_result/binned_outputs/square_002um/spatial/scalefactors_json.json",
        "out_stem": "periodontitis_SPARCpos_activated_pericyte_probability_scaleBar500um",
        "fig4_stem": "periodontitis_SPARCpos_activated_pericyte_probability_scaleBar500um",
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

def probability_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "SPARC_activated_pericyte_probability",
        ["#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"],
    )

def probability_color(prob: float, vmax: float) -> tuple[float, float, float, float]:
    t = (prob - PLOT_THRESHOLD) / max(vmax - PLOT_THRESHOLD, 1e-9)
    t = float(np.clip(t, 0, 1))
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
    alpha = (35 + 210 * (t**0.75)) / 255.0
    return float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)

def load_microns_per_pixel(path: Path) -> float:
    with path.open() as f:
        return float(json.load(f)["microns_per_pixel"])

def load_obs(path: Path, condition: str) -> pd.DataFrame:
    a = ad.read_h5ad(path, backed="r")
    missing = [c for c in ["x_fullres", "y_fullres", PROB_COL] if c not in a.obs.columns]
    if missing:
        raise KeyError(f"{path} missing columns: {missing}")
    obs = a.obs[["x_fullres", "y_fullres", PROB_COL]].copy()
    try:
        a.file.close()
    except Exception:
        pass
    for col in ["x_fullres", "y_fullres", PROB_COL]:
        obs[col] = pd.to_numeric(obs[col], errors="coerce")
    obs[PROB_COL] = obs[PROB_COL].fillna(0)
    obs["condition"] = condition
    return obs.dropna(subset=["x_fullres", "y_fullres"]).copy()

def crop_bounds(df: pd.DataFrame, full_size: tuple[int, int]) -> tuple[int, int, int, int]:
    x0 = max(0, int(np.floor(df["x_fullres"].min() - CROP_MARGIN_FULLRES_PX)))
    y0 = max(0, int(np.floor(df["y_fullres"].min() - CROP_MARGIN_FULLRES_PX)))
    x1 = min(full_size[0], int(np.ceil(df["x_fullres"].max() + CROP_MARGIN_FULLRES_PX)))
    y1 = min(full_size[1], int(np.ceil(df["y_fullres"].max() + CROP_MARGIN_FULLRES_PX)))
    return x0, y0, x1, y1

def resized_crop(
    he_path: Path, crop: tuple[int, int, int, int]
) -> tuple[Image.Image, float, int, int]:
    x0, y0, x1, y1 = crop
    raw = Image.open(he_path).convert("RGB").crop((x0, y0, x1, y1))
    scale = PANEL_MAX_PX / max(raw.size)
    new_size = (max(1, int(round(raw.size[0] * scale))), max(1, int(round(raw.size[1] * scale))))
    bg = raw.resize(new_size, Image.Resampling.LANCZOS)
    return dim_image(bg), scale, new_size[0], new_size[1]

def draw_scale_bar(ax, panel_w: int, panel_h: int, scale: float, microns_per_pixel: float) -> float:
    bar_px = SCALE_BAR_UM / microns_per_pixel * scale
    x0 = panel_w * 0.065
    y0 = panel_h * 0.905
    x1 = x0 + bar_px
    ax.plot([x0, x1], [y0, y0], color="white", linewidth=8.0, solid_capstyle="butt", zorder=20)
    ax.plot([x0, x1], [y0, y0], color="#1a1a1a", linewidth=4.4, solid_capstyle="butt", zorder=21)
    ax.text(
        (x0 + x1) / 2,
        y0 - panel_h * 0.035,
        f"{SCALE_BAR_UM} µm",
        ha="center",
        va="bottom",
        color="#1a1a1a",
        fontsize=12,
        family="Liberation Sans",
        zorder=22,
        bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.5},
    )
    return float(bar_px)

def draw_panel(
    condition: str,
    cells: pd.DataFrame,
    crop: tuple[int, int, int, int],
    vmax: float,
    microns_per_pixel: float,
) -> dict[str, float | int | str]:
    info = INPUTS[condition]
    bg, scale, panel_w, panel_h = resized_crop(info["he_jpg"], crop)
    x0, y0, x1, y1 = crop
    sub = cells.loc[
        cells["x_fullres"].between(x0, x1)
        & cells["y_fullres"].between(y0, y1)
    ].copy()
    sub["plot_x"] = (sub["x_fullres"] - x0) * scale
    sub["plot_y"] = (sub["y_fullres"] - y0) * scale
    sig = sub.loc[sub[PROB_COL] >= PLOT_THRESHOLD].sort_values(PROB_COL)

    bar_h = max(180, int(round(panel_h * 0.11)))
    total_h = panel_h + bar_h
    dpi = 500
    fig = plt.figure(figsize=(panel_w / dpi, total_h / dpi), dpi=dpi)
    fig.patch.set_alpha(0)

    ax = fig.add_axes([0.0, bar_h / total_h, 1.0, panel_h / total_h])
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

    scale_bar_render_px = draw_scale_bar(ax, panel_w, panel_h, scale, microns_per_pixel)

    ax.set_xlim(0, panel_w)
    ax.set_ylim(panel_h, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    title_ax = fig.add_axes([0.0, 0.0, 1.0, bar_h / total_h])
    title_ax.set_facecolor("none")
    title_ax.axis("off")
    title_ax.text(
        0.5,
        0.76,
        f"{DISPLAY_LABEL} probability",
        ha="center",
        va="center",
        color="#1F1F1F",
        fontsize=10.5,
        family="Liberation Sans",
    )

    bar_ax = fig.add_axes([0.23, 0.018, 0.54, min(0.020, 0.42 * bar_h / total_h)])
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
    fig4_prefix = FIG4_DEST / info["fig4_stem"]
    for prefix in [out_prefix, fig4_prefix]:
        for ext, out_dpi in [("pdf", 300), ("svg", 300), ("png", dpi)]:
            fig.savefig(
                prefix.with_suffix(f".{ext}"),
                dpi=out_dpi,
                transparent=True,
                facecolor="none",
                edgecolor="none",
                bbox_inches=None,
                pad_inches=0,
            )
        fig.savefig(
            prefix.with_suffix(".jpg"),
            dpi=dpi,
            facecolor="white",
            edgecolor="none",
            bbox_inches=None,
            pad_inches=0,
        )
    plt.close(fig)
    print("wrote", out_prefix.with_suffix(".pdf"), "and manuscript copy")

    return {
        "condition": condition,
        "probability_column": PROB_COL,
        "display_label": DISPLAY_LABEL,
        "n_cells": int(len(cells)),
        "probability_sum": float(cells[PROB_COL].sum()),
        "mean_probability": float(cells[PROB_COL].mean()),
        "q95": float(np.quantile(cells[PROB_COL].to_numpy(float), 0.95)),
        "q99": float(np.quantile(cells[PROB_COL].to_numpy(float), 0.99)),
        "q995": float(np.quantile(cells[PROB_COL].to_numpy(float), 0.995)),
        "max_probability": float(cells[PROB_COL].max()),
        "n_prob_ge_0p01": int((cells[PROB_COL] >= 0.01).sum()),
        "n_prob_ge_0p05": int((cells[PROB_COL] >= 0.05).sum()),
        "shared_vmax": float(vmax),
        "plot_threshold": float(PLOT_THRESHOLD),
        "scale_bar_um": int(SCALE_BAR_UM),
        "microns_per_pixel_fullres": float(microns_per_pixel),
        "render_scale": float(scale),
        "scale_bar_render_px": float(scale_bar_render_px),
        "signal_radius_render_px": SIGNAL_RADIUS_PX,
        "background_radius_render_px": BACKGROUND_RADIUS_PX,
        "crop_x0": crop[0],
        "crop_y0": crop[1],
        "crop_x1": crop[2],
        "crop_y1": crop[3],
    }

def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    FIG4_DEST.mkdir(parents=True, exist_ok=True)
    all_cells: dict[str, pd.DataFrame] = {}
    crops = {}

    for condition, info in INPUTS.items():
        cells = load_obs(info["h5ad"], condition)
        all_cells[condition] = cells
        full_size = Image.open(info["he_jpg"]).size
        crops[condition] = crop_bounds(cells, full_size)

    vmax = (
        float(all_cells[SHARED_RANGE_REFERENCE][PROB_COL].max())
        * SHARED_RANGE_REFERENCE_MAX_FRACTION
    )

    summary_rows = []
    for condition, info in INPUTS.items():
        mpp = load_microns_per_pixel(info["scalefactors"])
        summary_rows.append(
            draw_panel(condition, all_cells[condition], crops[condition], vmax, mpp)
        )

    pd.DataFrame(summary_rows).to_csv(
        DEST
        / "SPARCpos_activated_pericyte_scaleBar500um_summary.csv",
        index=False,
    )

if __name__ == "__main__":
    main()
