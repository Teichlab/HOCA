#!/usr/bin/env python3

"""Plot the Fig. 2h Merkel spatial maps in gingival mask 6.

Merkel-cell probabilities from the TACCO level-4 mapping are drawn on the H&E of
the gingival section. The script also writes mask6-only BM-distance diagnostic
tables and a violin plot; the published three-mask Fig. 2i cumulative curve is
rendered separately by ``fig2i_merkel_bm_cumulative_curve.py``.
"""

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
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(f"{HOCA_DATA}/bin2cell/Gingiva")

SECTION = "HG"
ROI = 6

OUT = ROOT / f"current_analysis/Merkel_basal_layer_spatial_{SECTION}_mask{ROI}"
FIG = OUT / "figures"
TAB = OUT / "tables"

HE_JPG = ROOT / f"{SECTION}/{SECTION}_HE.jpg"
H5AD_BASE = ROOT / f"current_analysis/tacco_gingiva/{SECTION}"
GEOJSON = ROOT / f"{SECTION}/{SECTION}_qupath_annotations.geojson"

MERKEL_COL = "TACCO_l4__Merkel cell"
TOP1_L3 = "TACCO_top1_celltype_level3"
TOP1_L4 = "TACCO_top1_celltype_level4"
TOP1_L2 = "TACCO_top1_celltype_level2_from_celltype_level4"
MPP_DEFAULT = 0.25007610526264945

MERKEL_THRESHOLD = 0.05
MERKEL_PLOT_THRESHOLD = 0.005
FULL_MARGIN_PX = 850
ZOOM_WINDOW_PX = 2600
PREVIEW_MAX_PX = 3600
SPOT_RADIUS_FULLRES_PX = 18
BACKGROUND_RADIUS_PX = 4

GROUPS = {
    "Basal epi": {"kind": "l3", "labels": ["Basal epi"]},
    "Suprabasal epi": {"kind": "l3", "labels": ["Suprabasal epi"]},
    "Junctional epi": {"kind": "l3", "labels": ["Junctional epi"]},
    "Stromal fib": {"kind": "l3", "labels": ["Stromal fib"]},
    "Endothelium": {"kind": "l2", "labels": ["Endothelium"]},
    "Mural": {"kind": "l2", "labels": ["Mural"]},
    "Immune": {"kind": "l2", "labels": ["Myeloid", "T", "B", "Plasma", "NK/ILC"]},
}

BM_GROUPS = ["Merkel-high", "Basal epi", "Suprabasal epi", "Stromal fib", "All cells"]

BM_COLORS = {
    "Merkel-high": "#8B0000",
    "Basal epi": "#2B6CB0",
    "Suprabasal epi": "#E69F00",
    "Stromal fib": "#5AA469",
    "All cells": "#808080",
}


def ensure_dirs() -> None:
    for d in [FIG / "overview", FIG / "zoom", FIG / "distance", TAB]:
        d.mkdir(parents=True, exist_ok=True)


def h5ad_path(roi: int) -> Path:
    tissue = f"{SECTION}_tissue_{roi}"
    return H5AD_BASE / tissue / f"{tissue}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad"


def microns_per_pixel(adata: ad.AnnData) -> float:
    for entry in adata.uns.get("spatial", {}).values():
        sf = entry.get("scalefactors", {})
        if "microns_per_pixel" in sf:
            return float(sf["microns_per_pixel"])
    return MPP_DEFAULT


def load_obs(roi: int) -> tuple[pd.DataFrame, float]:
    path = h5ad_path(roi)
    a = ad.read_h5ad(path, backed="r")
    cols = ["x_fullres", "y_fullres", MERKEL_COL, TOP1_L3, TOP1_L4, TOP1_L2]
    missing = [c for c in cols if c not in a.obs.columns]
    if missing:
        raise KeyError(f"{path} missing columns: {missing}")
    obs = a.obs[cols].copy()
    obs["cell_id"] = obs.index.astype(str)
    obs["mask"] = f"{SECTION}_mask{roi}"
    obs["x_fullres"] = pd.to_numeric(obs["x_fullres"], errors="coerce")
    obs["y_fullres"] = pd.to_numeric(obs["y_fullres"], errors="coerce")
    obs[MERKEL_COL] = pd.to_numeric(obs[MERKEL_COL], errors="coerce").fillna(0)
    mpp = microns_per_pixel(a)
    try:
        a.file.close()
    except Exception:
        pass
    obs = obs.dropna(subset=["x_fullres", "y_fullres"]).copy()
    return obs, mpp


def crop_bounds(df: pd.DataFrame, full_size: tuple[int, int], margin: int) -> tuple[int, int, int, int]:
    x0 = max(0, int(np.floor(df["x_fullres"].min() - margin)))
    y0 = max(0, int(np.floor(df["y_fullres"].min() - margin)))
    x1 = min(full_size[0], int(np.ceil(df["x_fullres"].max() + margin)))
    y1 = min(full_size[1], int(np.ceil(df["y_fullres"].max() + margin)))
    return x0, y0, x1, y1


def clamp_crop(cx: float, cy: float, window: int, full_size: tuple[int, int]) -> tuple[int, int, int, int]:
    x0 = int(round(cx - window / 2))
    y0 = int(round(cy - window / 2))
    x1 = x0 + window
    y1 = y0 + window
    if x0 < 0:
        x1 -= x0
        x0 = 0
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if x1 > full_size[0]:
        x0 -= x1 - full_size[0]
        x1 = full_size[0]
    if y1 > full_size[1]:
        y0 -= y1 - full_size[1]
        y1 = full_size[1]
    return max(0, x0), max(0, y0), min(full_size[0], x1), min(full_size[1], y1)


def dim_image(img: Image.Image) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr = 255.0 - (255.0 - arr) * 0.70
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def probability_color(prob: float, vmax: float) -> tuple[int, int, int, int]:
    t = max(0.0, min(1.0, (prob - MERKEL_PLOT_THRESHOLD) / max(vmax - MERKEL_PLOT_THRESHOLD, 1e-9)))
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
    rgb = (stops[lo] * (1 - frac) + stops[hi] * frac).astype(int)
    alpha = int(70 + 180 * (t**0.8))
    return int(rgb[0]), int(rgb[1]), int(rgb[2]), alpha


def draw_overlay(base: Image.Image, df: pd.DataFrame, crop: tuple[int, int, int, int], vmax: float, show_basal_context: bool = True) -> Image.Image:
    x0, y0, x1, y1 = crop
    sub = df[(df["x_fullres"] >= x0) & (df["x_fullres"] <= x1) & (df["y_fullres"] >= y0) & (df["y_fullres"] <= y1)].copy()
    out = dim_image(base).convert("RGBA")
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    stride = max(1, len(sub) // 6000)
    for _, row in sub.iloc[::stride].iterrows():
        x = float(row["x_fullres"]) - x0
        y = float(row["y_fullres"]) - y0
        r = BACKGROUND_RADIUS_PX
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(80, 80, 80, 18))

    if show_basal_context:
        basal = sub[sub[TOP1_L3].astype(str).eq("Basal epi")]
        for _, row in basal.iloc[:: max(1, len(basal) // 2500)].iterrows():
            x = float(row["x_fullres"]) - x0
            y = float(row["y_fullres"]) - y0
            r = 7
            draw.ellipse((x - r, y - r, x + r, y + r), outline=(43, 108, 176, 95), width=2)

    signal = sub[sub[MERKEL_COL] >= MERKEL_PLOT_THRESHOLD].sort_values(MERKEL_COL)
    for _, row in signal.iterrows():
        x = float(row["x_fullres"]) - x0
        y = float(row["y_fullres"]) - y0
        p = float(row[MERKEL_COL])
        r = SPOT_RADIUS_FULLRES_PX
        draw.ellipse((x - r, y - r, x + r, y + r), fill=probability_color(p, vmax))
        if p >= MERKEL_THRESHOLD:
            draw.ellipse((x - r - 3, y - r - 3, x + r + 3, y + r + 3), outline=(80, 0, 0, 210), width=3)
    return Image.alpha_composite(out, overlay).convert("RGB")


def save_native_and_preview(img: Image.Image, out_jpg: Path) -> None:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_jpg, quality=96, subsampling=0, optimize=True)
    img.save(out_jpg.with_suffix(".pdf"), "PDF", resolution=300)
    preview = img.copy()
    scale = min(1.0, PREVIEW_MAX_PX / max(preview.size))
    if scale < 1.0:
        preview = preview.resize((int(preview.size[0] * scale), int(preview.size[1] * scale)), Image.Resampling.LANCZOS)
    preview.save(out_jpg.with_name(out_jpg.stem + "_preview.png"))


def choose_zoom_center(df: pd.DataFrame) -> tuple[float, float]:
    candidates = df[df[MERKEL_COL] >= MERKEL_PLOT_THRESHOLD].copy()
    if candidates.empty:
        candidates = df.nlargest(min(30, len(df)), MERKEL_COL).copy()
    coords = candidates[["x_fullres", "y_fullres"]].to_numpy(float)
    vals = candidates[MERKEL_COL].to_numpy(float)
    sigma = 650.0
    best_i = 0
    best_score = -np.inf
    for i, xy in enumerate(coords):
        d2 = np.sum((coords - xy) ** 2, axis=1)
        score = float(np.sum(vals * np.exp(-d2 / (2 * sigma * sigma)))) + float(vals[i])
        if score > best_score:
            best_i = i
            best_score = score
    return float(coords[best_i, 0]), float(coords[best_i, 1])


def group_mask(df: pd.DataFrame, group: str) -> np.ndarray:
    spec = GROUPS[group]
    if spec["kind"] == "l3":
        return df[TOP1_L3].astype(str).isin(spec["labels"]).to_numpy()
    if spec["kind"] == "l2":
        return df[TOP1_L2].astype(str).isin(spec["labels"]).to_numpy()
    raise ValueError(group)


def nearest_distances(df: pd.DataFrame, mpp: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    merkel = df[df[MERKEL_COL] >= MERKEL_THRESHOLD].copy()
    if merkel.empty:
        merkel = df.nlargest(10, MERKEL_COL).copy()
    mcoords = merkel[["x_fullres", "y_fullres"]].to_numpy(float)
    rows = []
    summary = []
    for group in GROUPS:
        target_mask = group_mask(df, group) & ~df.index.isin(merkel.index)
        target = df[target_mask].copy()
        if target.empty:
            continue
        tree = cKDTree(target[["x_fullres", "y_fullres"]].to_numpy(float))
        dist_px, _ = tree.query(mcoords, k=1)
        dist_um = dist_px * mpp
        for cid, p, d in zip(merkel["cell_id"].astype(str), merkel[MERKEL_COL].to_numpy(float), dist_um):
            rows.append({"mask": merkel["mask"].iloc[0], "merkel_cell_id": cid, "merkel_probability": p, "target_group": group, "nearest_distance_um": float(d)})
        summary.append(
            {
                "mask": merkel["mask"].iloc[0],
                "target_group": group,
                "n_merkel_high_conf": int(len(merkel)),
                "n_target": int(len(target)),
                "median_distance_um": float(np.median(dist_um)),
                "mean_distance_um": float(np.mean(dist_um)),
                "q25_distance_um": float(np.quantile(dist_um, 0.25)),
                "q75_distance_um": float(np.quantile(dist_um, 0.75)),
                "fraction_within_25um": float(np.mean(dist_um <= 25)),
                "fraction_within_50um": float(np.mean(dist_um <= 50)),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summary)


def iter_rings(geom: dict):
    if geom.get("type") == "Polygon":
        yield from geom.get("coordinates", [])
    elif geom.get("type") == "MultiPolygon":
        for poly in geom.get("coordinates", []):
            yield from poly


def load_bm_segments(roi: int) -> tuple[np.ndarray, np.ndarray]:
    js = json.loads(GEOJSON.read_text())
    target = f"{SECTION}_BM_{roi}"
    for feature in js["features"]:
        name = feature.get("properties", {}).get("classification", {}).get("name") or feature.get("properties", {}).get("name")
        if name != target:
            continue
        starts = []
        ends = []
        for ring in iter_rings(feature.get("geometry", {})):
            pts = np.asarray([(float(x), float(y)) for x, y, *_ in ring], dtype=float)
            if len(pts) > 1:
                starts.append(pts[:-1])
                ends.append(pts[1:])
        if starts:
            return np.vstack(starts), np.vstack(ends)
    raise KeyError(f"Cannot find {target} in {GEOJSON}")


def point_to_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray, chunk: int = 800) -> np.ndarray:
    ab = b - a
    denom = np.sum(ab * ab, axis=1)
    denom[denom == 0] = 1.0
    out = np.empty(points.shape[0], dtype=float)
    for i in range(0, points.shape[0], chunk):
        p = points[i : i + chunk]
        ap = p[:, None, :] - a[None, :, :]
        t = np.sum(ap * ab[None, :, :], axis=2) / denom[None, :]
        t = np.clip(t, 0.0, 1.0)
        closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((p[:, None, :] - closest) ** 2, axis=2)
        out[i : i + chunk] = np.sqrt(np.min(d2, axis=1))
    return out


def bm_group_masks(obs: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "Merkel-high": obs[MERKEL_COL].to_numpy(float) >= MERKEL_THRESHOLD,
        "Basal epi": obs[TOP1_L3].astype(str).eq("Basal epi").to_numpy(),
        "Suprabasal epi": obs[TOP1_L3].astype(str).eq("Suprabasal epi").to_numpy(),
        "Stromal fib": obs[TOP1_L3].astype(str).eq("Stromal fib").to_numpy(),
        "All cells": np.ones(obs.shape[0], dtype=bool),
    }


def add_bm_distance_tables_and_fig(obs: pd.DataFrame, mpp: float) -> None:
    a, b = load_bm_segments(ROI)
    coords = obs[["x_fullres", "y_fullres"]].to_numpy(float)
    dist_um = point_to_segment_distance(coords, a, b) * mpp
    rows = []
    summary = []
    for group, mask in bm_group_masks(obs).items():
        vals = dist_um[mask]
        if len(vals) == 0:
            continue
        rows.extend({"mask": f"{SECTION}_mask{ROI}", "group": group, "distance_to_BM_um": float(d)} for d in vals)
        summary.append(
            {
                "mask": f"{SECTION}_mask{ROI}",
                "group": group,
                "n_cells": int(len(vals)),
                "median_distance_to_BM_um": float(np.median(vals)),
                "q25_distance_to_BM_um": float(np.quantile(vals, 0.25)),
                "q75_distance_to_BM_um": float(np.quantile(vals, 0.75)),
                "fraction_within_25um": float(np.mean(vals <= 25)),
                "fraction_within_50um": float(np.mean(vals <= 50)),
                "fraction_within_100um": float(np.mean(vals <= 100)),
            }
        )
    long = pd.DataFrame(rows)
    summ = pd.DataFrame(summary)
    long.to_csv(TAB / "distance_to_BM_long.csv", index=False)
    summ.to_csv(TAB / "distance_to_BM_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for i, group in enumerate(BM_GROUPS):
        vals = long.loc[long["group"].eq(group), "distance_to_BM_um"].dropna().to_numpy(float)
        if len(vals) == 0:
            continue
        vals_plot = np.clip(vals, 0, 450)
        parts = ax.violinplot(vals_plot, positions=[i], widths=0.72, showmeans=False, showmedians=False, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(BM_COLORS[group])
            body.set_edgecolor("none")
            body.set_alpha(0.42)
        med = np.median(vals)
        ax.plot([i - 0.25, i + 0.25], [min(med, 450), min(med, 450)], color="#222222", lw=1.5)
        ax.text(i, min(med, 440) + 10, f"{med:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(BM_GROUPS)))
    ax.set_xticklabels(BM_GROUPS, rotation=32, ha="right")
    ax.set_ylabel("Distance to BM annotation (um)")
    ax.set_title(f"{SECTION} mask{ROI} Merkel-high cells relative to BM")
    ax.set_ylim(0, 470)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / "distance" / f"Merkel_distance_to_BM_vs_reference_groups.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    path = h5ad_path(ROI)
    if not path.exists():
        raise FileNotFoundError(path)

    he = Image.open(HE_JPG).convert("RGB")
    obs, mpp = load_obs(ROI)
    vals = obs[MERKEL_COL].to_numpy(float)
    vmax = max(float(np.quantile(vals, 0.999)), 0.15)

    crop = crop_bounds(obs, he.size, FULL_MARGIN_PX)
    overview = draw_overlay(he.crop(crop), obs, crop, vmax, show_basal_context=True)
    overview_out = FIG / "overview" / "Merkel_cell_basal_context.jpg"
    save_native_and_preview(overview, overview_out)

    cx, cy = choose_zoom_center(obs)
    zcrop = clamp_crop(cx, cy, ZOOM_WINDOW_PX, he.size)
    zoom = draw_overlay(he.crop(zcrop), obs, zcrop, vmax, show_basal_context=True)
    zoom_out = FIG / "zoom" / "Merkel_cell_basal_zoom.jpg"
    save_native_and_preview(zoom, zoom_out)

    near_long, near_summary = nearest_distances(obs, mpp)
    near_long.to_csv(TAB / "Merkel_nearest_distances_long.csv", index=False)
    near_summary.to_csv(TAB / "Merkel_nearest_distance_summary.csv", index=False)
    add_bm_distance_tables_and_fig(obs, mpp)

    overview_summary = pd.DataFrame(
        [
            {
                "mask": f"{SECTION}_mask{ROI}",
                "n_cells": int(len(obs)),
                "merkel_probability_sum": float(vals.sum()),
                "n_merkel_prob_ge_0p005": int(np.sum(vals >= MERKEL_PLOT_THRESHOLD)),
                "n_merkel_prob_ge_0p05": int(np.sum(vals >= MERKEL_THRESHOLD)),
                "n_merkel_top1": int(obs[TOP1_L4].astype(str).eq("Merkel cell").sum()),
                "max_merkel_probability": float(vals.max()),
                "overview_figure": str(overview_out.relative_to(ROOT)),
                "zoom_figure": str(zoom_out.relative_to(ROOT)),
                "mpp": mpp,
                "spot_radius_fullres_px": SPOT_RADIUS_FULLRES_PX,
            }
        ]
    )
    overview_summary.to_csv(TAB / "Merkel_highres_overview_summary.csv", index=False)
    print(overview_summary.to_string(index=False))


if __name__ == "__main__":
    main()
