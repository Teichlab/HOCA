#!/usr/bin/env python3

"""Plot the CXCL6+ fibroblast spatial density map for Fig. 3."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import scanpy as sc
from PIL import Image, ImageOps
from scipy.spatial import cKDTree

BASE = Path(f"{HOCA_DATA}/bin2cell/Gingiva")

SECTION = "HG"
ROI = 3

RUN = BASE / f"current_analysis/{SECTION}_mask{ROI}_Tacco"
TABLE_DIR = RUN / "tables"
FIG_DIR = RUN / "figures/level4_top25_semantic_palette"

POINTS = TABLE_DIR / f"{SECTION}_mask{ROI}_level4_top25_plot_points.csv"
PALETTE = TABLE_DIR / f"{SECTION}_mask{ROI}_level4_top25_semantic_palette.csv"
H5AD = (
    BASE
    / f"current_analysis/{SECTION}_mask{ROI}_Tacco/h5ad/{SECTION}_tissue_{ROI}_cdata_nuclei.h5ad"
)
HE = BASE / f"{SECTION}/{SECTION}_HE.jpg"
LABELS = (
    BASE
    / f"{SECTION}/bin2cell_nuclei/cellpose_nuclei_loose_mpp0p5/"
    f"filtered_labels/{SECTION}_tissue_{ROI}_cellpose_nuclei_filtered_area20pct.tif"
)

OUT_STEM = "level4_CXCL6_density"

FONT_REGULAR = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"

def cellpose_centroid_fullres(points: pd.DataFrame) -> pd.DataFrame:
    adata = sc.read_h5ad(H5AD)
    obs = adata.obs[
        ["object_id_local", "x_local_fullres", "y_local_fullres", "x_fullres", "y_fullres"]
    ].copy().reset_index()
    points = points.merge(obs, on="global_object_id", how="left", validate="one_to_one")
    if points[["object_id_local", "x_fullres", "y_fullres"]].isna().any().any():
        missing = int(points["x_fullres"].isna().sum())
        raise RuntimeError(f"Missing bin2cell coordinates for {missing} plotted cells")

    labels = np.asarray(Image.open(LABELS))
    ys, xs = np.nonzero(labels)
    vals = labels[ys, xs]
    max_label = int(labels.max())
    counts = np.bincount(vals, minlength=max_label + 1)
    sum_x = np.bincount(vals, weights=xs, minlength=max_label + 1)
    sum_y = np.bincount(vals, weights=ys, minlength=max_label + 1)

    object_ids = points["object_id_local"].astype(int).to_numpy()
    valid = (object_ids >= 0) & (object_ids < len(counts)) & (counts[object_ids] > 0)
    if not bool(valid.all()):
        raise RuntimeError(f"Missing Cellpose labels for {(~valid).sum()} plotted cells")

    local_x = (sum_x[object_ids] / counts[object_ids]) * 2.0
    local_y = (sum_y[object_ids] / counts[object_ids]) * 2.0
    x_offset = float(np.median(points["x_fullres"].to_numpy(float) - points["x_local_fullres"].to_numpy(float)))
    y_offset = float(np.median(points["y_fullres"].to_numpy(float) - points["y_local_fullres"].to_numpy(float)))
    points["x_display_fullres"] = local_x + x_offset
    points["y_display_fullres"] = local_y + y_offset
    return points

def density_scaled_sizes(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = np.column_stack([x, y])
    tree = cKDTree(coords)

    # Local nuclear-neighborhood radius, in fullres image pixels.
    radius = 70.0
    counts = np.asarray([len(v) for v in tree.query_ball_point(coords, r=radius)], dtype=float)
    log_counts = np.log1p(counts)
    q10, q90 = np.quantile(log_counts, [0.10, 0.90])
    t = np.clip((log_counts - q10) / max(q90 - q10, 1e-6), 0, 1)
    sizes = 18.0 - t * (18.0 - 6.0)
    return sizes, counts

def main():
    Image.MAX_IMAGE_PIXELS = None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    font_manager.fontManager.addfont(FONT_REGULAR)
    legend_font = font_manager.FontProperties(fname=FONT_REGULAR)
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    points = pd.read_csv(POINTS)
    palette = pd.read_csv(PALETTE).sort_values("legend_order")
    color_map = dict(zip(palette["display_label"], palette["color"]))
    color_map["Other"] = "#BDBDBD"
    color_map["TNFRSF11B+ fib"] = "#9B5DE5"
    color_map["Plasma cell"] = "#8FA3B1"

    points = cellpose_centroid_fullres(points)
    he_full = Image.open(HE).convert("RGB")
    margin = 100
    x_full = points["x_display_fullres"].astype(float)
    y_full = points["y_display_fullres"].astype(float)
    left = max(0, int(x_full.min()) - margin)
    right = min(he_full.size[0], int(x_full.max() + 0.999) + margin)
    top = max(0, int(y_full.min()) - margin)
    bottom = min(he_full.size[1], int(y_full.max() + 0.999) + margin)

    he = ImageOps.flip(he_full.crop((left, top, right, bottom)))
    img_w, img_h = he.size
    points["x"] = x_full - left
    points["y"] = bottom - y_full
    points["point_size"], points["local_density_count_r70_fullres_px"] = density_scaled_sizes(
        points["x"].to_numpy(float), points["y"].to_numpy(float)
    )

    top_label = "CXCL6+ fib"
    draw_order = ["Other", "TNFRSF11B+ fib"] + [
        label for label in palette["display_label"].tolist()
        if label not in {"Other", "TNFRSF11B+ fib", top_label}
    ] + [top_label]

    fig = plt.figure(figsize=(13.2, 10.0))
    gs = fig.add_gridspec(nrows=1, ncols=2, width_ratios=[0.68, 0.32], wspace=0.03)
    ax = fig.add_subplot(gs[0, 0])
    lax = fig.add_subplot(gs[0, 1])

    ax.set_facecolor("white")
    for label in draw_order:
        sub = points.loc[points["display_label"] == label]
        if sub.empty:
            continue
        if label == "Other":
            alpha, z = 0.35, 1
        elif label == "TNFRSF11B+ fib":
            alpha, z = 0.55, 2
        elif label == top_label:
            alpha, z = 0.98, 8
        else:
            alpha, z = 0.90, 4
        size = sub["point_size"]
        ax.scatter(
            sub["x"],
            sub["y"],
            s=size,
            c=color_map.get(label, "#BDBDBD"),
            alpha=alpha,
            linewidths=0.18 if label == top_label else 0,
            edgecolors="#222222" if label == top_label else "none",
            marker="o",
            rasterized=True,
            zorder=z,
        )

    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    lax.axis("off")
    y = 0.985
    step = 0.034
    legend_rows = palette[["display_label", "color"]].to_dict("records")
    legend_rows.append({"display_label": "Other", "color": color_map["Other"]})
    for row in legend_rows:
        label = row["display_label"]
        lax.scatter(
            0.05,
            y,
            s=58,
            c=color_map[label],
            alpha=0.95,
            linewidths=0,
            transform=lax.transAxes,
            clip_on=False,
        )
        lax.text(
            0.14,
            y,
            label,
            va="center",
            ha="left",
            fontsize=11.8,
            fontproperties=legend_font,
            color="#1A1A1A",
            transform=lax.transAxes,
        )
        y -= step
    lax.set_xlim(0, 1)
    lax.set_ylim(0, 1)

    for ext in ("pdf", "png", "jpg"):
        out = FIG_DIR / f"{OUT_STEM}.{ext}"
        save_kwargs = dict(bbox_inches="tight", pad_inches=0.03)
        if ext == "jpg":
            fig.savefig(out, dpi=420, facecolor="white", pil_kwargs={"quality": 95}, **save_kwargs)
        else:
            fig.savefig(out, dpi=420, facecolor="white", **save_kwargs)
        print(out)
    plt.close(fig)

    points[
        [
            "global_object_id",
            "display_label",
            "x_display_fullres",
            "y_display_fullres",
            "point_size",
            "local_density_count_r70_fullres_px",
        ]
    ].to_csv(
        TABLE_DIR
        / "level4_top25_density_scaled.csv",
        index=False,
    )

if __name__ == "__main__":
    main()
